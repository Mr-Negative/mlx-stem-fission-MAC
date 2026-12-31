#!/usr/bin/env python3
"""Meta Stem Fission in MLX, tuned for M1/M2 Macs (v1-Large, v1-Small, dereverb-v1-Large).

An unofficial port of https://github.com/facebookresearch/stem-fission (MIT license).

Main points:
  * float16 is the default. The M1/M2 GPU has no native bfloat16; float16 is native.
  * MLX's fused RMSNorm and RoPE are used by default. A hand-written RMSNorm squares its
    input in 16-bit, which overflows above 256 and ruins the float16 output.
  * Compilation is on by default (--no-compile turns it off).
  * dereverb-v1-Large is supported. It has no refinement passes, so it takes no --quality.
  * --passes and --overlap set the two parts of the quality setting separately.
  * Weights are converted one tensor at a time, which needs much less memory while loading.
  * The transformer blocks work in slices of 128 sequences, which needs much less memory (--slice).
  * Chunks that are silent (peak below --skip-silence dBFS) are not sent through the network.
  * Each stem is saved as soon as it is done. --resume also keeps every chunk, to continue after an interruption.

Usage:
  python stem_fission_mlx_fast.py song.wav --model v1-Large --stems drums --quality high
  python stem_fission_mlx_fast.py vocals.wav --model dereverb-v1-Large

Weights are downloaded from the official Hugging Face repository into
~/.cache/stem-fission unless --weights-dir is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import soundfile as sf

SR = 44100
CH = 2
FFT = 2048
HOP = 441
NF = FFT // 2 + 1
HEAD = 64
ENC_SR = 24000
ENC_FFT = 1024
ENC_HOP = 240
MELS = 128
MEL_MEAN = -4.089994845986366
MEL_STD = 2.0242277159094813
PATCH = (4, 16)
PATCHES = 8
STEP = 960
CHUNK = 8 * SR
QUALITY = {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)}
BASE = "https://huggingface.co/facebook/stem-fission/resolve/main/"

# Opt-in kernel experiments. Defaults preserve the previously tested path.
KERNEL_OPTIONS = {
    "fast_norm": True,
    "fast_rope": True,
    "force_fused_attention": False,
    "cache_rope": False,
    "slice": 0,  # sequences per slice; 0 = all at once
}
_ROPE_CACHE = {}


def _profile_mark(label, started):
    print(f'      [profile] {label}: {time.perf_counter()-started:.3f}s', flush=True)


CONFIGS = {
    "v1-Small": {
        "encoder": dict(dim=1024, depth=24, heads=16, loudest_channel=False),
        "enc_file": "stem-fission-v1-Small-encoder-da2aaa09.pt",
        "sep": dict(stems=4, dim=384, heads=6, bands=128, spectral_dim=128,
                    spectral_heads=4, feature_layers=25, feature_dim=1024,
                    refinement_passes=0, strides=(1,2,4,8,8,4,2,1),
                    conv_kernel=9, value_gain=True, band_bias=False),
        "separators": {("drums","bass","other","vocals"): "stem-fission-v1-Small-separator-967e9642.pt"},
        "stems": ("vocals","drums","bass","other"), "residual": None,
        "default_quality": "medium", "extend_edges": True,
    },
    "v1-Large": {
        "encoder": dict(dim=1280, depth=32, heads=16, loudest_channel=False),
        "enc_file": "stem-fission-v1-Large-encoder-8045edcd.pt",
        "sep": dict(stems=1, dim=512, heads=8, bands=256, spectral_dim=192,
                    spectral_heads=8, feature_layers=33, feature_dim=1024,
                    refinement_passes=3, strides=(1,)*8, conv_kernel=0,
                    value_gain=False, band_bias=False),
        "separators": {  # default working order; --stems changes it
            ("drums",): "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ("bass",): "stem-fission-v1-Large-bass-ebeedc44.pt",
            ("vocals",): "stem-fission-v1-Large-vocals-9b7b98a7.pt",
        },
        "stems": ("vocals","drums","bass","other"), "residual": "other",
        "default_quality": "highest", "extend_edges": True,
    },
    "dereverb-v1-Large": {
        "encoder": dict(dim=1280, depth=32, heads=16, loudest_channel=True),
        "enc_file": "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        "sep": dict(stems=1, dim=512, heads=8, bands=256, spectral_dim=192,
                    spectral_heads=8, feature_layers=33, feature_dim=1024,
                    refinement_passes=0, strides=(1,)*8, conv_kernel=0,
                    value_gain=True, band_bias=True),
        "separators": {("vocals",): "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"},
        "stems": ("vocals","reverb"), "residual": "reverb",
        # One pass only, so a quality setting would change nothing but the overlap.
        "default_quality": None, "default_overlap": 2, "extend_edges": False,
    },
}


def _rotary(angles):
    return mx.stack((mx.cos(angles), mx.sin(angles)), axis=-1)


def _apply_rotary(x, rotary):
    # Separator fast-RoPE mode passes the base frequency vector (D/2,); the
    # encoder continues to pass its custom 2-D-grid cos/sin table [T,D/2,2].
    if rotary.ndim == 1:
        rope_fn = getattr(mx.fast, "rope", None)
        if rope_fn is None:
            raise RuntimeError("--fast-rope requires an MLX build exposing mx.fast.rope")
        return rope_fn(
            x, dims=x.shape[-1], traditional=True, base=None,
            scale=1.0, offset=0, freqs=rotary
        )

    # Reference path: compute in FP32, then restore the input dtype.
    a = x[..., 0::2].astype(mx.float32)
    b = x[..., 1::2].astype(mx.float32)
    c = rotary[..., 0][None, None, :, :]
    s = rotary[..., 1][None, None, :, :]
    y0 = a*c - b*s
    y1 = a*s + b*c
    return mx.stack((y0, y1), axis=-1).reshape(x.shape).astype(x.dtype)


def _rope(length, dim=HEAD):
    # v1-Large uses stride=1 at every axial layer, so the same time RoPE is
    # requested repeatedly across all eight layers and all refinement passes.
    # Cache either the complete reference table or the native fast-RoPE freqs.
    if KERNEL_OPTIONS["fast_rope"]:
        key = ("freqs", int(dim))
    else:
        key = ("table", int(length), int(dim))
    if KERNEL_OPTIONS["cache_rope"] and key in _ROPE_CACHE:
        return _ROPE_CACHE[key]

    exponents = mx.arange(0, dim, 2, dtype=mx.float32) / dim
    if KERNEL_OPTIONS["fast_rope"]:
        # MLX mx.fast.rope reciprocates its custom `freqs` input internally.
        # Give it base**(+i/dim) so its internal inv_freq is base**(-i/dim).
        result = 10000.0 ** exponents
    else:
        # Keep the original manual path's exact frequency expression.
        inv_freq = 10000.0 ** (-exponents)
        result = _rotary(mx.arange(length, dtype=mx.float32)[:, None] * inv_freq[None, :])
    if KERNEL_OPTIONS["cache_rope"]:
        _ROPE_CACHE[key] = result
    return result


def _scaled_dot_product_attention(q, k, v, *, scale, mask=None):
    """Axial self-attention with an opt-in forced fused kernel experiment."""
    if KERNEL_OPTIONS["force_fused_attention"]:
        try:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=mask, force_fused=True
            )
        except TypeError as exc:
            raise RuntimeError(
                "--force-fused-attention requires an MLX version whose "
                "scaled_dot_product_attention supports force_fused (MLX 0.32.2 or newer)."
            ) from exc
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def _in_slices(function, x, axis):
    """Run function on slices of x along an axis whose entries do not depend on each other."""
    size, length = KERNEL_OPTIONS["slice"], x.shape[axis]
    if not size or length <= size:
        return function(x)
    parts = mx.split(x, list(range(size, length, size)), axis=axis)
    return mx.concatenate([function(part) for part in parts], axis=axis)


def _linear(x, layer):
    return layer(x)


def _silu(x):
    return x * mx.sigmoid(x)


def _gelu(x):
    return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


def _glu(x):
    a, b = mx.split(x, 2, axis=-1)
    return a * mx.sigmoid(b)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-24):
        super().__init__(); self.weight = mx.ones((dim,)); self.eps = eps
    def __call__(self, x):
        if KERNEL_OPTIONS["fast_norm"]:
            fast_norm = getattr(mx.fast, "rms_norm", None)
            if fast_norm is None:
                raise RuntimeError("--fast-norm requires an MLX build exposing mx.fast.rms_norm")
            return fast_norm(x, self.weight, self.eps)
        return x * mx.rsqrt(mx.mean(x*x, axis=-1, keepdims=True) + self.eps) * self.weight


class EncBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__(); self.heads=heads
        self.attention_norm=nn.LayerNorm(dim)
        self.qkv=nn.Linear(dim,3*dim); self.attention_out=nn.Linear(dim,dim)
        self.feed_forward_norm=nn.LayerNorm(dim)
        self.feed_forward_in=nn.Linear(dim,8*dim); self.feed_forward_out=nn.Linear(4*dim,dim)
    def __call__(self,x,rotary):
        b,t,d=x.shape
        qkv=self.qkv(self.attention_norm(x)).reshape(b,t,3,self.heads,d//self.heads)
        q,k,v=[qkv[:,:,i].transpose(0,2,1,3) for i in range(3)]
        q=_apply_rotary(q,rotary); k=_apply_rotary(k,rotary)
        a=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-0.5)
        x=x+self.attention_out(a.transpose(0,2,1,3).reshape(b,t,d))
        gate,value=mx.split(self.feed_forward_in(self.feed_forward_norm(x)),2,axis=-1)
        return x+self.feed_forward_out(_silu(gate)*value)


class AudioEncoder(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; self.compute_dtype=mx.float32; d=cfg['dim']
        self.patch_embedding=nn.Conv2d(1,d,kernel_size=PATCH,stride=PATCH)
        self.patch_norm=nn.LayerNorm(d)
        self.blocks=[EncBlock(d,cfg['heads']) for _ in range(cfg['depth'])]
        self.norm=nn.LayerNorm(d)
        self._compiled_blocks=None

    def enable_compile(self):
        """Compile encoder Transformer blocks independently after weights load."""
        self._compiled_blocks=[_compile_encoder_block(block) for block in self.blocks]
        print(f'  MLX encoder compilation enabled: {len(self._compiled_blocks)} Transformer blocks (lazy; first chunk includes compile time)', flush=True)

    def __call__(self,mel):
        # mel [B, frames, 128], NCHW -> NHWC for MLX conv
        mel=mel.astype(self.compute_dtype)
        x=mel[:,None,:,:].transpose(0,2,3,1)
        x=self.patch_embedding(x).transpose(0,1,2,3) # [B,steps,patches,D]
        b,steps,patches,d=x.shape
        x=self.patch_norm(x.reshape(b,steps*patches,d))
        hd=d//self.cfg['heads']
        exponents=mx.linspace(0,math.log2(112),hd//4)
        frequencies=math.pi*(2.0**exponents)
        st=mx.linspace(-1,1,steps)[:,None,None]*frequencies[None,None,:]
        pa=mx.linspace(-1,1,PATCHES)[None,:,None]*frequencies[None,None,:]
        # torch concatenates broadcast step and patch vectors along the last axis
        ang=mx.concatenate((mx.broadcast_to(st,(steps,PATCHES,hd//4)),
                            mx.broadcast_to(pa,(steps,PATCHES,hd//4))),axis=-1).reshape(steps*PATCHES,hd//2)
        rope=_rotary(ang)
        feats=[self._pool(x,steps)]
        for i, block in enumerate(self.blocks[:-1]):
            if self._compiled_blocks is None:
                x=block(x,rope)
            else:
                x=self._compiled_blocks[i](x,rope)
            feats.append(self._pool(x,steps))
        last_index=len(self.blocks)-1
        if self._compiled_blocks is None:
            x=self.blocks[-1](x,rope)
        else:
            x=self._compiled_blocks[last_index](x,rope)
        x=self.norm(x); feats.append(self._pool(x,steps))
        return mx.stack(feats,axis=2)
    @staticmethod
    def _pool(x,steps):
        b,_,d=x.shape
        pooled=x.reshape(b,steps*PATCHES,128,-1).mean(axis=-1)
        return pooled.reshape(b,steps,FEATURE_DIM)

FEATURE_DIM=1024


class Attention(nn.Module):
    def __init__(self,dim,heads,value_gain,bias_length=0):
        super().__init__(); self.heads=heads
        self.norm=RMSNorm(dim); self.qkv=nn.Linear(dim,3*heads*HEAD,bias=False)
        self.gate=nn.Linear(dim,heads); self.out=nn.Linear(heads*HEAD,dim,bias=False)
        self.value_gain=mx.zeros((heads,1,1)) if value_gain else None
        self.bias=mx.zeros((heads,bias_length,bias_length)) if bias_length else None
    def __call__(self,x,rope):
        b,t,_=x.shape; z=self.norm(x)
        qkv=self.qkv(z).reshape(b,t,3,self.heads,HEAD)
        q,k,v=[qkv[:,:,i].transpose(0,2,1,3) for i in range(3)]
        q=_apply_rotary(q,rope); k=_apply_rotary(k,rope)
        mask=self.bias[None,:,:,:] if self.bias is not None else None
        a=_scaled_dot_product_attention(q,k,v,scale=HEAD**-0.5,mask=mask)
        if self.value_gain is not None: a=a+self.value_gain[None,:,:,:]*v
        # Match PyTorch: gate has shape [B, T, heads, 1],
        # broadcasting over each head dimension after attention is [B, T, heads, HEAD].
        g=mx.sigmoid(self.gate(z))[...,None]
        a=(a.transpose(0,2,1,3)*g).reshape(b,t,self.heads*HEAD)
        return self.out(a)


class GatedConv(nn.Module):
    def __init__(self,dim,k):
        super().__init__(); self.norm_in=RMSNorm(dim); self.proj_in=nn.Linear(dim,2*dim)
        self.conv=nn.Conv1d(dim,dim,kernel_size=k,padding=k//2,groups=dim)
        self.norm_out=RMSNorm(dim); self.proj_out=nn.Linear(dim,dim)
    def __call__(self,x):
        z=_glu(self.proj_in(self.norm_in(x)))
        z=self.conv(z)
        return self.proj_out(_silu(self.norm_out(z)))


class TransformerBlock(nn.Module):
    def __init__(self,cfg,conv_kernel=0,bias_length=0):
        super().__init__(); d=cfg['dim']
        self.attention=Attention(d,cfg['heads'],cfg['value_gain'],bias_length)
        self.conv=GatedConv(d,conv_kernel) if conv_kernel else None
        self.feed_forward=nn.Sequential(RMSNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.norm=RMSNorm(d)
    def __call__(self,x,rope,profile=False,label='block'):
        if profile:
            t=time.perf_counter()
            a=self.attention(x,rope); mx.eval(a)
            _profile_mark(f'{label} attention',t)
        else:
            a=self.attention(x,rope)
        x=x+a
        if self.conv is not None:
            if profile:
                t=time.perf_counter()
                c=self.conv(x); mx.eval(c)
                _profile_mark(f'{label} gated depthwise conv',t)
            else:
                c=self.conv(x)
            x=x+c
        if profile:
            t=time.perf_counter()
            f=self.feed_forward(x); mx.eval(f)
            _profile_mark(f'{label} feed-forward',t)
        else:
            f=self.feed_forward(x)
        x=x+f
        if profile:
            t=time.perf_counter()
            y=self.norm(x); mx.eval(y)
            _profile_mark(f'{label} output norm',t)
            return y
        return self.norm(x)


class AxialLayer(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.time=TransformerBlock(cfg,cfg['conv_kernel'])
        self.band=TransformerBlock(cfg,bias_length=cfg['bands'] if cfg['band_bias'] else 0)
    def __call__(self,x,time_rope,band_rope,profile=False,label='axial'):
        b,t,n,d=x.shape
        z=x.transpose(0,2,1,3).reshape(b*n,t,d)
        if profile:
            z=self.time(z,time_rope,profile=True,label=f'{label} time')
        else:
            z=_in_slices(lambda part: self.time(part,time_rope),z,0)  # one sequence per band
        z=z.reshape(b,n,t,d).transpose(0,2,1,3)
        z=z.reshape(b*t,n,d)
        if profile:
            z=self.band(z,band_rope,profile=True,label=f'{label} band')
        else:
            z=_in_slices(lambda part: self.band(part,band_rope),z,0)  # one sequence per frame
        return z.reshape(b,t,n,d)


class Downsample(nn.Module):
    def __init__(self,d):
        super().__init__(); self.conv=nn.Conv1d(d,d,kernel_size=5,stride=2,padding=2,groups=d)
        self.proj=nn.Linear(d,d); self.norm=RMSNorm(d)
    def __call__(self,x):
        b,t,n,d=x.shape
        z=x.transpose(0,2,1,3).reshape(b*n,t,d)
        z=self.conv(z); z=nn.silu(self.norm(self.proj(z)))
        return z.reshape(b,n,z.shape[1],d).transpose(0,2,1,3)


class Upsample(nn.Module):
    def __init__(self,d): super().__init__(); self.proj=nn.Linear(d,d)
    def __call__(self,x,skip):
        following=mx.concatenate((x[:,1:],x[:,-1:]),axis=1)
        z=mx.stack((x,(x+following)/2),axis=2).reshape(x.shape[0],-1,x.shape[2],x.shape[3])
        return z[:,:skip.shape[1]]+self.proj(skip)


class SpectralAttention(nn.Module):
    def __init__(self,dim,heads,queries,keys):
        super().__init__(); self.heads=heads
        self.queries=mx.zeros((heads,queries,dim//heads)); self.bias=mx.zeros((heads,queries,keys))
        self.norm=RMSNorm(dim,eps=1e-6); self.key_value=nn.Linear(dim,2*dim,bias=False)
        self.out=nn.Linear(dim,dim,bias=False); self.feed_forward_norm=RMSNorm(dim,eps=1e-6)
        self.feed_forward_in=nn.Linear(dim,4*dim); self.feed_forward_out=nn.Linear(2*dim,dim)
    def __call__(self,x):
        b,t,k,d=x.shape
        # Match PyTorch's unflatten(-1, (heads, 2, head_dim)): the
        # projection is ordered per head as [key, value], not all keys
        # followed by all values. This ordering is essential for the
        # pretrained spectral encoder/decoder weights to mean the right thing.
        kv=self.key_value(self.norm(x)).reshape(b*t,k,self.heads,2,d//self.heads)
        key=kv[:,:,:,0,:].transpose(0,2,1,3)
        val=kv[:,:,:,1,:].transpose(0,2,1,3)
        q=mx.broadcast_to(self.queries[None,:,:,:],(b*t,*self.queries.shape))
        mask=self.bias[None,:,:,:]
        z=mx.fast.scaled_dot_product_attention(q,key,val,scale=(d//self.heads)**-0.5,mask=mask)
        z=self.out(z.transpose(0,2,1,3).reshape(b,t,-1,d))
        value,gate=mx.split(self.feed_forward_in(self.feed_forward_norm(z)),2,axis=-1)
        return z+self.feed_forward_out(value*_silu(gate))


class SpectralEncoder(nn.Module):
    def __init__(self,cfg,channels):
        super().__init__(); d=cfg['spectral_dim']
        self.conv_in=nn.Conv2d(channels,d,kernel_size=3,padding=1)
        self.norm_in=RMSNorm(d,eps=1e-6)
        self.attention=SpectralAttention(d,cfg['spectral_heads'],cfg['bands'],NF)
        self.conv_out=nn.Conv2d(d,cfg['dim'],kernel_size=3,padding=1)
        self.norm_out=RMSNorm(cfg['dim'],eps=1e-6)
    def __call__(self,spectrum):
        # [B,C,T,F] -> NHWC
        x=self.conv_in(spectrum.transpose(0,2,3,1))
        x=self.norm_in(x)
        x=_in_slices(self.attention,x,1)  # frames are independent here
        x=self.conv_out(x)
        return self.norm_out(x)


class SpectralDecoder(nn.Module):
    def __init__(self,cfg,channels):
        super().__init__(); d=cfg['spectral_dim']
        self.conv_in=nn.Conv2d(cfg['dim'],d,kernel_size=3,padding=1)
        self.attention=SpectralAttention(d,cfg['spectral_heads'],NF,cfg['bands'])
        self.conv_out=nn.Conv2d(d,channels,kernel_size=3,padding=1)
    def __call__(self,x):
        z=self.conv_in(x)
        z=_in_slices(self.attention,z,1)
        return self.conv_out(z).transpose(0,3,1,2)


class Adapter(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.layer_weight=mx.zeros((cfg['feature_layers'],cfg['feature_dim']))
        self.layer_bias=mx.zeros((cfg['feature_dim'],)); self.proj_in=nn.Linear(cfg['feature_dim'],cfg['dim'])
        self.proj_out=nn.Linear(cfg['dim'],cfg['dim'])
        self.conv=nn.Conv1d(cfg['dim'],cfg['dim'],kernel_size=3,padding=1,groups=cfg['dim'])
    def __call__(self,features):
        x=(features*self.layer_weight[None,None,:,:]).sum(axis=2)+self.layer_bias
        x=self.proj_out(_gelu(self.proj_in(x)))
        return mx.expand_dims(self.conv(x), axis=2)


def _compile_module_call(module):
    """Compile a one-input MLX module call; compilation is lazy on first use."""
    return mx.compile(lambda x: module(x))


def _compile_encoder_block(block):
    """Compile one encoder Transformer block, keeping the graph per-layer."""
    return mx.compile(lambda x, rotary: block(x, rotary))


def _compile_axial_call(layer):
    """Compile one axial layer while keeping its weights captured by the closure."""
    return mx.compile(lambda x, time_rope, band_rope: layer(x, time_rope, band_rope))


def _compile_axial_stack_call(layers):
    """Compile the complete stride-1 axial stack, including inter-layer residuals.

    This is currently intended for v1-Large, whose eight axial layers all use
    stride 1. Dynamic adapter residuals are passed as a tuple input so they are
    not accidentally captured as constants from the first audio chunk.
    """
    layer_count = len(layers)

    def apply(x, time_rope, band_rope, layer_residuals):
        for index, layer in enumerate(layers):
            x = layer(x, time_rope, band_rope)
            residual = layer_residuals[index]
            if residual.shape[1] < x.shape[1]:
                residual = mx.pad(
                    residual,
                    ((0, 0), (0, x.shape[1] - residual.shape[1]), (0, 0), (0, 0)),
                )
            x = x + residual[:, :x.shape[1]]
        return x

    # MLX compile accepts nested tuples/lists of arrays as function inputs.
    # Keep layer weights in the closure and per-chunk residual tensors explicit.
    return mx.compile(apply)


class Separator(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; self.compute_dtype=mx.float32
        iterative=cfg['refinement_passes']>0
        self.outputs=cfg['stems']+1 if iterative else cfg['stems']
        self.inputs=self.outputs if iterative else 1
        channels=2*CH*self.inputs
        self.encoder=SpectralEncoder(cfg,channels); self.decoder=SpectralDecoder(cfg,channels*self.outputs)
        self.pass_embedding=mx.zeros((cfg['refinement_passes'],cfg['dim'])) if iterative else None
        self.adapters=[Adapter(cfg) for _ in range(len(cfg['strides'])+1)]
        self.layers=[AxialLayer(cfg) for _ in cfg['strides']]
        levels=int(math.log2(max(cfg['strides'])))
        self.downsample=[Downsample(cfg['dim']) for _ in range(levels)]
        self.upsample=[Upsample(cfg['dim']) for _ in range(levels)]
        self._compiled_axial = None
        self._compiled_axial_stack = None
        self._compiled_spectral_encoder = None
        self._compiled_spectral_decoder = None

    def enable_compile(self, level='axial', axial_stack=False):
        """Enable opt-in compiled execution after checkpoint weights are loaded."""
        if level not in ('axial', 'separator'):
            raise ValueError(f'unknown compile level: {level}')
        if axial_stack:
            if any(stride != 1 for stride in self.cfg['strides']):
                raise ValueError(
                    '--compile-axial-stack currently supports only all-stride-1 separators (v1-Large)'
                )
            self._compiled_axial_stack = _compile_axial_stack_call(self.layers)
        else:
            self._compiled_axial = [_compile_axial_call(layer) for layer in self.layers]
        if level == 'separator':
            self._compiled_spectral_encoder = _compile_module_call(self.encoder)
            self._compiled_spectral_decoder = _compile_module_call(self.decoder)
        mode = 'axial stack' if axial_stack else 'axial layers'
        if level == 'separator':
            mode += ' + spectral encoder/decoder'
        print(f'  MLX compilation enabled: {mode} (lazy; first chunk includes compile time)', flush=True)

    def __call__(self,mixture,features,passes=1,profile=False,profile_passes=False):
        features=features.astype(self.compute_dtype)
        t_adapters=time.perf_counter()
        residuals=[a(features[:,::s]) for a,s in zip(self.adapters,(1,*self.cfg['strides']))]
        if profile or profile_passes:
            mx.eval(*residuals)
            label='shared adapter projections (computed once before refinement)' if profile_passes else 'adapter projections (all scales)'
            _profile_mark(label,t_adapters)
        mixture=mixture[:,None,:,:]
        if self.pass_embedding is None:
            return self._estimate(mixture,residuals,profile=profile,pass_profile=profile_passes,pass_index=1)
        estimates=mx.broadcast_to(mixture/self.outputs,(mixture.shape[0],self.outputs,*mixture.shape[2:]))
        for step in range(passes):
            pass_no=step+1
            emb=self.pass_embedding[min(step,self.cfg['refinement_passes']-1)]
            t_pass=time.perf_counter()
            if profile_passes:
                print(f'      [pass {pass_no}/{passes}] starting refinement',flush=True)
            estimates=self._estimate(estimates,residuals,emb,profile=profile,pass_profile=profile_passes,pass_index=pass_no)
            t_correction=time.perf_counter()
            estimates=estimates+(mixture-estimates.sum(axis=1,keepdims=True))/self.outputs
            if profile_passes:
                mx.eval(estimates)
                _profile_mark(f'pass {pass_no} mixture-consistency correction',t_correction)
                _profile_mark(f'pass {pass_no} total incl. correction',t_pass)
        return estimates[:,:self.cfg['stems']]
    def _estimate(self,sources,residuals,embedding=None,profile=False,pass_profile=False,pass_index=None):
        b,ni,c,n=sources.shape
        t_profile=time.perf_counter()
        # Match PyTorch exactly: spectrum [B,I,C,T,F], model input [B,I*C*2,T,F].
        src=np.asarray(sources).reshape(b*ni*c,n)
        win=torch.hann_window(FFT).numpy()
        spec=torch.stft(torch.from_numpy(src),FFT,HOP,window=torch.from_numpy(win),return_complex=True).numpy()
        spec=spec.transpose(0,2,1).reshape(b,ni,c,spec.shape[-1],spec.shape[-2])
        if profile or pass_profile:
            label='STFT + complex layout (CPU)' if profile else f'pass {pass_index} STFT + complex layout (CPU)'
            _profile_mark(label,t_profile)
            t_profile=time.perf_counter()
        ri=np.stack((spec.real,spec.imag),axis=3).reshape(b,2*ni*c,spec.shape[-2],spec.shape[-1])
        x=mx.array(ri).astype(self.compute_dtype)
        if profile or pass_profile:
            mx.eval(x)
            label='NumPy -> MLX spectrum transfer' if profile else f'pass {pass_index} spectrum transfer to MLX'
            _profile_mark(label,t_profile)
            t_profile=time.perf_counter()
        transform_started=time.perf_counter()
        masks=self._transform(x,residuals,embedding,profile=profile,pass_profile=pass_profile,pass_index=pass_index).astype(mx.float32)
        if profile or pass_profile:
            mx.eval(masks)
            label='Separator transform (GPU)' if profile else f'pass {pass_index} separator transform total (includes stages below)'
            _profile_mark(label,transform_started)
            t_profile=time.perf_counter()
        # Official layout is [B, 2, outputs, inputs, channels, T, F].
        masks=np.asarray(masks).reshape(b,2,self.outputs,ni,c,spec.shape[-2],spec.shape[-1])
        complex_mask=masks[:,0]+1j*masks[:,1]
        estimates=(complex_mask*spec[:,None]).sum(axis=2)  # [B,O,C,T,F]
        estimates=estimates.reshape(b*self.outputs*c,spec.shape[-2],spec.shape[-1]).transpose(0,2,1)
        wav=torch.istft(torch.from_numpy(estimates),FFT,HOP,window=torch.from_numpy(win),length=n).numpy()
        result=mx.array(wav.reshape(b,self.outputs,c,n))
        if profile or pass_profile:
            mx.eval(result)
            label='Mask conversion + iSTFT (CPU)' if profile else f'pass {pass_index} mask conversion + iSTFT + result upload'
            _profile_mark(label,t_profile)
        return result
    def _transform(self,spectrum,residuals,embedding,profile=False,pass_profile=False,pass_index=None):
        t_profile=time.perf_counter()
        if self._compiled_spectral_encoder is not None and not profile:
            x=self._compiled_spectral_encoder(spectrum)
        else:
            x=self.encoder(spectrum)
        if profile or pass_profile:
            mx.eval(x)
            label='Spectral encoder' if profile else f'pass {pass_index} spectral encoder'
            _profile_mark(label,t_profile)
            t_profile=time.perf_counter()
        t_setup=time.perf_counter()
        if embedding is not None: x=x+embedding
        r=residuals[0]
        if r.shape[1] < x.shape[1]: r=mx.pad(r,((0,0),(0,x.shape[1]-r.shape[1]),(0,0),(0,0)))
        x=x+r[:,:x.shape[1]]
        brope=_rope(self.cfg['bands'])
        if pass_profile:
            mx.eval(x,brope)
            _profile_mark(f'pass {pass_index} embedding/residual + band rotary setup',t_setup)
        if self._compiled_axial_stack is not None and not profile:
            # v1-Large has stride=1 for all eight layers, so no resampling
            # operations are interleaved. Compile all axial blocks and their
            # per-layer adapter residual additions as one graph.
            t_stack=time.perf_counter()
            time_rope=_rope(x.shape[1])
            x=self._compiled_axial_stack(x,time_rope,brope,tuple(residuals[1:]))
            if pass_profile:
                mx.eval(x)
                _profile_mark(f'pass {pass_index} compiled axial stack ({len(self.layers)} layers)',t_stack)
        else:
            skips=[]; stride=1
            for i,(layer,next_stride,residual) in enumerate(zip(self.layers,self.cfg['strides'],residuals[1:])):
                t_layer=time.perf_counter()
                if next_stride>stride:
                    skips.append(x); x=self.downsample[len(skips)-1](x)
                elif next_stride<stride:
                    skip=skips.pop(); x=self.upsample[len(skips)](x,skip)
                stride=next_stride
                time_rope = _rope(x.shape[1])
                if self._compiled_axial is not None and not profile:
                    x=self._compiled_axial[i](x,time_rope,brope)
                else:
                    x=layer(x,time_rope,brope,profile=profile,label=f'axial {i+1}')
                if residual.shape[1] < x.shape[1]:
                    residual=mx.pad(residual,((0,0),(0,x.shape[1]-residual.shape[1]),(0,0),(0,0)))
                x=x+residual[:,:x.shape[1]]
                if KERNEL_OPTIONS["slice"]: mx.eval(x)  # free this layer's memory before the next one
                if profile or pass_profile:
                    mx.eval(x)
                    label=(f'axial layer {i+1}/{len(self.layers)} (stride {next_stride})' if profile
                           else f'pass {pass_index} axial layer {i+1}/{len(self.layers)} (stride {next_stride})')
                    _profile_mark(label,t_layer)
        if profile or pass_profile: t_profile=time.perf_counter()
        if self._compiled_spectral_decoder is not None and not profile:
            out=self._compiled_spectral_decoder(x)
        else:
            out=self.decoder(x)
        if profile or pass_profile:
            mx.eval(out)
            label='Spectral decoder' if profile else f'pass {pass_index} spectral decoder'
            _profile_mark(label,t_profile)
        return out


def _torch_to_mlx_state(module, state, compute_dtype=mx.float32):
    """Convert PyTorch tensors to MLX layouts and the requested compute dtype.

    ``compute_dtype`` may be mx.float32, mx.float16 or mx.bfloat16. Conv OI... ->
    O...I; linear weights are kept in their checkpoint layout.
    """
    params=dict(tree_flatten(module.parameters()))
    converted=[]
    for name,t in state.items():
        # PyTorch names Sequential children by numeric index (feed_forward.0),
        # while mlx.nn.Sequential exposes them under a `layers` container
        # (feed_forward.layers.0). Translate the official checkpoint names.
        mlx_name = name
        if mlx_name not in params and ".feed_forward." in mlx_name:
            prefix, suffix = mlx_name.split(".feed_forward.", 1)
            candidate = prefix + ".feed_forward.layers." + suffix
            if candidate in params:
                mlx_name = candidate
        if mlx_name not in params:
            continue
        a=t.detach().cpu().numpy()
        target=tuple(params[mlx_name].shape)
        if a.ndim==4 and tuple(a.shape)!=target:
            a=a.transpose(0,2,3,1)
        elif a.ndim==3 and tuple(a.shape)!=target:
            a=a.transpose(0,2,1)
        if tuple(a.shape)!=target:
            raise ValueError(f"weight shape mismatch {name} -> {mlx_name}: checkpoint {a.shape}, MLX {target}")
        value = mx.array(a)
        if np.issubdtype(a.dtype, np.floating) and compute_dtype != mx.float32:
            value = value.astype(compute_dtype)
            mx.eval(value)  # convert one tensor at a time, so the 32-bit copies never pile up
        converted.append((mlx_name,value))
    missing=set(params)-{n for n,_ in converted}
    if missing:
        raise ValueError("checkpoint is missing parameters: "+", ".join(sorted(missing)[:20]))
    module.load_weights(converted,strict=True)
    mx.eval(module.parameters())
    del state,converted


def download_weight(filename,weights_dir):
    weights_dir.mkdir(parents=True,exist_ok=True); path=weights_dir/filename
    if not path.exists():
        tmp=path.with_suffix(path.suffix+".part"); live=sys.stdout.isatty()
        print(f"Downloading {filename} …",flush=True)
        digest=hashlib.sha256(); done=0
        with urllib.request.urlopen(BASE+filename) as response, open(tmp,'wb') as file:
            size=int(response.headers.get('Content-Length') or 0)
            while block:=response.read(1<<20):
                file.write(block); digest.update(block); done+=len(block)
                if live and size: print(f'\r  {done/1e6:.0f} of {size/1e6:.0f} MB ({100*done//size}%)',end='',flush=True)
        if live and size: print()
        # as in the reference, the file name ends with the start of the file's SHA-256 hash
        if not digest.hexdigest().startswith(path.stem.rsplit('-',1)[-1]):
            tmp.unlink()
            raise SystemExit(f'{filename} was damaged or cut off during the download; please try again')
        tmp.replace(path)
    return path


def load_model(name,wanted,weights_dir,compute_dtype):
    spec=CONFIGS[name]
    enc=AudioEncoder(spec['encoder'])
    ep=download_weight(spec['enc_file'],weights_dir)
    state=torch.load(ep,map_location='cpu',weights_only=True,mmap=True)
    _torch_to_mlx_state(enc,state,compute_dtype)
    enc.compute_dtype=compute_dtype
    del state
    separators={}
    for names,filename in spec['separators'].items():
        if spec['residual'] in wanted or not set(names).isdisjoint(wanted):
            sep=Separator(spec['sep'])
            path=download_weight(filename,weights_dir)
            state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            _torch_to_mlx_state(sep,state,compute_dtype)
            sep.compute_dtype=compute_dtype
            del state
            separators[names]=sep
    return enc,separators


def make_mel_encoder(audio,loudest_channel=False):
    # audio [1,2,N] at 44.1k. Match reference downmix, resample and log-mel.
    a=torch.from_numpy(audio)
    if loudest_channel:
        # the dereverb encoder listens to the louder channel instead of the mean of both
        mono=a[torch.arange(len(a)),a.square().sum(-1).argmax(1)]
    else:
        mono=a.mean(1)
    mono=torchaudio.functional.resample(mono,SR,ENC_SR)
    mono=F.pad(mono,(0,max(0,STEP-mono.shape[-1])))  # at least one encoder step
    pad=(ENC_FFT-ENC_HOP)//2
    mono=F.pad(mono,(pad,pad),mode='reflect')
    win=torch.hann_window(ENC_FFT)
    spec=torch.stft(mono,ENC_FFT,ENC_HOP,window=win,center=False,return_complex=True)
    mag=torch.view_as_real(spec).square().sum(-1).add(1e-9).sqrt()  # as in the reference
    fb=torchaudio.functional.melscale_fbanks(ENC_FFT//2+1,0.0,ENC_SR/2,MELS,ENC_SR,"slaney","slaney")
    mel=mag.transpose(1,2)@fb
    mel=(mel.clamp(min=1e-5).log()-MEL_MEAN)/MEL_STD
    return mel.numpy().astype(np.float32)


def interp_features(features,frames):
    # features [B, encoder steps, layers, feature dim]
    last=features.shape[1]-1
    sec=np.arange(frames,dtype=np.float32)*(HOP/SR)
    pos=np.clip((sec*ENC_SR-(STEP-1)/2)/STEP,0,last)
    left=pos.astype(np.int64); right=np.minimum(left+1,last); w=(pos-left).astype(np.float32)
    # NumPy's PEP 3118 buffer bridge does not recognise MLX bfloat16.
    # Materialise BF16 features as FP32 for CPU interpolation/layer-norm,
    # then cast the result back to the encoder's compute dtype. This mirrors
    # the reference path, where interpolation and layer-norm retain the
    # model feature dtype, while avoiding np.asarray(bfloat16) failures.
    feature_dtype = features.dtype
    if feature_dtype == mx.bfloat16:
        f = np.asarray(features.astype(mx.float32))
    else:
        f = np.asarray(features)
    out=f[:,left]*(1-w[None,:,None,None])+f[:,right]*w[None,:,None,None]
    mean=out.mean(axis=-1,keepdims=True); var=((out-mean)**2).mean(axis=-1,keepdims=True)
    # Reference layer_norm is over the final FEATURE_DIM axis, not across layers.
    out=(out-mean)/np.sqrt(var+1e-5)
    result = mx.array(out)
    return result.astype(feature_dtype)


def separate_chunk(chunk,encoder,separators,passes,extend_edges,debug=False,profile=False,profile_passes=False):
    chunk_started=time.perf_counter()
    # chunk [2,N], encode only its actual length, then right-pad to 8 sec for separator.
    samples=chunk.shape[-1]
    mel=make_mel_encoder(chunk[None],encoder.cfg["loudest_channel"])
    if profile: print(f'    [profile] mel frontend (CPU): {time.perf_counter()-chunk_started:.3f}s; mel={tuple(mel.shape)}',flush=True)
    t=time.perf_counter()
    feats=encoder(mx.array(mel))
    mx.eval(feats)
    if debug or profile: print(f'    encoder forward: {time.perf_counter()-t:.3f}s; mel={tuple(mel.shape)} features={tuple(feats.shape)}',flush=True)
    t=time.perf_counter()
    feat=interp_features(feats,math.ceil(samples/HOP))
    if profile: _profile_mark('feature interpolation + layer norm (CPU/MLX)',t)
    if samples<CHUNK:
        mode='reflect' if extend_edges and samples>CHUNK//2 else 'constant'
        pad=CHUNK-samples
        if mode=='reflect' and pad>=samples: mode='constant'
        chunk=np.pad(chunk,((0,0),(0,pad)),mode='reflect' if mode=='reflect' else 'constant')
    t=time.perf_counter()
    mix=mx.array(chunk[None].astype(np.float32))
    if profile: _profile_mark('chunk padding + MLX mixture transfer',t)
    outs=[]
    for names,sep in separators.items():
        t=time.perf_counter()
        y=sep(mix,feat,passes,profile=profile,profile_passes=profile_passes)
        mx.eval(y)
        if debug or profile:
            arr=np.asarray(y)
            if debug:
                rms=float(np.sqrt(np.mean(arr.astype(np.float64)**2)))
                print(f'    separator {names}: {time.perf_counter()-t:.2f}s; output={tuple(arr.shape)} RMS={rms:.6f}')
            elif profile:
                print(f'    [profile] separator {names} total incl. CPU STFT/iSTFT: {time.perf_counter()-t:.3f}s; output={tuple(arr.shape)}',flush=True)
            outs.append(arr[0,:,:,:samples])
        else:
            outs.append(np.asarray(y)[0,:,:,:samples])
        del y
    if debug: print(f'    chunk inference: {time.perf_counter()-chunk_started:.2f}s')
    return np.concatenate(outs,axis=0)


def format_duration(seconds):
    """Seconds as h:mm:ss, for example 1:05:09."""
    minutes,seconds=divmod(int(round(max(0,seconds))),60)
    hours,minutes=divmod(minutes,60)
    return f'{hours}:{minutes:02d}:{seconds:02d}'


def format_clock(timestamp):
    """Local clock time, with the weekday when it is not today."""
    moment=time.localtime(timestamp)
    today=time.localtime()[:3]==moment[:3]
    return time.strftime('%H:%M' if today else '%a %H:%M',moment)


def remaining_seconds(chunk_times,chunks_left):
    """Estimate from the last chunks; the first one is slower (compiling), so it counts only while it is alone."""
    recent=(chunk_times[1:] or chunk_times)[-5:]
    return sum(recent)/len(recent)*chunks_left if recent else None


class ChunkStore:
    """Finished chunks on disk, so that an interrupted run can continue (--resume).

    The folder name contains a hash of the input's samples and of every setting that changes the
    sound, so chunks of different songs or settings are never mixed.
    """
    def __init__(self,out,song,audio,rate,model,settings):
        digest=hashlib.sha256(repr((model,CONFIGS[model]['enc_file'],rate,settings)).encode())
        digest.update(np.ascontiguousarray(audio))  # not the file itself: its tags do not matter
        self.folder=out/f'{song}_{model}_{digest.hexdigest()[:12]}.partial'
        self.folder.mkdir(exist_ok=True)

    def _path(self,names,idx): return self.folder/f"{'-'.join(names)}_{idx:05d}.npy"

    def load(self,names,idx,shape):
        """The saved chunk, or None if there is no usable one."""
        try: data=np.load(self._path(names,idx),allow_pickle=False)
        except (OSError,ValueError,EOFError): return None
        return data if data.shape==shape and data.dtype==np.float32 else None

    def save(self,names,idx,data):
        path=self._path(names,idx); tmp=path.with_suffix('.tmp')
        with open(tmp,'wb') as file: np.save(file,data)
        tmp.replace(path)  # an interruption never leaves half a chunk under the final name

    def has(self,names,idx): return self._path(names,idx).exists()

    def remove(self,separators):
        """Delete the chunks of these separators, and the folder if nothing else is in it."""
        for names in separators:
            for path in self.folder.glob(f"{'-'.join(names)}_*"): path.unlink()
        if not any(self.folder.iterdir()): self.folder.rmdir()


def separate_song(audio,encoder,separators,passes,overlap,extend_edges,debug=False,profile=False,profile_passes=False,max_chunks=None,silence_peak=0.0,store=None):
    """Run one separator after the other over the song and yield its stems as soon as they are done.

    The stems are shorter than the audio if max_chunks ends before it does.
    """
    n=audio.shape[-1]; hop=int(CHUNK/overlap); margin=CHUNK-hop
    padding=margin if extend_edges and n>2*margin else 0
    if extend_edges: starts=list(range(0,padding+n,hop))
    else:
        last=max(0,n-CHUNK); starts=list(range(0,last,hop))+[last]
    padded=np.pad(audio,((0,0),(padding,padding)),mode='reflect') if padding else audio
    if max_chunks is not None:
        starts=starts[:max_chunks]
        if not starts:
            raise ValueError('--max-chunks must be at least 1')
    processed_end=min(padded.shape[-1], starts[-1]+CHUNK)
    processed_length=max(0,min(n,processed_end-padding))
    fade=CHUNK//10 if overlap>1 else 0
    silent=[float(np.max(np.abs(padded[:,start:start+CHUNK])))<=silence_peak for start in starts]
    skipped=sum(silent); chunks=len(starts)*len(separators)
    # chunks that still have to go through the network, for the ETA
    pending={(names,idx) for names in separators for idx in range(1,len(starts)+1)
             if not silent[idx-1] and not (store and store.has(names,idx))}
    chunk_times=[]; song_started=time.perf_counter()
    # one line that updates itself in a terminal; separate lines in a log or with --debug
    live=sys.stdout.isatty() and not (debug or profile or profile_passes)
    print(f'Separating {len(starts)} chunk(s)'+(f' for each of {len(separators)} stems' if len(separators)>1 else '')
          +(f', {skipped} of them silent (skipped)' if skipped else '')
          +'; the ETA appears after the first one',flush=True)
    if store:
        done=(len(starts)-skipped)*len(separators)-len(pending)
        print(f'Resuming: {done} of {chunks-skipped*len(separators)} chunks are already done' if done
              else 'No saved chunks for this song with these settings; starting from the beginning',flush=True)
    for number,(names,separator) in enumerate(separators.items()):
        total=np.zeros((len(names),2,padded.shape[-1]),np.float32)
        weight=np.zeros(padded.shape[-1],np.float32)
        for idx,start in enumerate(starts,1):
            end=min(start+CHUNK,padded.shape[-1]); chunk=padded[:,start:end]
            shape=(len(names),2,end-start); chunk_started=time.perf_counter()
            pending.discard((names,idx))
            if silent[idx-1]: estimates=np.zeros(shape,np.float32)
            else:
                estimates=store.load(names,idx,shape) if store else None
                if estimates is None:
                    estimates=separate_chunk(chunk,encoder,{names:separator},passes,extend_edges,debug=debug,profile=profile,profile_passes=profile_passes)
                    if not np.isfinite(estimates).all():
                        raise SystemExit(f"\nThe model returned invalid numbers (NaN or infinity) for {', '.join(names)} in chunk {idx}, "
                                         'so this stem was not saved. Check that the input file is intact, or try --fp32.')
                    if store: store.save(names,idx,estimates)
                    mx.clear_cache()
                    chunk_times.append(time.perf_counter()-chunk_started)
            if debug: print(f'  chunk {idx}/{len(starts)} wall time: {time.perf_counter()-chunk_started:.2f}s')
            win=np.ones(end-start,np.float32)
            if fade:
                if start>0: win[:min(fade,len(win))]=np.linspace(0,1,fade,dtype=np.float32)[:len(win)]
                if end<padded.shape[-1]: win[-min(fade,len(win)):]=np.linspace(1,0,fade,dtype=np.float32)[-min(fade,len(win)):]
            total[:,:,start:end]+=estimates*win[None,None,:]
            weight[start:end]+=win
            del estimates
            finished=number*len(starts)+idx
            progress=(f'{names[0]} ({number+1} of {len(separators)}): ' if len(separators)>1 else '')
            progress+=f'Chunk {idx}/{len(starts)} ({100*finished//chunks}%) | running {format_duration(time.perf_counter()-song_started)}'
            left=remaining_seconds(chunk_times,len(pending))
            if finished<chunks and left is not None:
                progress+=f' | left about {format_duration(left)} | ETA {format_clock(time.time()+left)}'
            if live:
                width=shutil.get_terminal_size().columns-1  # a wrapped line could not be updated in place
                print('\r'+progress[:width].ljust(width),end='',flush=True)
            else: print(progress,flush=True)
        if live: print()
        total=total[:,:,:processed_end]
        total/=np.maximum(weight[None,None,:processed_end],1e-8)
        total=total[:,:,padding:padding+processed_length]
        yield {name:total[i] for i,name in enumerate(names)}


def resample(audio,source_rate,target_rate):
    if source_rate==target_rate: return audio
    return torchaudio.functional.resample(torch.from_numpy(audio),source_rate,target_rate,lowpass_filter_width=64,
        rolloff=0.95,resampling_method='sinc_interp_kaiser',beta=14.77).numpy()


def save_stems(estimates,original,rate,resampled_length,wanted,residual,path_for,debug=False):
    """Write every stem as soon as it is done, at the input's sample rate and length.

    As in the reference, the residual is the original input minus the stems at the input's own
    rate, so that all stems add up to the input. It needs every other stem, so it comes last.
    """
    def write(name,data):
        if debug:
            print(f'  final {name}: shape={data.shape}, RMS={np.sqrt(np.mean(data.astype(np.float64)**2)):.6f}, peak={np.max(np.abs(data)):.6f}')
        path=path_for(name)
        sf.write(path,data.T,rate,subtype='FLOAT'); print('Saved',path,flush=True)

    length=original.shape[-1]; subtract=0
    for stems in estimates:
        for name,data in stems.items():
            if data.shape[-1]<resampled_length:  # stopped early by --max-chunks
                length=min(length,data.shape[-1]*rate//SR)
            if name not in wanted and residual not in wanted: continue
            data=resample(data,SR,rate)[:,:length]
            data=np.pad(data,((0,0),(0,length-data.shape[-1])))
            if name in wanted: write(name,data)
            if residual in wanted: subtract=subtract+data
    if residual in wanted: write(residual,original[:,:length]-subtract)


def main():
    p=argparse.ArgumentParser(description='Meta Stem Fission in MLX, tuned for M1/M2 Macs')
    p.add_argument('audio'); p.add_argument('--model',choices=CONFIGS,default='v1-Small')
    p.add_argument('--stems',nargs='+',choices=['vocals','drums','bass','other','reverb'],
                   help='stems to save, in the order to work on them (default: all)')
    p.add_argument('--quality',choices=QUALITY,
                   help='passes + overlap: medium = 1 pass, 2x overlap; high = 3 passes, 2x; highest = 3 passes, 4x '
                        '(not for dereverb-v1-Large, which has a single pass)')
    p.add_argument('--passes',type=int,help='v1-Large refinement passes (1-3), overrides --quality')
    p.add_argument('--overlap',type=float,help='how many chunks cover each moment (1.125-8), overrides --quality; '
                                               '1.25 needs about 1.6x fewer chunks than 2')
    p.add_argument('--skip-silence',type=float,default=-90.0,metavar='DBFS',
                   help='skip chunks whose peak is below this level (default: %(default)s; -inf skips only digital silence)')
    p.add_argument('--weights-dir',default=None)
    p.add_argument('--output-dir',default=None)
    precision_group = p.add_mutually_exclusive_group()
    precision_group.add_argument('--half', '--fp16', dest='precision', action='store_const', const='fp16',
                                 help='use FP16 weights and inference (default)')
    precision_group.add_argument('--bfloat16', '--bf16', dest='precision', action='store_const', const='bf16',
                                 help='use BF16 weights and inference (slower and less accurate than FP16 on an M1)')
    precision_group.add_argument('--fp32', dest='precision', action='store_const', const='fp32',
                                 help='use 32-bit weights and inference (reference)')
    p.set_defaults(precision='fp16')
    p.add_argument('--slice',type=int,default=None,metavar='N',
                   help='process N sequences at a time to need less memory (default 128; 0 = all at once, about 2%% faster)')
    p.add_argument('--resume',action='store_true',
                   help='keep finished chunks in a .partial folder in the output folder, and continue from them '
                        'when the same command is run again after an interruption')
    p.add_argument('--max-chunks',type=int,default=None,
                   help='process only the first N chunks (writes a partial-length test output)')
    p.add_argument('--debug',action='store_true',help='print stage timings and tensor/audio diagnostics')
    p.add_argument('--profile',action='store_true',help='deep stage-by-stage profiling; synchronizes MLX at each stage and adds overhead; bypasses compiled calls')
    p.add_argument('--profile-passes',action='store_true',help='diagnostic per-refinement-pass profiling; synchronizes at stage boundaries but keeps compiled modules enabled')
    p.add_argument('--no-compile',action='store_true',help='do not use mx.compile (slower; for debugging)')
    p.add_argument('--compile-axial-stack',action='store_true',
                   help='compile all stride-1 separator axial layers and their residual adds as one graph (v1-Large experimental path)')
    p.add_argument('--manual-kernels',action='store_true',
                   help='use the hand-written RMSNorm and RoPE (for comparison only; breaks in FP16)')
    p.add_argument('--force-fused-attention',action='store_true',
                   help='request MLX forced fused SDPA for axial self-attention (may be unsupported or slower for some shapes)')
    p.add_argument('--cache-rope',action='store_true',
                   help='cache repeated separator RoPE tables/frequencies by shape')
    a=p.parse_args()
    a.compile=None if a.no_compile or a.profile else 'separator'
    a.compile_encoder=a.compile is not None
    a.fast_norm=a.fast_rope=not a.manual_kernels
    total_started=time.perf_counter(); spec=CONFIGS[a.model]
    print(time.strftime('Started: %Y-%m-%d %H:%M:%S'),flush=True)
    if a.slice is None: a.slice = 0 if a.compile_axial_stack else 128
    if a.slice < 0: p.error('--slice must be 0 or more')
    if a.slice and a.compile_axial_stack: p.error('--slice and --compile-axial-stack cannot be combined')
    if a.max_chunks is not None and a.max_chunks < 1:
        p.error('--max-chunks must be at least 1')
    wanted=tuple(a.stems or spec['stems'])
    if not wanted: p.error('select at least one stem')
    if unknown:=set(wanted)-set(spec['stems']):
        p.error(f"{a.model} has the stems {', '.join(spec['stems'])}, not {', '.join(sorted(unknown))}")
    quality=a.quality or spec['default_quality']
    if spec['default_quality'] is None:
        if a.quality: p.error(f'{a.model} has a single pass, so it takes no --quality; use --overlap 2 or --overlap 4')
        quality='n/a'; passes,overlap=1,spec['default_overlap']
    else:
        passes,overlap=QUALITY[quality]
    if a.passes is not None:
        if not spec['sep']['refinement_passes']: p.error(f'{a.model} has no refinement passes')
        if not 1<=a.passes<=spec['sep']['refinement_passes']: p.error('--passes must be 1, 2 or 3')
        passes=a.passes
    if a.overlap is not None:
        # below 1.125 the 0.8 s fades of neighbouring chunks no longer overlap completely
        if not 1.125<=a.overlap<=8: p.error('--overlap must be between 1.125 and 8')
        overlap=a.overlap
    silence_peak=10.0**(a.skip_silence/20.0)
    weights=Path(a.weights_dir or Path.home()/'.cache'/'stem-fission')
    if a.profile and a.profile_passes:
        p.error('--profile and --profile-passes are separate diagnostic modes; choose one')
    if a.compile_axial_stack and a.profile:
        p.error('--compile-axial-stack and --profile cannot be combined; use --profile-passes to keep compilation')
    if a.compile_axial_stack and any(stride != 1 for stride in spec['sep']['strides']):
        p.error('--compile-axial-stack currently supports only all-stride-1 separators (v1-Large)')
    if a.profile_passes and passes < 2:
        p.error('--profile-passes is intended for multi-pass quality modes (use --quality high or highest)')
    compute_dtype = {'fp32': mx.float32, 'fp16': mx.float16, 'bf16': mx.bfloat16}[a.precision]
    KERNEL_OPTIONS.update({
        "fast_norm": a.fast_norm,
        "fast_rope": a.fast_rope,
        "force_fused_attention": a.force_fused_attention,
        "cache_rope": a.cache_rope,
        "slice": a.slice,
    })
    _ROPE_CACHE.clear()
    if a.fast_norm and not hasattr(mx.fast, "rms_norm"):
        p.error('--fast-norm is unavailable in this MLX build (mx.fast.rms_norm missing)')
    if a.fast_rope and not hasattr(mx.fast, "rope"):
        p.error('--fast-rope is unavailable in this MLX build (mx.fast.rope missing)')
    kernel_modes = ','.join(k for k,v in KERNEL_OPTIONS.items() if v) or 'off'
    print(f"Model {a.model}; stems={','.join(wanted)}; quality={quality}; passes={passes}; overlap={overlap:g}; MLX={mx.default_device()}; precision={a.precision}; profile={a.profile}; profile_passes={a.profile_passes}; compile={a.compile or 'off'}; compile_encoder={a.compile_encoder}; compile_axial_stack={a.compile_axial_stack}; kernel_opts={kernel_modes}; max_chunks={a.max_chunks or 'all'}")
    # Find problems with the files now, not after hours of processing.
    out=Path(a.output_dir or Path(a.audio).parent)
    if not Path(a.audio).is_file(): p.error(f'{a.audio} is not a file')
    try: out.mkdir(parents=True,exist_ok=True)
    except OSError as error: p.error(f'cannot create the output folder {out}: {error.strerror}')
    if not os.access(out,os.W_OK): p.error(f'cannot write to the output folder {out}; choose another one with --output-dir')
    # Read audio; keep input mono/stereo only as the reference does.
    stage=time.perf_counter()
    try: original,sr=sf.read(a.audio,dtype='float32',always_2d=True)
    except sf.LibsndfileError as error: p.error(f'cannot read {a.audio}: {error.error_string}')
    if original.shape[1] not in (1,2): p.error('input must be mono or stereo')
    if not len(original): p.error(f'{a.audio} contains no audio')
    original=original.T
    if original.shape[0]==1: original=np.repeat(original,2,axis=0)
    audio=resample(original,sr,SR)
    print(f'Audio read/resample: {time.perf_counter()-stage:.2f}s')
    stage=time.perf_counter()
    enc,seps=load_model(a.model,wanted,weights,compute_dtype)
    if a.stems:  # work in the order given; separators needed only for the residual follow in their default order
        rank=lambda names: min((a.stems.index(name) for name in names if name in a.stems),default=len(a.stems))
        seps=dict(sorted(seps.items(),key=lambda item: rank(item[0])))
    print(f'Model load: {time.perf_counter()-stage:.2f}s')
    if a.compile_encoder:
        enc.enable_compile()
    if a.compile or a.compile_axial_stack:
        compile_level = a.compile or 'axial'
        for sep in seps.values():
            sep.enable_compile(compile_level, axial_stack=a.compile_axial_stack)
    stage=time.perf_counter()
    store=ChunkStore(out,Path(a.audio).stem,original,sr,a.model,(passes,overlap,a.precision,a.skip_silence,a.manual_kernels)) if a.resume else None
    estimates=separate_song(audio,enc,seps,passes,overlap,spec['extend_edges'],debug=a.debug,profile=a.profile,profile_passes=a.profile_passes,max_chunks=a.max_chunks,silence_peak=silence_peak,store=store)
    try:
        save_stems(estimates,original,sr,audio.shape[-1],wanted,spec['residual'],
                   lambda name: out/f'{Path(a.audio).stem}_{name}.wav',debug=a.debug)
    except KeyboardInterrupt:
        raise SystemExit('\nStopped. '+('Run the same command again to continue.' if store
                         else 'Stems listed as saved are complete; use --resume to be able to continue within a stem.'))
    if store and a.max_chunks is None: store.remove(seps)  # a short test keeps the chunks for the full run
    print(f'Separation and saving: {time.perf_counter()-stage:.2f}s')
    total_time=time.perf_counter()-total_started
    print(time.strftime('Finished: %Y-%m-%d %H:%M:%S')+f' (took {format_duration(total_time)})')
    print(f'TOTAL: {total_time:.2f}s')

if __name__=='__main__':
    main()
