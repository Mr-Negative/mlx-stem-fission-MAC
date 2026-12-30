#!/usr/bin/env python3
"""Compare Meta's original Stem Fission (PyTorch) with the MLX versions on one chunk of audio.

Variants, each run in its own process so that memory is measured cleanly:
  facebook   Meta's own code and weights in PyTorch, 32-bit, on the Mac GPU (MPS)
  mlx-bf16   stem_fission_mlx_fast.py, bfloat16
  mlx-fp32   stem_fission_mlx_fast.py, 32-bit
  mlx-fp16   stem_fission_mlx_fast.py, float16, without slicing (--slice 0)
  mlx-slice  the same with slicing, which is that script's default

Meta's code needs too much memory for a 16 GB Mac because every block processes all
sequences at once. Here it gets two changes that do not alter the maths: the transformer
blocks run in slices (--slice), and the audio encoder is unloaded before the separator starts.

Setup: put this file next to stem_fission_mlx_fast.py, then
  git clone https://github.com/facebookresearch/stem-fission
  python compare_stem_fission.py song.wav --weights-dir "/path/to/weights"
"""
import argparse
import gc
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 44100
VARIANTS = ("facebook", "mlx-bf16", "mlx-fp32", "mlx-fp16", "mlx-slice")
FULL_PASSES = {"v1-Large": 3, "v1-Small": 1, "dereverb-v1-Large": 1}  # refinement passes at --quality high
# chunks for a 5-minute file at overlap 2 (the dereverb model does not extend the edges)
SONG_CHUNKS = {"v1-Large": 76, "v1-Small": 76, "dereverb-v1-Large": 74}


def timed(function, runs, sync=lambda: None):
    """Runs function several times; returns the last result and all times."""
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        result = function()
        sync()
        times.append(time.perf_counter() - started)
    return result, times


def run_facebook(args, chunk):
    import torch

    sys.path.insert(0, str(args.facebook_repo))
    from stem_fission.encoder import AudioEncoder
    from stem_fission.models import MODELS
    from stem_fission.separator import AxialLayer, Separator, SpectralAttention, TransformerBlock

    device = torch.device(args.device)
    on_mps = device.type == "mps"
    sync = torch.mps.synchronize if on_mps else (lambda: None)

    def free():
        sync()
        if on_mps:
            torch.mps.empty_cache()  # otherwise MPS keeps every freed buffer and the Mac starts to swap

    def slice_calls(module_class, dim):
        # sequences along dim never see each other in these modules, so slicing gives the same result
        full_forward = module_class.forward

        def forward(self, x, *others):
            parts = [full_forward(self, part, *others) for part in x.split(args.slice, dim)]
            free()
            return torch.cat(parts, dim)

        module_class.forward = forward

    if args.slice:
        slice_calls(TransformerBlock, 0)  # one sequence per band (time) or per frame (bands)
        slice_calls(SpectralAttention, 1)  # one sequence per frame

    layers_done = [0]
    full_layer = AxialLayer.forward

    def layer_with_progress(self, *inputs):
        result = full_layer(self, *inputs)
        layers_done[0] += 1
        total = args.runs * 8 * (args.passes if FULL_PASSES[args.model] > 1 else 1)
        print(f"\r  separator layer {layers_done[0]}/{total}, {time.perf_counter() - started:.0f} s", end="", flush=True)
        return result

    AxialLayer.forward = layer_with_progress
    started = time.perf_counter()
    peak, stop = [0], threading.Event()

    def watch_memory():
        while not stop.wait(0.02):
            peak[0] = max(peak[0], torch.mps.driver_allocated_memory())

    if on_mps:
        threading.Thread(target=watch_memory, daemon=True).start()

    def load(module, config, filename):
        state = torch.load(args.weights_dir / filename, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            model = module(config)
        model.load_state_dict({name: tensor.to(device) for name, tensor in state.items()}, assign=True)
        return model.eval()

    spec = MODELS[args.model]
    names, filename = pick_separator(spec.separator_weights, args.stem)
    audio = torch.from_numpy(chunk[None]).to(device)
    with torch.inference_mode():
        encoder = load(AudioEncoder, spec.encoder, spec.encoder_weights)
        features, encoder_times = timed(lambda: encoder(audio), args.runs, sync)
        print(f"  encoder done, {time.perf_counter() - started:.0f} s", flush=True)
        del encoder
        gc.collect()
        if on_mps:
            torch.mps.empty_cache()
        separator = load(Separator, spec.separator, filename)
        output, separator_times = timed(lambda: separator(audio, features, args.passes).cpu(), args.runs, sync)
    stop.set()
    print()
    return names, output[0].numpy(), encoder_times, separator_times, peak[0]


def run_mlx(args, chunk, variant):
    import mlx.core as mx

    script = HERE / "stem_fission_mlx_fast.py"
    module_spec = importlib.util.spec_from_file_location("stem_fission_mlx", script)
    port = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(port)
    port.KERNEL_OPTIONS.update(fast_norm=True, fast_rope=True, slice=args.mlx_slice if variant == "mlx-slice" else 0)
    dtype = {"mlx-bf16": mx.bfloat16, "mlx-fp32": mx.float32, "mlx-fp16": mx.float16,
             "mlx-slice": mx.float16}[variant]

    names, _ = pick_separator(port.CONFIGS[args.model]["separators"], args.stem)
    encoder, separators = port.load_model(args.model, (args.stem,), args.weights_dir, dtype)
    separator = separators[names]
    encoder.enable_compile()
    separator.enable_compile("separator")
    mx.reset_peak_memory()

    def encode():
        features = encoder(mx.array(port.make_mel_encoder(chunk[None], encoder.cfg["loudest_channel"])))
        features = port.interp_features(features, math.ceil(chunk.shape[-1] / port.HOP))
        mx.eval(features)
        return features

    features, encoder_times = timed(encode, args.runs)
    mixture = mx.array(chunk[None])
    output, separator_times = timed(
        lambda: np.array(separator(mixture, features, args.passes).astype(mx.float32)), args.runs)
    return names, output[0], encoder_times, separator_times, mx.get_peak_memory()


def pick_separator(separators, stem):
    for names, filename in separators.items():
        if stem in names:
            return names, filename
    raise SystemExit(f"no separator for {stem}")


def read_chunk(args):
    import soundfile as sf

    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    if rate != SR:
        raise SystemExit(f"please use a {SR} Hz file (this one is {rate} Hz)")
    audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
    length = int(args.seconds * SR)
    if args.first_chunk:
        # the first chunk of a song at overlap 2: its first half is the opening, mirrored
        half = length // 2
        if len(audio) <= half:
            raise SystemExit("the file is too short for --first-chunk")
        return np.pad(audio.T, ((0, 0), (half, 0)), mode="reflect")[:, :length].copy()
    first = int(args.start * SR)
    if len(audio) < first + length:
        raise SystemExit("the file is too short for --start + --seconds")
    return audio[first : first + length].T.copy()


def snr(reference, estimate):
    error = float(((reference - estimate) ** 2).sum())
    return math.inf if error == 0 else 10 * math.log10(float((reference**2).sum()) / error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--facebook-repo", type=Path, default=HERE / "stem-fission")
    parser.add_argument("--model", choices=FULL_PASSES, default="v1-Large")
    parser.add_argument("--stem", choices=("vocals", "drums", "bass"),
                        help="default: drums, or vocals for the dereverb model")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--passes", type=int, default=1, help="refinement passes (default 1, to keep the test short)")
    parser.add_argument("--runs", type=int, default=2, help="runs per variant; the last one counts (default 2)")
    parser.add_argument("--start", type=float, default=8.0, help="start of the chunk in seconds")
    parser.add_argument("--first-chunk", action="store_true",
                        help="use the first chunk of a song as the separators see it (mirrored start), not --start")
    parser.add_argument("--seconds", type=float, default=8.0, help="chunk length (the model's own is 8)")
    parser.add_argument("--slice", type=int, default=32, help="sequences per slice in Meta's code; smaller = less memory; 0 = off")
    parser.add_argument("--mlx-slice", type=int, default=128, help="sequences per slice for mlx-slice (default 128)")
    parser.add_argument("--device", default="mps", help="PyTorch device for Meta's code")
    parser.add_argument("--output-dir", type=Path, default=Path("stem-fission-comparison"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    dereverb = args.model.startswith("dereverb")
    args.stem = args.stem or ("vocals" if dereverb else "drums")
    if dereverb and args.stem != "vocals":
        parser.error("the dereverb model only has the stem vocals")
    if dereverb and args.first_chunk:
        parser.error("--first-chunk does not apply to the dereverb model, which does not mirror the start")

    if args.worker:
        variant, result_file = args.worker.split("|", 1)
        chunk = read_chunk(args)
        runner = run_facebook(args, chunk) if variant == "facebook" else run_mlx(args, chunk, variant)
        names, output, encoder_times, separator_times, peak = runner
        np.save(result_file + ".npy", output)
        Path(result_file + ".json").write_text(json.dumps(dict(
            names=names, encoder=encoder_times, separator=separator_times, peak=peak)))
        return

    import soundfile as sf

    if "facebook" in args.variants and not (args.facebook_repo / "stem_fission").is_dir():
        parser.error(f"Meta's code is not in {args.facebook_repo}; clone it or pass --facebook-repo")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for variant in args.variants:
            print(f"Running {variant} ...", flush=True)
            result_file = str(Path(folder) / variant)
            failed = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", f"{variant}|{result_file}"]).returncode
            if failed:
                print(f"  {variant} failed (exit code {failed}), continuing with the others", flush=True)
                continue
            data = json.loads(Path(result_file + ".json").read_text())
            data["output"] = np.load(result_file + ".npy")
            results[variant] = data
            stem_audio = data["output"][data["names"].index(args.stem)]
            sf.write(args.output_dir / f"{args.stem}_{variant}.wav", stem_audio.T, SR, subtype="FLOAT")

    if not results:
        raise SystemExit("nothing finished")
    reference_name = next(name for name in ("facebook", "mlx-fp32", *results) if name in results)
    reference = results[reference_name]["output"]
    passes = args.passes if FULL_PASSES[args.model] > 1 else 1
    print(f"\n{args.model}, {args.stem}, one {args.seconds:g} s chunk, {passes} pass(es), run {args.runs} of {args.runs}")
    print(f"{'variant':10s} {'encoder':>9s} {'separator':>10s} {'speed':>7s} {'GPU peak':>9s} {'stem RMS':>9s} "
          f"{'SNR vs ' + reference_name:>16s} {'5 min song':>11s}")
    base = None
    for variant, data in results.items():
        encoder_time, separator_time = data["encoder"][-1], data["separator"][-1]
        # overlap 2, encoder once per chunk, all refinement passes
        chunk_time = encoder_time + separator_time * FULL_PASSES[args.model] / passes
        base = base or chunk_time
        peak = f"{data['peak'] / 1e9:.1f} GB" if data["peak"] else "n/a"
        quality = "reference" if variant == reference_name else f"{snr(reference, data['output']):.1f} dB"
        song = f"{SONG_CHUNKS[args.model] * chunk_time / 60:.0f} min" if args.seconds == 8 else "n/a"
        stem_audio = data["output"][data["names"].index(args.stem)]
        level = float(np.sqrt(np.mean(stem_audio.astype(np.float64) ** 2)))
        print(f"{variant:10s} {encoder_time:7.2f} s {separator_time:8.2f} s {base / chunk_time:6.2f}x "
                     f"{peak:>9s} {level:9.6f} {quality:>16s} {song:>11s}")
    print(f"speed = compared with {next(iter(results))}; the song time is an estimate for overlap 2 (high), this network only")
    print(f"Audio of every variant: {args.output_dir}")


if __name__ == "__main__":
    main()
