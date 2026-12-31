# Stem Fission in MLX, for M1 Macs with 16 GB

An unofficial [MLX](https://github.com/ml-explore/mlx) port of Meta's
[Stem Fission](https://github.com/facebookresearch/stem-fission), which splits a song into vocals, drums,
bass and other. **It lets you run the large model on an M1 Mac with 16 GB of memory.** Meta's original PyTorch code
asked for about 26 GB on the same Mac and did not run. The output is practically the same as Meta's.

This is a side project and is not affiliated with Meta. The weights are not included; the script downloads
them from Meta's [Hugging Face page](https://huggingface.co/facebook/stem-fission).

## Speed

All times are from an M1 MacBook Pro (16 GB, macOS 15).

### The large model on 16 GB

Meta's original code processes everything in one go and has no option to split the work, so `v1-Large` does not fit
in 16 GB. This port works in slices by default and needs only **6.1 GB** of GPU memory for one stem
(9.2 GB without slices).

To compare the two on this Mac, my comparison script cuts Meta's work into slices too. **That slicing is not part of
Meta's code.** It does not change the output, only the memory needed.

Bass, one 8-second chunk, 1 pass:

| | Meta's code + my slicing (PyTorch, MPS, 32-bit) | This port without slices (`--slice 0`) | This port with `--slice 64` |
|---|---|---|---|
| Separator | 23.49 s | 14.75 s | **14.77 s** |
| Audio encoder | 2.34 s | 1.74 s | 1.73 s |
| Total | 25.83 s | 16.49 s | **16.50 s (1.6x faster)** |
| Peak GPU memory | 5.8 GB | 9.2 GB | **5.9 GB** |
| 5-minute song, one stem, `high` (estimate) | about 1 h 32 min | about 1 h | **about 1 h** |

At `high` quality (3 passes), one 8-second chunk takes 47 s per stem; more song times are
[below](#a-whole-song-with-v1-large-high-or-highest).

### Against Meta's PyTorch code: `v1-Small`

All four stems at once, one 8-second chunk:

| | Meta's code (PyTorch, MPS, 32-bit) | This port (MLX, float16) |
|---|---|---|
| Separator | 5.46 s | **3.50 s** |
| Audio encoder | 1.16 s | 0.94 s |
| Total | 6.62 s | **4.44 s (1.5x faster)** |
| Peak GPU memory | 9.8 GB | **4.5 GB** |
| 5-minute song (estimate) | about 8 min | **about 6 min** |

Here Meta's code fits in memory (its attention ran in slices), so this is a fair comparison of speed.
This port ran without slices (`--slice 0`).
`v1-Small` is about 30x faster than `v1-Large` at `high` with all its stems.
Meta recommends it for fast results and calls `v1-Large` its highest quality model.

### Against Meta's PyTorch code: `dereverb-v1-Large`

One 8-second chunk, with Meta's code cut into slices by my comparison script:

| | Meta's code (PyTorch, MPS, 32-bit) | This port (MLX, float16) |
|---|---|---|
| Separator | 24.40 s | **14.78 s** |
| Audio encoder | 2.40 s | 1.73 s |
| Total | 26.80 s | **16.51 s (1.6x faster)** |
| Peak GPU memory | **4.5 GB** | 9.3 GB |
| 5-minute file (estimate) | about 33 min | **about 20 min** |

Meta's code only gets down to 4.5 GB because of the added slices. This port ran without slices here (`--slice 0`).

### What slicing costs

By default the port processes 128 sequences at a time (`--slice 128`). That saves a lot of memory for a little time.
For `v1-Large`, one stem:

| | GPU memory | Time per chunk at `high` |
|---|---|---|
| `--slice 0` (no slicing) | 9.2 GB | **46.1 s** |
| **`--slice 128` (default)** | **6.1 GB** | 47.2 s (2% more) |
| `--slice 64` | 5.9 GB | 47.9 s (4% more) |

The other models were measured with `--slice 64` in one short test each: `dereverb-v1-Large` went from 9.3 to 5.9 GB
(about 6% more time) and `v1-Small` from 4.5 to 2.4 GB (no slowdown seen).

**Slicing does not change the sound.** 16 seconds of `v1-Large` bass at `high` were identical, sample for sample, with
`--slice 0`, `64` and `128`. The other two models were also identical with `--slice 64`. If you have enough free
memory, `--slice 0` is the fastest.

### Which number format (`v1-Large`)

Drums, `--quality high` (3 passes), second chunk of the run:

| Format | Time per chunk | Separator only |
|---|---|---|
| **float16 (default)** | **47.3 s** | **44.8 s** |
| bfloat16 | 56.9 s | 54.6 s (average of 7 chunks) |
| 32-bit | 82.0 s | 71.7 s |

The bfloat16 row comes from an earlier version of this script with the same optimizations. In the 32-bit run
the encoder was unusually slow in this chunk (10.1 s instead of 2.8 s), so the separator column is the fairer
comparison: float16 is 1.6x faster than 32-bit.

### A whole song with `v1-Large`: `high` or `highest`

Estimates for a 5-minute song in float16, calculated from the 47.3 s per chunk above:

| | `medium` | `high` | `highest` |
|---|---|---|---|
| Passes per chunk | 1 | 3 | 3 |
| Chunks covering each moment | 2 | 2 | 4 |
| Chunks in total | 76 | 76 | 153 |
| One stem | about 20 min | about 1 h | about 2 h |
| Vocals + drums + bass | about 1 h | about 3 h | about 6 h |

- `high` and `highest` run the same network with the same 3 passes. `highest` only averages twice as many
  overlapping chunks, so it takes twice as long.
- Averaging more chunks can help where chunks disagree, for example at the start of a song. I have not
  measured how much better it sounds.
- `high` is a good starting point. Try `highest` on a short clip and use it if you hear a difference.
- `v1-Large` defaults to `highest`, as in Meta's code, so add `--quality high` for the shorter time.

## Results: how close is the output?

Difference from the reference as signal-to-noise ratio (SNR). Higher is closer.

**On the M1**, this port in float16 against Meta's PyTorch code **on the same Mac GPU (MPS) in 32-bit** (one
8-second chunk, 1 pass). 32-bit is the reference because it rounds the least:

| Model and stem | SNR vs Meta, 32-bit on MPS | Level (RMS), Meta | Level (RMS), this port |
|---|---|---|---|
| `v1-Large`, bass | **54.0 dB** | 0.107517 | 0.107428 |
| `v1-Small`, all four stems (level: drums) | **59.5 dB** | 0.197664 | 0.197710 |
| `dereverb-v1-Large`, dry vocals | **71.5 dB** | 0.278650 | 0.278613 |

**On a CPU**, with the real weights and clips of 0.5–1 second. The 16-bit formats were emulated the way MLX's
GPU kernels work (16-bit values, 32-bit sums):

| Model | 32-bit port vs Meta | float16 vs 32-bit | bfloat16 vs 32-bit |
|---|---|---|---|
| `v1-Large` drums, 1 pass | 107.8 dB | **58.6 dB** | 43.8 dB |
| `v1-Large` drums, 3 passes | 137.3 dB | **78.6 dB** | – |
| `v1-Small` | 126.0 dB | **68.5 dB** | 46.8 dB |
| `dereverb-v1-Large` | 99.2 dB | **56.3 dB** | – |

These numbers show that the port does the same thing as Meta's code. They do not measure how good the
separation itself is.

## Compared with CUDA

**CUDA is faster, not better.** A modern NVIDIA GPU should be much faster than an M1, but it runs the same model
with the same weights, so the separation is not better there. The only difference is tiny rounding, and there
float16 on the Mac is even slightly closer to the exact result.

Meta's code uses **bfloat16** by default on NVIDIA GPUs and 32-bit everywhere else.

| | Format | Difference from 32-bit |
|---|---|---|
| Meta's code on CUDA | bfloat16 | `v1-Large` about 44 dB, `v1-Small` about 47 dB (both emulated) |
| This port on a Mac | float16 | `v1-Large` 54.0 dB, `v1-Small` 59.5 dB (both on the M1) |

- float16 is closer to 32-bit because it keeps 10 bits of fraction, bfloat16 only 7. Both differences are so small
  that I would not expect anyone to hear them.
- bfloat16 makes sense on CUDA: recent NVIDIA GPUs support it natively, and it can hold much larger numbers,
  so it does not overflow.
- The M1 GPU has no native bfloat16, but it has fast float16.
- **Not tested on a real NVIDIA GPU.** The bfloat16 number is emulated, and there is no CUDA speed here.

## Why float16 failed at first

My first float16 test sounded broken: only 3 dB SNR. The cause was a hand-written RMSNorm. It squares its
input, and in float16 anything above 256 overflows when squared (the largest float16 value is 65504).

MLX's `mx.fast.rms_norm` does this step in 32-bit internally. With it, the same emulated test went from
**8.1 dB to 58.6 dB**. If a model breaks in float16, check its normalization layers first.

## Usage

You need an Apple Silicon Mac and Python 3.10 or newer.

```bash
pip install mlx torch torchaudio numpy soundfile
```

You do not need to install Meta's `stem-fission` package: the model is rebuilt in MLX inside
`stem_fission_mlx_fast.py`, and only Meta's weights are downloaded on first use. PyTorch is used to read the
weights and to prepare the audio. Meta's code is only needed to [repeat the comparison](#repeat-the-comparison).

```bash
# three stems with the large model
python stem_fission_mlx_fast.py song.wav --model v1-Large --stems vocals drums bass --quality high

# quick test: only the first two chunks, with timings
python stem_fission_mlx_fast.py song.wav --model v1-Large --stems drums --quality high --max-chunks 2 --debug

# small model, all four stems
python stem_fission_mlx_fast.py song.wav --model v1-Small

# remove reverb from isolated vocals
python stem_fission_mlx_fast.py vocals.wav --model dereverb-v1-Large
```

`v1-Large` works in the order you give after `--stems`, or drums, bass, vocals if you leave it out. Each stem is saved as soon as it is done, so an interruption only costs the stem in progress (`other` and `reverb` come
last, because they are what remains). To lose no more than one chunk, add `--resume` from the start and run the same
command again after an interruption:

```bash
python stem_fission_mlx_fast.py song.wav --model v1-Large --stems vocals drums bass --resume
```

It keeps the finished chunks in a `.partial` folder in the output folder, about 2.8 MB per chunk and stem (roughly
1.3 GB for three stems of a 5-minute song at `highest`), and deletes them when all stems are saved. If you change the
song or a setting that affects the sound, it starts from the beginning.

While it runs, the script shows when it started, how long it has been running, and an estimate of when it will be done
(the times here are examples):

```text
Started: 2026-12-31 14:02:10
Chunk 12/76 (15%) | running 0:09:28 | left about 0:50:21 | ETA 15:02
```

The output is saved next to the input as `song_drums.wav` and so on, as 32-bit float WAV. The weights are
downloaded to `~/.cache/stem-fission` on first use.

| Option | Meaning |
|---|---|
| `--model` | `v1-Small` (default), `v1-Large` or `dereverb-v1-Large` |
| `--stems` | Stems to save, in the order to work on them. With `v1-Large`, each of vocals, drums and bass is a separate network, so fewer stems means less time. `other` is what remains, so it needs all three. `v1-Small` always computes all four, so choosing fewer only saves files, not time. |
| `--quality` | `medium`, `high` or `highest` (see above). Not used by the dereverb model, which has a single pass. |
| `--passes`, `--overlap` | Set the two parts of the quality setting separately. `--overlap 1.25` needs 48 chunks instead of 76 for 5 minutes; I have not judged its sound yet. |
| `--skip-silence` | Chunks with a peak below this level are skipped (default −90 dBFS) |
| `--slice N` | Process N sequences at a time to need less memory (default 128). `--slice 0` turns it off. Identical output, see [What slicing costs](#what-slicing-costs). |
| `--resume` | Keep finished chunks and continue from them after an interruption (off by default) |
| `--fp32`, `--bfloat16` | Use another number format instead of float16 |
| `--weights-dir`, `--output-dir` | Folders for the weights and the output |
| `--max-chunks N`, `--debug` | Process only the first N chunks / print timings |

## Repeat the comparison

`compare_stem_fission.py` runs Meta's code and this port on the same chunk, and prints speed, memory and SNR:

```bash
git clone https://github.com/facebookresearch/stem-fission
python compare_stem_fission.py song.wav --stem bass --variants facebook mlx-fp16 --weights-dir ~/.cache/stem-fission
```

Add `--model v1-Small` or `--model dereverb-v1-Large` to compare the other models.
The weights must already be in that folder. Meta's code runs in slices so that it needs less memory; on a CPU
the sliced output was identical to the original. The `v1-Small`
numbers above were made with an earlier version of this script that sliced only the attention step.
Add `mlx-slice` to `--variants` to measure this port with slicing.

## Tests

The tests need no weights and no GPU. They compare small random networks with Meta's code (skipped unless it is cloned
as above) and check the handling of files, sample rates and stems:

```bash
pip install pytest
python -m pytest tests
```

## Not tested yet

- How well `dereverb-v1-Large` removes reverb: it was measured on a full song, not on isolated vocals
- A whole song from start to finish; the song times are calculated
- M2 and newer Macs, and Macs with 8 GB. Results are welcome as an issue.

## Tried and not faster (M1, bfloat16)

- A custom Metal kernel for the feed-forward layers: about 1.8x slower or worse
- 8-bit weights in the feed-forward layers: about 15% slower
- Forcing the fused attention kernel, caching RoPE, compiling all layers as one graph: no gain
- Joining the q/k/v and gate projections: identical output, no gain

## Credits and license

This port was inspired by my earlier project
[mlx-separations-experiments](https://github.com/Mr-Negative/mlx-separations-experiments), an MLX runner for
BS-RoFormer and Mel-Band RoFormer models. The main speed ideas come from there: float16, MLX's fused RMSNorm and
RoPE, and `mx.compile`. If you use RoFormer models on a Mac, have a look at it too.

Stem Fission and its weights are by Meta, released under the MIT license; see the
[original repository](https://github.com/facebookresearch/stem-fission) and
[paper](https://arxiv.org/abs/2612.27694). Meta's audio encoder weights are derived from
[PupuM2D](https://github.com/sizigi/PupuM2D), also under the MIT license. This port is MIT licensed too, see
[LICENSE](LICENSE).

This project was made with **AI-augmented programming**: the code and this documentation were written with the help
of AI. The M1 numbers were measured on my own Mac.
