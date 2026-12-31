"""Tests that need neither the real weights nor a GPU: python -m pytest tests

The parity tests compare small random networks with Meta's code. They are skipped unless it is
cloned next to the script (see "Repeat the comparison" in the README) or in $STEM_FISSION_REPO.
"""
import hashlib
import math
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
META = Path(os.environ.get("STEM_FISSION_REPO", ROOT / "stem-fission"))
sys.path[:0] = [str(ROOT), str(META)]
import stem_fission_mlx_fast as port


class FakeNetwork:
    def enable_compile(self, *args, **kwargs):
        pass


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the command line with a separator that returns half of the mixture for every stem."""
    def fake_chunk(chunk, encoder, separators, *args, **kwargs):
        return np.stack([chunk * 0.5 / len(names) for names in separators for _ in names])

    def fake_load(name, wanted, *args):
        fake_load.calls += 1
        spec = port.CONFIGS[name]
        return FakeNetwork(), {names: FakeNetwork() for names in spec["separators"]
                               if spec["residual"] in wanted or set(names) & set(wanted)}

    fake_load.calls = 0
    monkeypatch.setattr(port, "separate_chunk", fake_chunk)
    monkeypatch.setattr(port, "load_model", fake_load)

    def main(audio, rate, *options):
        path = tmp_path / "song.wav"
        if audio is not None:
            sf.write(path, audio, rate, subtype="FLOAT")
        monkeypatch.setattr(sys, "argv", ["port", str(path), *options])
        port.main()
        return {p.stem.removeprefix("song_"): sf.read(p, dtype="float32") for p in tmp_path.glob("song_*.wav")}

    main.load = fake_load
    return main


def noise(seconds, rate):
    return np.random.default_rng(0).normal(0, 0.1, (int(seconds * rate), 2)).astype(np.float32)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_stems_add_up_to_the_input(run, rate):
    audio = noise(20, rate)
    stems = run(audio, rate, "--model", "v1-Large", "--quality", "high")
    assert set(stems) == {"vocals", "drums", "bass", "other"}
    assert all(got_rate == rate and data.shape == audio.shape for data, got_rate in stems.values())
    np.testing.assert_allclose(sum(data for data, _ in stems.values()), audio, atol=1e-5)


def test_only_the_residual_is_written(run):
    assert set(run(noise(3, 44100), 44100, "--model", "v1-Large", "--stems", "other")) == {"other"}


@pytest.mark.parametrize("rate", [44100, 48000])
def test_max_chunks_writes_a_partial_file(run, rate):
    stems = run(noise(30, rate), rate, "--model", "v1-Large", "--quality", "high", "--stems", "drums", "other",
                "--max-chunks", "2")
    # two chunks at overlap 2 end at 12 s of the extended song, which starts 4 s early
    assert {len(data) for data, _ in stems.values()} == {8 * rate}


def test_v1_small_can_write_some_stems(run):
    assert set(run(noise(3, 44100), 44100, "--stems", "vocals")) == {"vocals"}


def test_bad_input_and_output_stop_before_the_model_loads(run, tmp_path):
    with pytest.raises(SystemExit):
        run(None, 44100)
    with pytest.raises(SystemExit):
        run(np.zeros((0, 2), np.float32), 44100)
    (tmp_path / "blocked").write_text("a file, not a folder")
    with pytest.raises(SystemExit):
        run(noise(1, 44100), 44100, "--output-dir", str(tmp_path / "blocked"))
    assert run.load.calls == 0


def test_invalid_network_output_stops_the_run(run, monkeypatch, tmp_path):
    monkeypatch.setattr(port, "separate_chunk", lambda chunk, *a, **k: np.full((4, *chunk.shape), np.nan, np.float32))
    with pytest.raises(SystemExit, match="chunk 1"):
        run(noise(3, 44100), 44100)
    assert not list(tmp_path.glob("song_*.wav"))


def test_download_checks_the_hash(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    content = b"weights" * 1000
    good = f"model-{hashlib.sha256(content).hexdigest()[:8]}.pt"
    for name in (good, "model-00000000.pt"):
        (source / name).write_bytes(content)
    monkeypatch.setattr(port, "BASE", source.as_uri() + "/")
    weights = tmp_path / "weights"
    assert port.download_weight(good, weights).read_bytes() == content
    with pytest.raises(SystemExit, match="damaged"):
        port.download_weight("model-00000000.pt", weights)
    assert [p.name for p in weights.iterdir()] == [good]


def interrupt_after(monkeypatch, count):
    """Makes the run stop, as with Ctrl-C, after this many chunks; returns the list of computed chunks."""
    compute, computed = port.separate_chunk, []

    def chunk(audio, encoder, separators, *args, **kwargs):
        if len(computed) == count:
            raise KeyboardInterrupt
        computed.append(next(iter(separators)))
        return compute(audio, encoder, separators, *args, **kwargs)

    monkeypatch.setattr(port, "separate_chunk", chunk)
    return computed


LARGE = ("--model", "v1-Large", "--quality", "high")  # 20 s are 6 chunks per stem


def test_each_stem_is_saved_when_it_is_done(run, monkeypatch, tmp_path):
    interrupt_after(monkeypatch, 13)
    with pytest.raises(SystemExit, match="Stopped"):
        run(noise(20, 44100), 44100, *LARGE)
    assert {p.name for p in tmp_path.iterdir()} == {"song.wav", "song_drums.wav", "song_bass.wav"}


@pytest.mark.parametrize("stems, order", [
    ([], ["drums", "bass", "vocals"]),
    (["vocals", "drums"], ["vocals", "drums"]),
    (["bass", "vocals", "drums"], ["bass", "vocals", "drums"]),
    (["other", "vocals"], ["vocals", "drums", "bass"]),  # the residual needs all three and comes last
])
def test_stems_are_separated_in_the_order_given(run, monkeypatch, stems, order):
    computed = interrupt_after(monkeypatch, None)
    run(noise(3, 44100), 44100, *LARGE, *(["--stems", *stems] if stems else []))
    assert computed == [(name,) for name in order]


def test_resume_continues_with_identical_output(run, monkeypatch, tmp_path):
    audio = noise(20, 48000)
    expected = run(audio, 48000, *LARGE)
    for path in tmp_path.glob("song_*.wav"):
        path.unlink()
    with monkeypatch.context() as patch:
        interrupt_after(patch, 8)
        with pytest.raises(SystemExit, match="Run the same command again"):
            run(audio, 48000, *LARGE, "--resume")
    (folder,) = tmp_path.glob("*.partial")
    # the test writes the song again for every run, so its file header (a time stamp) may differ
    damaged = folder / "bass_00001.npy"
    damaged.write_bytes(damaged.read_bytes()[:1000])

    computed = interrupt_after(monkeypatch, None)
    # neither a short test nor other settings may touch the saved chunks
    run(audio, 48000, *LARGE, "--resume", "--max-chunks", "2", "--stems", "drums")
    assert computed == []
    run(audio, 48000, "--model", "v1-Large", "--quality", "medium", "--resume", "--stems", "drums")
    assert computed == [("drums",)] * 6
    computed.clear()
    stems = run(audio, 48000, *LARGE, "--resume")
    assert computed == [("bass",)] * 5 + [("vocals",)] * 6
    assert not list(tmp_path.glob("*.partial"))
    for name, (data, _) in expected.items():
        np.testing.assert_array_equal(stems[name][0], data)


SMALL = dict(dim=16, heads=2, bands=6, spectral_dim=8, spectral_heads=2, feature_layers=2)
VARIANTS = {
    "refinement": dict(SMALL, stems=1, refinement_passes=2, strides=(1, 1)),
    "pyramid": dict(SMALL, stems=4, conv_kernel=3, value_gain=True, strides=(1, 2, 4, 2, 1)),
    "band bias": dict(SMALL, stems=1, value_gain=True, band_bias=True, strides=(1, 1)),
}
DEFAULTS = dict(feature_dim=1024, refinement_passes=0, conv_kernel=0, value_gain=False, band_bias=False)


@pytest.mark.skipif(not (META / "stem_fission").is_dir(), reason="Meta's code is not cloned")
@pytest.mark.parametrize("size", [0, 5])
@pytest.mark.parametrize("variant", VARIANTS)
def test_matches_meta(variant, size, monkeypatch):
    from stem_fission.encoder import AudioEncoder, EncoderConfig
    from stem_fission.separator import Separator, SeparatorConfig

    def random(model):
        torch.manual_seed(0)
        for parameter in model.requires_grad_(False).parameters():
            parameter.normal_(std=0.1)
        return model

    monkeypatch.setitem(port.KERNEL_OPTIONS, "slice", size)
    loudest = variant == "band bias"
    config = VARIANTS[variant]
    meta_encoder = random(AudioEncoder(EncoderConfig(dim=128, depth=1, heads=2, loudest_channel=loudest)))
    meta_separator = random(Separator(SeparatorConfig(**config)))
    encoder = port.AudioEncoder(dict(dim=128, depth=1, heads=2, loudest_channel=loudest))
    separator = port.Separator({**DEFAULTS, **config})
    port._torch_to_mlx_state(encoder, meta_encoder.state_dict())
    port._torch_to_mlx_state(separator, meta_separator.state_dict())
    encoder.enable_compile()
    separator.enable_compile("separator")

    audio = noise(1, 44100).T[None].copy()
    features = meta_encoder(torch.from_numpy(audio))
    expected = meta_separator(torch.from_numpy(audio), features, 2).numpy()
    ours = port.interp_features(encoder(mx.array(port.make_mel_encoder(audio, loudest))),
                                math.ceil(audio.shape[-1] / port.HOP))
    np.testing.assert_allclose(np.asarray(ours), features.numpy(), atol=2e-3)
    got = np.asarray(separator(mx.array(audio), ours, 2))
    error = float(((got - expected) ** 2).sum())
    assert 10 * math.log10(float((expected**2).sum()) / error) > 80
