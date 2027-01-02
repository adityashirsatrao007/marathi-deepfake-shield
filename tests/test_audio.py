import numpy as np
import pytest

from src.audio_utils import CHUNK_SAMPLES, TARGET_SR, load_audio, resample, speech_chunks, split_chunks
from src.augment import phone_call, pink_noise
from src.detector import Probe
from tests.conftest import encode, tone


def level(wave, hz):
    spectrum = np.abs(np.fft.rfft(wave)) / len(wave)
    return spectrum[np.argmin(np.abs(np.fft.rfftfreq(len(wave), 1 / TARGET_SR) - hz))]


def test_resampling_does_not_alias():
    # 10 kHz cannot exist at 16 kHz sampling. Unfiltered, it would appear at 6 kHz.
    out = resample(tone(10_000, 1, sr=48_000), 48_000)
    assert len(out) == TARGET_SR
    assert level(out, 6_000) < 0.01 * level(tone(6_000, 1), 6_000)


@pytest.mark.parametrize("fmt", ["WAV", "FLAC", "OGG", "MP3"])
def test_stereo_files_become_mono(fmt):
    stereo = np.stack([tone(300, 2, sr=44_100), tone(300, 2, sr=44_100)], axis=1)
    wave = load_audio(encode(stereo, 44_100, fmt))
    assert wave.ndim == 1
    assert len(wave) == pytest.approx(2 * TARGET_SR, rel=0.06)  # MP3 adds padding


def test_last_chunk_is_padded():
    chunks = split_chunks(tone(200, 4))
    assert [len(c) for c in chunks] == [CHUNK_SAMPLES] * 2
    assert not chunks[1][TARGET_SR:].any()
    assert split_chunks(np.zeros(0)) == []


def test_silent_windows_are_skipped():
    wave = np.concatenate([tone(200, 3), np.zeros(CHUNK_SAMPLES), tone(200, 1.5)])
    assert [(i, sec) for i, _, sec in speech_chunks(wave)] == [(0, 3.0), (2, 1.5)]


def test_phone_call_removes_wideband_content():
    wave = (tone(1_000, 1) + tone(6_000, 1)) / 2
    out = phone_call(wave)
    assert len(out) == len(wave)
    assert level(out, 1_000) > 0.1
    assert level(out, 6_000) < 0.005


def test_pink_noise_hits_requested_snr():
    wave = tone(500, 2)
    noise = pink_noise(wave, 15.0, np.random.default_rng(0)) - wave
    assert 10 * np.log10(np.mean(wave**2) / np.mean(noise**2)) == pytest.approx(15, abs=0.1)


def test_probe_round_trip(tmp_path):
    probe = Probe(np.array([1.0, -2.0]), 0.5, layer=7, flag=0.4, block=0.8)
    probe.save(tmp_path / "p.npz")
    loaded = Probe.load(tmp_path / "p.npz")
    x = np.array([[0.3, 0.1]])
    assert loaded.predict(x) == pytest.approx(probe.predict(x))
    assert (loaded.layer, loaded.flag, loaded.block) == (7, 0.4, 0.8)
    assert [loaded.verdict(s) for s in (0.39, 0.4, 0.8)] == ["PASS", "FLAG", "BLOCK"]
