import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fft_core import fft, ifft  # noqa: E402
from lowpass import lowpass_mask  # noqa: E402


def reference(x):
    # Convención de las diapositivas (+2*pi*i/n) expresada con numpy (que usa -)
    return np.conj(np.fft.fft(np.conj(x)))


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 1024, 2048])
def test_matches_numpy(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    assert np.allclose(fft(x), reference(x))


@pytest.mark.parametrize("n", [1, 8, 2048])
def test_round_trip(n):
    x = np.random.default_rng(0).standard_normal(n)
    assert np.allclose(ifft(fft(x)), x)


def test_small_hand_case():
    # A(x) = 1 + 2x + 3x^2 + 4x^3 en w = 1, i, -1, -i
    assert np.allclose(fft([1, 2, 3, 4]), [10, -2 - 2j, -2, -2 + 2j])


def test_real_signal_magnitude_same_as_numpy():
    x = np.random.default_rng(1).standard_normal(512)
    assert np.allclose(np.abs(fft(x)), np.abs(np.fft.fft(x)))


def test_not_power_of_two():
    with pytest.raises(ValueError):
        fft(np.zeros(6))
    with pytest.raises(ValueError):
        ifft(np.zeros(6))


def test_lowpass_removes_high_tone():
    sr, n = 44100, 4096
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 6000 * t)
    X = fft(x)
    Y = X * lowpass_mask(n, sr, 1000)
    y = ifft(Y)
    assert np.max(np.abs(y.imag)) < 1e-9           # la máscara simétrica deja la señal real
    k440, k6k = round(440 * n / sr), round(6000 * n / sr)
    assert abs(Y[k440]) == pytest.approx(abs(X[k440]))
    assert 20 * np.log10(abs(Y[k6k]) / abs(X[k6k])) < -40
