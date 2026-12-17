"""Genera los audios de prueba en audio/:

  tonos.wav    440 Hz (La) + 6000 Hz (silbido agudo), 6 s.
               Con corte 1000 Hz el silbido desaparece y el La se conserva.
  melodia.wav  melodía con armónicos ricos + siseo de ruido blanco, ~8 s.
               Con corte ~800 Hz suena "apagada", como a través de una pared.
"""
import os

import numpy as np

from audio_io import write_wav

SR = 44100


def tonos(seconds=6.0):
    t = np.arange(int(SR * seconds)) / SR
    x = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)
    return fade(x)


def melodia():
    rng = np.random.default_rng(7)
    notes = [60, 64, 67, 72, 71, 67, 64, 62, 60, 65, 69, 72, 71, 67, 62, 60]   # MIDI
    dur = 0.5
    out = []
    for m in notes:
        f = 440 * 2 ** ((m - 69) / 12)
        t = np.arange(int(SR * dur)) / SR
        env = np.minimum(1, t / 0.01) * np.exp(-3 * t)
        # onda "de sierra" con 30 armónicos: mucho contenido agudo
        tone = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 31) if f * h < SR / 2)
        out.append(0.25 * env * tone)
    x = np.concatenate(out)
    x += 0.03 * rng.standard_normal(len(x))         # siseo
    return fade(x)


def fade(x, ms=20):
    n = int(SR * ms / 1000)
    r = np.linspace(0, 1, n)
    x[:n] *= r
    x[-n:] *= r[::-1]
    return x


if __name__ == "__main__":
    os.makedirs("audio", exist_ok=True)
    write_wav("audio/tonos.wav", tonos(), SR)
    write_wav("audio/melodia.wav", melodia(), SR)
    print("audio/tonos.wav y audio/melodia.wav generados")
