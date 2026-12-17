"""Filtro pasabajas en el dominio de la frecuencia."""
import numpy as np

FLOOR = 1e-3  # ganancia en la banda eliminada: "los coeficientes altos se reducen casi a cero" (-60 dB)


def lowpass_mask(n: int, sr: int, cutoff_hz: float, transition_hz: float = 200.0) -> np.ndarray:
    """Ganancia para cada uno de los n coeficientes de la FFT.

    El coeficiente k corresponde a la frecuencia k*sr/n para k <= n/2; el coeficiente
    n-k es su espejo (frecuencia negativa). Ambos se atenúan igual para que la
    transformada inversa siga siendo una señal real.

    Ganancia 1 debajo del corte, bajada suave (coseno) a lo largo de transition_hz
    para evitar "ringing" audible, y FLOOR por encima.
    """
    k = np.arange(n)
    freq = np.minimum(k, n - k) * sr / n          # |frecuencia| de cada coeficiente
    start, end = cutoff_hz - transition_hz / 2, cutoff_hz + transition_hz / 2
    gain = np.ones(n)
    band = (freq > start) & (freq < end)
    gain[band] = 0.5 * (1 + np.cos(np.pi * (freq[band] - start) / (end - start)))
    gain[freq >= end] = 0.0
    return np.maximum(gain, FLOOR)
