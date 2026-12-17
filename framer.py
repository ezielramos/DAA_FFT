"""Divide la señal en tramas con ventana Hann y 50% de traslape, y las vuelve a unir
(overlap-add). Con Hann periódica y salto N/2 las ventanas suman 1, así que la señal se
reconstruye sin "clics" en los bordes de cada trama."""
import numpy as np


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)   # periódica


class Framer:
    def __init__(self, signal: np.ndarray, n: int):
        self.n, self.hop = n, n // 2
        self.window = hann(n)
        # relleno: medio cuadro al inicio (para que la primera muestra tenga peso 1)
        # y ceros al final hasta completar tramas de tamaño exacto n (potencia de 2)
        body = -(-len(signal) // self.hop) * self.hop    # múltiplo de hop
        total = self.hop + body + self.hop
        self.padded = np.zeros(total, dtype=np.float64)
        self.padded[self.hop:self.hop + len(signal)] = signal
        self.length = len(signal)
        self.count = (total - n) // self.hop + 1
        self._tail = np.zeros(self.hop)              # segunda mitad pendiente de la trama anterior

    def frame(self, i: int) -> np.ndarray:
        s = i * self.hop
        return self.padded[s:s + self.n] * self.window

    def overlap_add(self, processed: np.ndarray) -> np.ndarray:
        """Recibe la trama procesada i y regresa las `hop` muestras ya terminadas."""
        done = self._tail + processed[:self.hop]
        self._tail = processed[self.hop:].copy()
        return done

    def time_of(self, i: int, sr: int) -> float:
        return max(0, i * self.hop - self.hop) / sr
