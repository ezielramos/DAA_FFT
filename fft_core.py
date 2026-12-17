"""Transformada rápida de Fourier recursiva (ADA - Unidad 5, sección 5.6).

Algoritmo de dividir y vencer visto en clase (diapositivas 114-123):

  * Dividir: A(x) = A_par(x^2) + x * A_impar(x^2)
  * Evaluar en las n raíces unitarias  w_k = e^(2*pi*i*k/n)
  * Combinar: A(w_k)       = A_par(w_k^2) + w_k * A_impar(w_k^2)
              A(w_{k+n/2}) = A_par(w_k^2) - w_k * A_impar(w_k^2)   (porque w_{k+n/2} = -w_k)
  * Costo: T(n) = 2T(n/2) + O(n)  =>  O(n log n)
  * Inversa: mismo algoritmo con w^-1 = e^(-2*pi*i/n) y dividiendo entre n.

Nota: se usa el signo de las diapositivas (+2*pi*i/n en la directa). NumPy usa el
signo contrario; las magnitudes (lo que se grafica y filtra) son idénticas.
"""
from functools import lru_cache

import numpy as np


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@lru_cache(maxsize=None)
def _roots(n: int, sign: int) -> np.ndarray:
    """w_k = e^(sign*2*pi*i*k/n), k = 0..n/2-1. Se calculan una sola vez por tamaño."""
    k = np.arange(n // 2)
    return np.exp(sign * 2j * np.pi * k / n)


def _fft(a: np.ndarray, sign: int) -> np.ndarray:
    """Recursión común a la directa (sign=+1) y a la inversa (sign=-1)."""
    n = len(a)
    if n == 1:                                   # caso base: polinomio constante
        return a.astype(complex)
    par = _fft(a[0::2], sign)                    # coeficientes a0, a2, a4, ...
    impar = _fft(a[1::2], sign)                  # coeficientes a1, a3, a5, ...
    w = _roots(n, sign)                          # raíces unitarias w_k (o w_k^-1)
    t = w * impar
    return np.concatenate([par + t,              # A(w_k),       k = 0 .. n/2-1
                           par - t])             # A(w_{k+n/2}) = A(-w_k)


def fft(a) -> np.ndarray:
    """Coeficientes -> puntos: evalúa A en las n raíces unitarias."""
    a = np.asarray(a)
    if not is_pow2(len(a)):
        raise ValueError(f"la longitud debe ser potencia de 2, se recibió {len(a)}")
    return _fft(a, +1)


def ifft(y) -> np.ndarray:
    """Puntos -> coeficientes: mismo algoritmo con w^-1, dividiendo entre n."""
    y = np.asarray(y)
    if not is_pow2(len(y)):
        raise ValueError(f"la longitud debe ser potencia de 2, se recibió {len(y)}")
    return _fft(y, -1) / len(y)
