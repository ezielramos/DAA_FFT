"""Lectura y escritura de archivos .wav (PCM) con la biblioteca estándar `wave`."""
import wave

import numpy as np


def read_wav(path: str):
    """Regresa (muestras float32 en [-1, 1] en mono, frecuencia de muestreo)."""
    with wave.open(path, "rb") as w:
        channels, width, sr, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(nframes)

    if width == 1:                                   # 8 bits: sin signo
        data = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:                                 # 24 bits: se expande a 32
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        i32 = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        i32 = np.where(i32 & 0x800000, i32 - (1 << 24), i32)
        data = i32.astype(np.float32) / (1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, "<i4").astype(np.float32) / (1 << 31)
    else:
        raise ValueError(f"tamaño de muestra no soportado: {width} bytes")

    data = data.reshape(-1, channels).mean(axis=1)   # estéreo -> mono
    return data.astype(np.float32), sr


def write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    """Escribe muestras float en [-1, 1] como PCM de 16 bits mono."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
