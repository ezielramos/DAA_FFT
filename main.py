"""Proyecto 7 - Transformada rápida de Fourier.

Lee un .wav, lo procesa trama por trama con la FFT recursiva, aplica un filtro
pasabajas, regresa al tiempo con la FFT inversa, grafica las frecuencias y reproduce
el audio mientras se procesa, y escribe el resultado en un .wav de salida.

    python main.py audio/tonos.wav --cutoff 1000
"""
import argparse
import os
import queue
import sys
import time

import numpy as np

from audio_io import read_wav, write_wav
from fft_core import fft, ifft, is_pow2
from framer import Framer
from lowpass import lowpass_mask


def parse_args():
    p = argparse.ArgumentParser(description="FFT recursiva + filtro pasabajas sobre un archivo .wav")
    p.add_argument("entrada", help="archivo .wav de entrada")
    p.add_argument("--cutoff", type=float, default=1000, help="frecuencia de corte en Hz (default 1000)")
    p.add_argument("--frame", type=int, default=2048, help="tamaño de trama, potencia de 2 (default 2048)")
    p.add_argument("--out", help="archivo .wav de salida (default salida/<nombre>_pasabajas_<corte>Hz.wav)")
    p.add_argument("--no-audio", action="store_true", help="no reproducir")
    p.add_argument("--no-plot", action="store_true", help="no graficar")
    p.add_argument("--fps", type=float, default=10, help="cuadros por segundo de la gráfica (default 10)")
    return p.parse_args()


def main():
    args = parse_args()
    if not is_pow2(args.frame):
        sys.exit("--frame debe ser potencia de 2 (p. ej. 1024, 2048, 4096)")

    signal, sr = read_wav(args.entrada)
    if args.cutoff <= 0 or args.cutoff >= sr / 2:
        sys.exit(f"--cutoff debe estar entre 0 y {sr / 2:g} Hz (frecuencia de Nyquist)")
    base = os.path.splitext(os.path.basename(args.entrada))[0]
    out_path = args.out or os.path.join("salida", f"{base}_pasabajas_{args.cutoff:g}Hz.wav")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    print(f"Entrada: {args.entrada}  ({len(signal) / sr:.1f} s, {sr} Hz)")
    print(f"Trama: {args.frame} muestras ({args.frame / sr * 1000:.1f} ms), corte: {args.cutoff:g} Hz")

    framer = Framer(signal, args.frame)
    mask = lowpass_mask(args.frame, sr, args.cutoff)

    plot = player = None
    if not args.no_plot:
        from live_plot import LiveSpectrum
        plot = LiveSpectrum(args.frame, sr, args.cutoff, os.path.basename(args.entrada))
    if not args.no_audio:
        from player import AudioPlayer
        player = AudioPlayer(sr, framer.hop)            # empieza a sonar cuando tiene colchón

    output = []
    t0 = time.perf_counter()
    last_draw = 0.0
    try:
        for i in range(framer.count):
            x = framer.frame(i)
            X = fft(x)                       # directa: tiempo -> frecuencia
            Y = X * mask                     # pasabajas: coeficientes altos ~ 0
            y = ifft(Y).real                 # inversa: frecuencia -> tiempo
            block = framer.overlap_add(y)
            output.append(block)

            if player:
                while True:                  # bloquea si va adelantado (reproducción marca el ritmo)
                    try:
                        player.push(block, timeout=0.05)
                        break
                    except queue.Full:
                        if plot:
                            plot.fig.canvas.flush_events()   # mantener la ventana viva
                        if plot and plot.closed:
                            raise KeyboardInterrupt
            if plot and plot.closed:
                raise KeyboardInterrupt
            if plot and (time.perf_counter() - last_draw >= 1 / args.fps or i == framer.count - 1):
                last_draw = time.perf_counter()
                plot.update(X, Y, x, y, framer.time_of(i, sr), 100 * (i + 1) / framer.count)
    except KeyboardInterrupt:
        print("\nInterrumpido; se guarda lo procesado hasta ahora.")
    elapsed = time.perf_counter() - t0

    result = np.concatenate(output)[framer.hop:framer.hop + framer.length] if output else np.zeros(0)
    write_wav(out_path, result, sr)
    print(f"Procesadas {len(output)} tramas en {elapsed:.1f} s -> {out_path}")

    if player:
        if player.underruns:
            print(f"Aviso: {player.underruns} cortes de audio (procesamiento más lento que la reproducción);"
                  " prueba --fps 8 o --frame 1024")
        player.drain()
        player.stop()
    if plot:
        plot.finish()


if __name__ == "__main__":
    main()
