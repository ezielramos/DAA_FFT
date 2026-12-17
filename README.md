# Proyecto 7 — Transformada rápida de Fourier

Implementación en Python de la **FFT recursiva** vista en clase (ADA – Unidad 5, sección 5.6,
diapositivas 107–125), aplicada a un archivo de audio:

1. Lee un archivo `.wav`.
2. Lo procesa trama por trama con la **FFT directa** (implementación propia, recursiva).
3. Aplica un **filtro pasabajas**: los coeficientes por encima de la frecuencia de corte se reducen casi a cero.
4. Regresa al dominio del tiempo con la **FFT inversa**.
5. **Grafica las frecuencias** (original y filtrada) conforme se procesa.
6. **Reproduce el audio filtrado** mientras se procesa.
7. Escribe el resultado en un `.wav` de salida.

![Programa en ejecución con melodia.wav y corte en 800 Hz](docs/captura.png)

*`python main.py audio/melodia.wav --cutoff 800`. Arriba: espectro de la trama actual; en gris el
original y en azul el filtrado, que cae unos 60 dB después del corte (línea roja). Abajo: la forma de
onda de la trama; la salida (azul) es más suave porque se le quitaron los armónicos agudos.*

## Instalación

```
pip install -r requirements.txt
```

## Uso

```
python make_test_signal.py                      # genera audio/tonos.wav y audio/melodia.wav
python main.py audio/tonos.wav --cutoff 1000    # el silbido de 6 kHz desaparece, el La (440 Hz) queda
python main.py audio/melodia.wav --cutoff 800   # la melodía suena "apagada"
```

Opciones:

| Opción | Default | Descripción |
|---|---|---|
| `--cutoff HZ` | 1000 | frecuencia de corte del pasabajas |
| `--frame N` | 2048 | tamaño de trama (potencia de 2) |
| `--out RUTA` | `salida/<nombre>_pasabajas_<corte>Hz.wav` | archivo de salida |
| `--fps F` | 10 | cuadros por segundo de la gráfica |
| `--no-audio`, `--no-plot` | | desactivan reproducción / gráfica |

Se puede usar cualquier `.wav` PCM (8/16/24/32 bits, mono o estéreo; el estéreo se mezcla a mono).
Un `.mp3` debe convertirse primero a `.wav`.

## Pruebas

```
python -m pytest tests
```

Comparan la FFT con NumPy, verifican que `ifft(fft(x)) = x`, un caso a mano de n = 4 y que el
filtro elimina un tono de 6 kHz (> 40 dB) sin tocar uno de 440 Hz.

## Estructura

| Archivo | Rúbrica | Contenido |
|---|---|---|
| `fft_core.py` | Transformación directa e inversa (50) | `fft()` / `ifft()` recursivas |
| `audio_io.py` | Entrada y salida (40) | `read_wav()` / `write_wav()` |
| `lowpass.py` | Procesamiento (30) | máscara pasabajas sobre los coeficientes |
| `live_plot.py` | Gráfica de frecuencias (30) | espectro en vivo (dB vs Hz) + forma de onda |
| `player.py` | Audio (50) | reproducción en tiempo real con `sounddevice` |
| `framer.py` | | tramas con ventana Hann y 50 % de traslape (overlap-add) |
| `main.py` | | une todo el flujo |
| `make_test_signal.py` | | genera los audios de prueba |

## El algoritmo (diapositivas 114–123)

```
FFT(a, n):
    si n = 1: regresar a
    y_par   = FFT(a0, a2, ..., a_{n-2})
    y_impar = FFT(a1, a3, ..., a_{n-1})
    para k = 0 .. n/2-1:
        w_k = e^(2πik/n)
        y[k]       = y_par[k] + w_k · y_impar[k]
        y[k + n/2] = y_par[k] - w_k · y_impar[k]
    regresar y
```

- Costo: T(n) = 2T(n/2) + O(n) = O(n log n).
- Inversa: el mismo algoritmo con w⁻¹ = e^(−2πi/n), dividiendo el resultado entre n.
- Se usa el signo de las diapositivas (+ en la directa). NumPy usa el signo contrario; las magnitudes
  son idénticas para audio real. NumPy solo se usa para operar sobre arreglos (el paso de combinación
  se hace con vectores en vez de un `for`), no para calcular la transformada.

## Detalles de diseño

- **Tramas de 2048 muestras** (46 ms a 44.1 kHz): el algoritmo radix-2 requiere potencia de 2; la
  última trama se rellena con ceros.
- **Ventana Hann con 50 % de traslape (overlap-add):** filtrar cada trama por separado produciría un
  "clic" en cada borde; con Hann al 50 % las ventanas suman 1 y la señal se reconstruye sin cortes.
- **Filtro simétrico:** el coeficiente k (frecuencia k·sr/n) y su espejo n−k se atenúan igual, para que
  la inversa siga siendo una señal real. La bajada es suave (coseno, 200 Hz) para evitar resonancias, y
  la ganancia en la banda eliminada es 0.001 (−60 dB, "casi cero").
- **Tiempo real:** la reproducción marca el ritmo — la cola de audio tiene tamaño fijo y el procesamiento
  espera cuando va adelantado, así gráfica y sonido van sincronizados. La gráfica usa *blitting* y se
  redibuja a 10 fps para no quitarle tiempo a la FFT.
