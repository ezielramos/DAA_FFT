# Proyecto 7 — Transformada rápida de Fourier (architecture plan)

Source algorithm: *ADA – Unidad 5*, section 5.6, slides 107–125 (slide 100 itself is the
Master Method; the FFT starts at 107). Key points taken from the slides:

- Divide: split `A(x)` into `A_even(x²)` and `A_odd(x²)` (slides 114, 118).
- Evaluate at the n complex roots of unity `ω_k = e^{2πik/n}` (slide 117) — note the **+** sign.
- Combine: `A(ω_k) = A_even(ω_k²) + ω_k·A_odd(ω_k²)`, `A(ω_{k+n/2}) = A_even(…) − ω_k·A_odd(…)`.
- Cost `T(n) = 2T(n/2) + O(n) = O(n log n)` (slide 120).
- Inverse: same algorithm with `ω⁻¹ = e^{−2πi/n}`, then divide by n (slide 123).

## 1. Rubric → component map (210 pts)

| Rubric item | Pts | Satisfied by |
|---|---|---|
| Lenguaje: Python | 10 | Whole project |
| Realiza la transformación (directa e inversa) | 50 | `fft_core.py` — own recursive `fft` / `ifft`, no `np.fft` in the pipeline |
| Entrada y salida (lee y escribe archivo) | 40 | `audio_io.py` — read `.wav`, write filtered `.wav` |
| Procesamiento (pasabajas, coeficientes altos ≈ 0) | 30 | `lowpass.py` — gain mask on FFT coefficients |
| Gráfica de frecuencias *conforme se procesa* | 30 | `live_plot.py` — spectrum redrawn every frame |
| Audio se escucha *durante* el procesamiento | 50 | `player.py` — streaming playback of each filtered frame |

The last two items (80 pts) mean the program must be a **streaming, frame-by-frame
pipeline**, not "transform the whole file, then plot, then play". That drives the design.

## 2. Pipeline

```
 entrada.wav
     │  audio_io.read_wav  → float32 samples in [-1,1], sample rate, mono mix
     ▼
 frames (N = 2048, power of 2, Hann window, 50% overlap)
     │
     ▼  for each frame:
 ┌──────────────────────────────────────────────────────────┐
 │ X = fft(frame)                (recursive, slides 114-120) │
 │ Y = X * lowpass_mask(N, sr, cutoff)                       │
 │ y = ifft(Y).real              (ω⁻¹ and /n, slide 123)     │
 │ overlap-add y into output buffer                          │
 │ live_plot.update(|X|, |Y|)    ← rubric: gráfica           │
 │ player.push(finished block)   ← rubric: audio             │
 └──────────────────────────────────────────────────────────┘
     │
     ▼  audio_io.write_wav
 salida.wav
```

## 3. Repository layout

```
FFT/
├── README.md              # Spanish: how to install, run, what each rubric item maps to
├── requirements.txt       # numpy, matplotlib, sounddevice  (scipy optional)
├── main.py                # CLI entry point, wires the pipeline together
├── fft_core.py            # fft(), ifft(), next_pow2()  ← the graded algorithm
├── lowpass.py             # lowpass_mask()
├── audio_io.py            # read_wav(), write_wav()
├── framer.py              # frame generator + overlap-add (OLA) reconstruction
├── player.py              # AudioPlayer: sounddevice OutputStream fed by a queue
├── live_plot.py           # LiveSpectrum: matplotlib figure updated per frame
├── make_test_signal.py    # generates audio/tonos.wav (440 Hz + 6 kHz)
├── tests/
│   └── test_fft.py        # correctness vs numpy, round-trip, small hand cases
├── audio/                 # inputs: tonos.wav + one real clip (voice/music, short)
└── salida/                # outputs written here (salida_*.wav)
```

## 4. Module contracts

### `fft_core.py` (50 pts — keep it readable, it is what you explain in the demo)
```python
def fft(a: np.ndarray) -> np.ndarray:          # len(a) must be a power of 2
    n = len(a)
    if n == 1: return a.astype(complex)
    even = fft(a[0::2]); odd = fft(a[1::2])     # dividir
    w = np.exp(2j * np.pi * np.arange(n // 2) / n)   # ω_k, slide 117 (+ sign)
    return np.concatenate([even + w * odd,      # A(ω_k)
                           even - w * odd])     # A(ω_{k+n/2}) = A(-ω_k)

def ifft(y): return _fft_with_sign(y, -1) / len(y)   # slide 123
```
- One private `_fft(a, sign)` does the recursion; `fft = _fft(a, +1)`, `ifft = _fft(y, −1)/n`.
- Recursion is the slide algorithm; numpy is only used for the vectorised combine step
  (keeps a 2048-point frame at a few ms, fast enough for real time). Explain this in the demo.
- **Sign convention:** the slides use `+2πi/n` for the forward transform, numpy uses `−`.
  So `fft(x) == conj(np.fft.fft(conj(x)))`. Magnitudes are identical for real audio, so
  plots and filtering are unaffected; tests must account for it.

### `lowpass.py` (30 pts)
```python
def lowpass_mask(n, sr, cutoff_hz, transition_hz=200) -> np.ndarray  # shape (n,)
```
- Bin k ↔ frequency `k·sr/n` for k ≤ n/2; bin `n−k` is the mirror (negative frequency).
  **Both** halves must be attenuated symmetrically or the output stops being real.
- Gain 1 below cutoff, raised-cosine roll-off over `transition_hz`, then a floor of ~1e-3
  ("se reducen casi a cero", per the rubric). The soft edge avoids audible ringing.

### `framer.py`
- Pad the signal at the end so every frame is exactly N (power of 2 — required by radix-2).
- Hann window, hop = N/2. Hann at 50% overlap sums to a constant, so overlap-add
  reconstructs the signal without clicks at frame borders. (Without OLA, the
  per-frame filtering produces an audible click every 46 ms — bad for the 50-pt audio item.)

### `audio_io.py` (40 pts)
- `read_wav(path) -> (samples: float32[n] , sr)`: stdlib `wave` + numpy; handle 16-bit PCM
  (and 24/32 if easy); stereo → mono average (or process each channel, see §7).
- `write_wav(path, samples, sr)`: clip to [-1,1], convert to int16, write.
- Accept `.wav` only; mention in README that mp3 must be converted first.

### `player.py` (50 pts)
- `sounddevice.OutputStream(samplerate=sr, channels=1, blocksize=hop, callback=…)`.
- Callback pulls the next block from a `queue.Queue(maxsize≈8)`; outputs silence on underrun.
- `push(block)` blocks when the queue is full → **playback paces the whole loop**, so
  processing, plot and sound stay in sync (plot leads audio by ≤ 8 hops ≈ 0.2 s).

### `live_plot.py` (30 pts)
- One figure: magnitude in dB vs frequency (0 … sr/2, only the first n/2 bins).
  Two lines — original `|X|` (grey) and filtered `|Y|` (colour) — plus a vertical line at
  the cutoff and a title with the current time `mm:ss`.
- Use `set_ydata` + `fig.canvas.draw_idle(); flush_events()` (or blitting); create the
  lines once. Fixed y-limits (e.g. −100…0 dB) so the plot does not jump.
- Optional: second subplot with the waveform of the current frame (in vs out).

### `main.py`
```
python main.py audio/tonos.wav --cutoff 1000 [--frame 2048] [--out salida/salida.wav] [--no-audio]
```
- Matplotlib must run on the main thread → the processing loop lives on the main thread;
  sounddevice's callback runs on its own thread. No other threads needed.
- On window close / Ctrl+C: stop the stream, still write whatever was processed.

## 5. Tests (`tests/test_fft.py`, run with `python -m pytest`)
1. `fft` vs numpy (accounting for the sign convention) for n = 1, 2, 8, 1024, random input.
2. `ifft(fft(x)) ≈ x`.
3. Hand case from the slides: n = 4 on `[1, 2, 3, 4]`.
4. Filter: a 440 Hz + 6 kHz tone, cutoff 1 kHz → 6 kHz peak drops > 40 dB, 440 Hz unchanged.
5. Non power of 2 input raises `ValueError`.

## 6. Demo script (in person)
1. Show `fft_core.py`, point at the even/odd split, ω_k and the inverse (slides 118, 123).
2. Run on `audio/tonos.wav`, cutoff 1 kHz: you hear the high whistle disappear and see
   the 6 kHz peak dropped in the live plot.
3. Run on a real clip (music/voice) with cutoff ~500 Hz: sounds "muffled / through a wall".
4. Open `salida/salida.wav` in any player to prove the output file exists.

## 7. Risks & decisions

- **`sounddevice` is not installed** and the machine runs Python 3.15. Install with
  `pip install sounddevice` and check it imports (it needs a `cffi` wheel for 3.15).
  Fallback if it fails: `pyaudio`, or a Python 3.12/3.13 venv.
- **Deadline is today** → build order: `fft_core` + tests → `audio_io` + `lowpass` + offline
  run writing `salida.wav` (already 130/210) → `player` → `live_plot` → OLA polish.
- Stereo: v1 mixes to mono (simplest, still satisfies every rubric item). Per-channel
  processing is a small follow-up.
- Real-time budget at 44.1 kHz, N = 2048, hop 1024: ~23 ms per hop for FFT + IFFT + plot.
  FFT/IFFT ≈ a few ms; matplotlib redraw is the bottleneck — if it lags, redraw every
  2nd–3rd frame (audio is unaffected because it is queued).
- Repository: `git init`, add `.gitignore` (`salida/`, `__pycache__/`), commit the
  small input clips in `audio/`, push to GitHub, submit the link.
