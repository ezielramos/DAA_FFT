"""Gráfica de frecuencias que se actualiza conforme se procesa el audio."""
import matplotlib.pyplot as plt
import numpy as np


def to_db(mag: np.ndarray, ref: float) -> np.ndarray:
    return 20 * np.log10(np.maximum(mag, 1e-12) / ref)


class LiveSpectrum:
    def __init__(self, n: int, sr: int, cutoff: float, title: str):
        self.n, self.sr = n, sr
        half = n // 2
        self.freqs = np.arange(half) * sr / n
        self.ref = n / 4                                  # 0 dB ≈ senoide de amplitud 1 con ventana Hann
        self.closed = False

        plt.ion()
        self.fig, (self.ax, self.ax_t) = plt.subplots(2, 1, figsize=(10, 7),
                                                       gridspec_kw={"height_ratios": [3, 1]})
        self.fig.canvas.manager.set_window_title("FFT - filtro pasabajas")
        self.fig.canvas.mpl_connect("close_event", self._on_close)

        z = np.full(half, -120.0)
        (self.l_in,) = self.ax.plot(self.freqs, z, color="0.6", lw=1, label="original |X(f)|", animated=True)
        (self.l_out,) = self.ax.plot(self.freqs, z, color="tab:blue", lw=1.2, label="filtrada |Y(f)|", animated=True)
        self.ax.axvline(cutoff, color="tab:red", ls="--", lw=1, label=f"corte {cutoff:g} Hz")
        self.ax.set_xscale("symlog", linthresh=500)
        self.ax.set_xlim(0, sr / 2)
        self.ax.set_ylim(-140, 5)
        self.ax.set_xlabel("frecuencia (Hz)")
        self.ax.set_ylabel("magnitud (dB)")
        self.ax.grid(True, which="both", alpha=0.3)
        self.ax.legend(loc="upper right")
        self.ax.set_title(title)
        self.status = self.ax.text(0.01, 0.97, "", transform=self.ax.transAxes, va="top",
                                   family="monospace", animated=True)
        self.artists = None  # se llena abajo

        self.step = max(1, n // 512)                     # la forma de onda se dibuja con <= 512 puntos
        t = np.arange(0, n, self.step) / sr * 1000
        (self.w_in,) = self.ax_t.plot(t, np.zeros(len(t)), color="0.6", lw=0.8, label="entrada", animated=True)
        (self.w_out,) = self.ax_t.plot(t, np.zeros(len(t)), color="tab:blue", lw=0.8, label="salida", animated=True)
        self.ax_t.set_xlim(0, t[-1])
        self.ax_t.set_ylim(-1, 1)
        self.ax_t.set_xlabel("tiempo dentro de la trama (ms)")
        self.ax_t.legend(loc="upper right")
        self.artists = [self.l_in, self.l_out, self.w_in, self.w_out, self.status]
        self.fig.tight_layout()
        # Blitting: el fondo (ejes, etiquetas) se dibuja una vez y solo se redibujan
        # las líneas que cambian. Si la ventana cambia de tamaño se recaptura el fondo.
        self.bg = None
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        plt.show(block=False)
        plt.pause(0.1)

    def _on_draw(self, _event):
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        for a in self.artists:
            self.fig.draw_artist(a)

    def _on_close(self, _event):
        self.closed = True

    def update(self, X, Y, frame_in, frame_out, t_sec: float, done_pct: float):
        half = self.n // 2
        self.l_in.set_ydata(to_db(np.abs(X[:half]), self.ref))
        self.l_out.set_ydata(to_db(np.abs(Y[:half]), self.ref))
        self.w_in.set_ydata(frame_in[::self.step])
        self.w_out.set_ydata(frame_out[::self.step])
        m, s = divmod(t_sec, 60)
        self.status.set_text(f"{int(m):02d}:{s:05.2f}  ({done_pct:3.0f}%)")
        canvas = self.fig.canvas
        if self.bg is None:
            canvas.draw()
        canvas.restore_region(self.bg)
        for a in self.artists:
            self.fig.draw_artist(a)
        canvas.blit(self.ax.bbox)
        canvas.blit(self.ax_t.bbox)
        canvas.flush_events()

    def finish(self):
        plt.ioff()
        for a in self.artists:          # dejar visible el último cuadro al redimensionar
            a.set_animated(False)
        self.fig.canvas.draw_idle()
        if not self.closed:
            plt.show()
