"""Reproducción en tiempo real: cada bloque filtrado se manda a la bocina en cuanto
está listo. La cola tiene tamaño fijo, así que `push` se bloquea cuando va adelantada:
la reproducción marca el ritmo del procesamiento y de la gráfica."""
import queue

import numpy as np
import sounddevice as sd


class AudioPlayer:
    def __init__(self, sr: int, blocksize: int, ahead: int = 8):
        self.blocksize = blocksize
        self.q: queue.Queue = queue.Queue(maxsize=ahead)
        self.played = 0                                  # bloques ya enviados a la bocina
        self.underruns = 0                               # veces que el procesamiento no alcanzó
        self.started = False
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32",
                                      blocksize=blocksize, callback=self._callback)

    def _callback(self, outdata, frames, time, status):
        try:
            block = self.q.get_nowait()
            outdata[:, 0] = block
            self.played += 1
        except queue.Empty:                              # subdesbordamiento: silencio
            outdata.fill(0)
            if self.played:
                self.underruns += 1

    def start(self):
        if not self.started:
            self.started = True
            self.stream.start()

    def push(self, block: np.ndarray, timeout: float | None = None):
        self.q.put(np.clip(block, -1, 1).astype(np.float32), timeout=timeout)
        if self.q.full():                                # arranca con la cola llena (colchón)
            self.start()

    def drain(self):
        """Espera a que termine de sonar lo que queda en la cola."""
        self.start()                                     # por si el audio era muy corto
        while not self.q.empty():
            sd.sleep(20)
        sd.sleep(int(1000 * self.blocksize / self.stream.samplerate) * 2)

    def stop(self):
        self.stream.stop()
        self.stream.close()
