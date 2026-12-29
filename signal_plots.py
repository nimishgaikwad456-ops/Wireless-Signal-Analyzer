"""Waveform, spectrum and spectrogram."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram
from signal_generator import generate

x = generate("QPSK", snr_db=20, seed=1, rolloff=0.35)
fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 7))

# Waveform: first 200 samples
a1.plot(x.real[:200], label="I")
a1.plot(x.imag[:200], label="Q")
a1.set(title="Waveform", xlabel="Sample", ylabel="Amplitude")
a1.legend()

# Spectrum (two-sided, because the signal is complex)
f, p = welch(x, fs=1.0, nperseg=256, return_onesided=False)
a2.plot(np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(p)))
a2.set(title="Power spectrum", xlabel="Frequency (cycles/sample)", ylabel="dB")

# Spectrogram
f, t, s = spectrogram(x, fs=1.0, nperseg=128, return_onesided=False)
a3.pcolormesh(t, np.fft.fftshift(f),
              10 * np.log10(np.fft.fftshift(s, axes=0)), shading="auto")
a3.set(title="Spectrogram", xlabel="Sample", ylabel="Frequency")

plt.tight_layout()
plt.show()