"""Generate noisy BPSK, QPSK and 16-QAM baseband signals."""
import numpy as np
import matplotlib.pyplot as plt

levels = np.array([-3, -1, 1, 3])
CONSTELLATIONS = {
    "BPSK": np.array([-1, 1], dtype=complex),
    "QPSK": np.array([1+1j, -1+1j, -1-1j, 1-1j]),
    "16QAM": np.array([i + 1j*q for i in levels for q in levels]),
}

def rrc_taps(sps, beta, span=8):
    """Root raised cosine filter. beta: roll-off, span: length in symbols."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.zeros(t.size)
    for k, tk in enumerate(t):
        if np.isclose(tk, 0):
            h[k] = 1 - beta + 4 * beta / np.pi
        elif np.isclose(abs(tk), 1 / (4 * beta)):
            a = np.pi / (4 * beta)
            h[k] = beta / np.sqrt(2) * ((1 + 2/np.pi) * np.sin(a)
                                        + (1 - 2/np.pi) * np.cos(a))
        else:
            h[k] = (np.sin(np.pi * tk * (1 - beta))
                    + 4 * beta * tk * np.cos(np.pi * tk * (1 + beta))) / (
                    np.pi * tk * (1 - (4 * beta * tk) ** 2))
    return h / np.sqrt(np.sum(h ** 2))

def generate(mod, n_symbols=1000, sps=8, snr_db=20, freq_offset=0.0, seed=None, rolloff=None):
    """sps: samples per symbol. freq_offset: cycles per sample."""
    rng = np.random.default_rng(seed)
    points = CONSTELLATIONS[mod]
    points = points / np.sqrt(np.mean(np.abs(points)**2))    # unit power
    symbols = rng.choice(points, n_symbols)
    if rolloff is None:
        x = np.repeat(symbols, sps)                          # rectangular pulses
    else:
        up = np.zeros(n_symbols * sps, dtype=complex)
        up[::sps] = symbols
        x = np.sqrt(sps) * np.convolve(up, rrc_taps(sps, rolloff), mode="same")
    x = x * np.exp(2j * np.pi * freq_offset * np.arange(x.size))
    noise_power = 10 ** (-snr_db / 10)                       # SNR per sample
    noise = rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)
    return x + np.sqrt(noise_power / 2) * noise

if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, mod in zip(axes, CONSTELLATIONS):
        y = generate(mod, snr_db=20, seed=1)
        ax.scatter(y.real, y.imag, s=2)
        ax.set_title(mod)
        ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig("constellations.png", dpi=120)
    plt.show()