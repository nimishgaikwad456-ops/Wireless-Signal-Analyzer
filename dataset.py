"""Step 4: build a dataset of features for the classifier."""
import numpy as np
from signal_generator import generate, rrc_taps

MODS = ["BPSK", "QPSK", "16QAM"]
SPS, ROLLOFF = 8, 0.35

def features(x):
    # Matched filter, then one sample per symbol (symbol timing assumed known)
    s = np.convolve(x, rrc_taps(SPS, ROLLOFF), mode="same")[::SPS]
    s = s / np.sqrt(np.mean(np.abs(s) ** 2))
    a = np.abs(s)
    d = s[1:] * np.conj(s[:-1])          # phase differences resist frequency offset
    d = d / np.mean(np.abs(d))
    return [np.var(a),
            np.mean(a ** 4),
            np.abs(np.mean(d ** 2)),
            np.abs(np.mean(d ** 4))]

def build(n_per_class=2000, seed=0):
    rng = np.random.default_rng(seed)
    X, y, snrs = [], [], []
    for label, mod in enumerate(MODS):
        for _ in range(n_per_class):
            snr = rng.uniform(0, 20)
            x = generate(mod, snr_db=snr, freq_offset=rng.uniform(-0.001, 0.001),
                         rolloff=ROLLOFF, seed=int(rng.integers(1_000_000_000)))
            x = x * np.exp(1j * rng.uniform(0, 2 * np.pi))   # random phase
            X.append(features(x))
            y.append(label)
            snrs.append(snr)
    return np.array(X), np.array(y), np.array(snrs)

if __name__ == "__main__":
    X, y, snrs = build()
    np.savez("dataset.npz", X=X, y=y, snr=snrs)
    print("Saved dataset.npz:", X.shape[0], "signals,", X.shape[1], "features each")