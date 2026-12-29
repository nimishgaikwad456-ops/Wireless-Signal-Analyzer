"""Step 8: test under harder conditions, then improve by retraining."""
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from signal_generator import generate
from dataset import MODS, ROLLOFF, features

SNRS = [0, 5, 10, 15, 20]

def make(n, snr, seed):
    """Short signals (200 symbols) with random offset, phase and multipath."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, mod in enumerate(MODS):
        for _ in range(n):
            x = generate(mod, n_symbols=200, snr_db=snr, rolloff=ROLLOFF,
                         freq_offset=rng.uniform(-0.001, 0.001),
                         seed=int(rng.integers(1_000_000_000)))
            echo = 0.3 * rng.random() * np.exp(2j * np.pi * rng.random())
            x = x + echo * np.roll(x, int(rng.integers(1, 9)))   # multipath echo
            X.append(features(x * np.exp(2j * np.pi * rng.random())))
            y.append(label)
    return np.array(X), np.array(y)

old = joblib.load("model.joblib")

# Train a new model on harsh signals (seeds differ from the test seeds)
parts = [make(400, snr, seed=100 + snr) for snr in SNRS]
new = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=0)
new.fit(np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))

before, after = [], []
print("SNR | before | after")
for snr in SNRS:
    X, y = make(200, snr, seed=500 + snr)
    before.append(old.score(X, y))
    after.append(new.score(X, y))
    print(f"{snr:3d} | {before[-1]:6.1%} | {after[-1]:6.1%}")

joblib.dump(new, "model_robust.joblib")

plt.plot(SNRS, before, marker="o", label="Original model")
plt.plot(SNRS, after, marker="s", label="Retrained on harsh signals")
plt.xlabel("SNR (dB)")
plt.ylabel("Accuracy")
plt.title("Short signals with multipath")
plt.ylim(0, 1.05)
plt.legend()
plt.savefig("stress_results.png", dpi=120)
plt.show()