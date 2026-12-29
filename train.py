"""Step 5: train and evaluate the modulation classifier."""
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from dataset import MODS

d = np.load("dataset.npz")
X_train, X_test, y_train, y_test, _, snr_test = train_test_split(
    d["X"], d["y"], d["snr"], test_size=0.25, random_state=0, stratify=d["y"])

model = RandomForestClassifier(n_estimators=100, random_state=0)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, pred):.2%}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=MODS, ax=a1)
a1.set_title("Confusion matrix")

edges = np.arange(0, 21, 2)
acc = [np.mean(pred[(snr_test >= lo) & (snr_test < lo + 2)]
               == y_test[(snr_test >= lo) & (snr_test < lo + 2)])
       for lo in edges[:-1]]
a2.plot(edges[:-1] + 1, acc, marker="o")
a2.set(title="Accuracy vs SNR", xlabel="SNR (dB)", ylabel="Accuracy", ylim=(0, 1.05))

plt.tight_layout()
plt.savefig("results.png", dpi=120)
plt.show()