"""Web app for the signal analyzer."""
import joblib
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as sg
from scipy.signal import welch, spectrogram
from signal_generator import generate, rrc_taps
from dataset import MODS, SPS, ROLLOFF, features
from estimate import estimate

st.set_page_config(page_title="Wireless Signal Analyzer", page_icon="📡", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model_robust.joblib")

def show(fig, title, x="", y="", height=360):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=height,
                      template="plotly_dark", colorway=["#22d3ee", "#f472b6"],
                      paper_bgcolor="#111a2e", plot_bgcolor="#111a2e",
                      margin=dict(l=20, r=20, t=50, b=20))
    fig.update_xaxes(gridcolor="#1c3550")
    fig.update_yaxes(gridcolor="#1c3550")
    st.plotly_chart(fig, theme=None)

st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0e7490, #4338ca); border-radius: 16px;
       padding: 24px 30px; margin-bottom: 20px; color: white;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: 6px 0 0; opacity: .9;}
[data-testid="stMetric"] {background: rgba(30,45,80,.55); border: 1px solid #25345c; box-shadow: 0 8px 24px #0006;
       border-top: 3px solid #22d3ee; border-radius: 12px; padding: 14px 18px;}
</style>
<div class="hero">
  <h1>📡 Wireless Signal Analyzer</h1>
  <p>Modulation classification, SNR and bandwidth estimation on simulated signals</p>
  <p><b>Developed by:</b> Nimish Gaikwad &nbsp;|&nbsp; <b>Branch:</b> ET&amp;T</p>
</div>
""", unsafe_allow_html=True)

def signal_lab():
    with st.sidebar:
        st.header("Signal generator")
        wave = st.selectbox("Waveform", ["Sine", "Square", "Triangle", "Sawtooth", "Custom"])
        fs = st.number_input("Sampling rate (Hz)", 100, 1_000_000, 8000)
        f0 = st.number_input("Frequency (Hz)", 1.0, fs / 2.5, min(100.0, fs / 4))
        amp = st.slider("Amplitude (V)", 0.1, 5.0, 1.0)
        phase = st.slider("Phase (degrees)", -180, 180, 0)
        dc = st.slider("DC offset (V)", -5.0, 5.0, 0.0)
        noise = st.slider("Noise (V RMS)", 0.0, 1.0, 0.05)
        third = st.slider("3rd harmonic (Custom)", 0.0, 1.0, 0.3)
        kind = st.selectbox("Filter", ["None", "lowpass", "highpass", "bandpass", "bandstop", "Moving average"])
        cut = st.slider("Cutoff (Hz)", 1.0, fs / 2.5, fs / 10)
        file = st.file_uploader("Import CSV/TXT (last column)", type=["csv", "txt"])

    if file:
        try:
            v = np.genfromtxt(file, delimiter="," if file.name.endswith(".csv") else None)
            v = v[:, -1] if v.ndim == 2 else v
            v = v[np.isfinite(v)]
        except ValueError:
            v = np.array([])
        if v.size < 64:
            st.error("The file needs at least 64 numeric samples.")
            return
    else:
        ph = 2 * np.pi * f0 * np.arange(4096) / fs + np.radians(phase)
        shape = {"Sine": np.sin(ph), "Square": sg.square(ph),
                 "Triangle": sg.sawtooth(ph + np.pi / 2, 0.5), "Sawtooth": sg.sawtooth(ph),
                 "Custom": np.sin(ph) + third * np.sin(3 * ph)}[wave]
        v = dc + amp * shape + noise * np.random.default_rng(1).standard_normal(ph.size)

    y = v
    if kind == "Moving average":
        y = np.convolve(v, np.ones(8) / 8, mode="same")
    elif kind != "None":
        wn = [0.8 * cut, 1.2 * cut] if kind.startswith("band") else cut
        y = sg.sosfiltfilt(sg.butter(4, wn, kind, fs=fs, output="sos"), v)

    w = np.hanning(y.size)
    mag = 2 * np.abs(np.fft.rfft((y - y.mean()) * w)) / w.sum()
    freqs = np.fft.rfftfreq(y.size, 1 / fs)
    k = int(np.argmax(mag[2:])) + 2
    power = lambda c: np.sum(mag[max(c - 3, 0):c + 4] ** 2)
    fund = power(k)
    harm = sum(power(h * k) for h in range(2, 6) if h * k < mag.size - 3)
    rest = max(np.sum(mag[3:] ** 2) - fund - harm, 1e-20)
    l, c, r = np.log(mag[[k - 1, k, min(k + 1, mag.size - 1)]] + 1e-12)
    peak_hz = (k + 0.5 * (l - r) / (l - 2 * c + r - 1e-12)) * fs / y.size
    values = {"Frequency": f"{peak_hz:.1f} Hz", "Peak-to-peak": f"{np.ptp(y):.3f} V",
              "RMS": f"{np.sqrt(np.mean(y**2)):.3f} V", "DC offset": f"{y.mean():.3f} V",
              "SNR": f"{10 * np.log10(fund / rest):.1f} dB",
              "THD": f"{100 * np.sqrt(harm / fund):.1f} %"}
    for col, (label, value) in zip(st.columns(3) * 2, values.items()):
        col.metric(label, value)

    t = np.arange(y.size) / fs * 1000
    show(go.Figure([go.Scatter(x=t[:600], y=v[:600], name="Input"),
                    go.Scatter(x=t[:600], y=y[:600], name="Processed")]),
         "Oscilloscope", "Time (ms)", "Volts", 420)
    fig = go.Figure(go.Scatter(x=freqs, y=20 * np.log10(mag + 1e-6), name="FFT"))
    fig.add_annotation(x=freqs[k], y=20 * np.log10(mag[k] + 1e-6), text="Peak")
    fig.add_hline(y=20 * np.log10(np.median(mag) + 1e-6), line_dash="dot",
                  annotation_text="Noise floor")
    show(fig, "FFT spectrum", "Frequency (Hz)", "dBV")
    st.download_button("Export data CSV",
                       "time_ms,input,processed\n" + "\n".join(f"{a},{b},{c}" for a, b, c in zip(t, v, y)),
                       "signal.csv")

page = st.sidebar.radio("Navigation", ["Modulation Analyzer", "Signal Lab"])
if page == "Signal Lab":
    signal_lab()
    st.stop()

with st.sidebar:
    st.header("Input signal")
    source = st.radio("Source", ["Generate", "Upload .npy"], horizontal=True)
    if source == "Generate":
        mod = st.selectbox("Modulation", MODS, index=1)
        snr = st.slider("SNR (dB)", 0, 20, 15)
        offset = st.slider("Frequency offset", -0.001, 0.001, 0.0, 0.0001, format="%.4f")
        x = generate(mod, snr_db=snr, freq_offset=offset, rolloff=ROLLOFF, seed=1)
    else:
        file = st.file_uploader("Complex samples (8 per symbol, RRC 0.35)", type="npy")

if source != "Generate":
    if file is None:
        st.info("Upload a .npy file to begin.")
        st.stop()
    x = np.load(file)
    if x.ndim != 1 or not np.iscomplexobj(x) or x.size < 1024:
        st.error("The file must be a 1-D complex array with at least 1024 samples.")
        st.stop()

probs = load_model().predict_proba([features(x)])[0]
snr_est, bw = estimate(x)

for col, (label, value) in zip(st.columns(4), [
        ("Modulation", MODS[int(np.argmax(probs))]),
        ("Confidence", f"{probs.max():.0%}"),
        ("Estimated SNR", f"{snr_est:.1f} dB"),
        ("Bandwidth (cycles/sample)", f"{bw:.3f}")]):
    col.metric(label, value)

overview, time_tab, freq_tab = st.tabs(["Overview", "Time domain", "Frequency domain"])

with overview:
    left, right = st.columns(2)
    with left:
        s = np.convolve(x, rrc_taps(SPS, ROLLOFF), mode="same")[::SPS]
        fig = go.Figure(go.Scattergl(x=s.real, y=s.imag, mode="markers",
                                     marker=dict(size=4, opacity=0.6)))
        fig.update_yaxes(scaleanchor="x")
        show(fig, "Constellation (after matched filter)", "I", "Q", 420)
    with right:
        fig = go.Figure(go.Bar(x=MODS, y=probs * 100))
        fig.update_yaxes(range=[0, 100])
        show(fig, "Classifier confidence", y="%", height=420)

with time_tab:
    fig = go.Figure([go.Scatter(y=x.real[:300], name="I"),
                     go.Scatter(y=x.imag[:300], name="Q")])
    show(fig, "Waveform", "Sample", "Amplitude")

with freq_tab:
    f, p = welch(x, nperseg=256, return_onesided=False)
    show(go.Figure(go.Scatter(x=np.fft.fftshift(f), y=10 * np.log10(np.fft.fftshift(p) + 1e-12))),
         "Power spectrum", "Frequency (cycles/sample)", "dB")
    f, t, z = spectrogram(x, nperseg=128, return_onesided=False)
    show(go.Figure(go.Heatmap(x=t, y=np.fft.fftshift(f), colorscale="Viridis",
                              z=10 * np.log10(np.fft.fftshift(z, axes=0) + 1e-12))),
         "Spectrogram", "Sample", "Frequency")