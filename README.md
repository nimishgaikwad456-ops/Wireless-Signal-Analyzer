<!-- readme-templates:project -->
<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/block-party-hero-dark.svg">
  <img alt="Wireless-Signal-Analyzer. The name is built from bricks beside a blocky street concert, with a host on stage, an equaliser wall and a jumping crowd. 0 stars, 0 forks." src="./assets/block-party-hero-light.svg" width="100%">
</picture>
</p>

<p align="center"><b>Wireless-Signal-Analyzer</b></p>

<p align="center"><a href="#project-overview">Project overview</a> · <a href="#features">Features</a> · <a href="#installation">Installation</a> · <a href="#technologies-used">Technologies used</a> · <a href="#project-structure">Project structure</a></p>

## Project overview

Wireless Signal Analyzer is a Python-based application that combines Digital Signal Processing (DSP) and Machine Learning to analyze wireless communication signals.

It provides modulation classification, signal quality estimation, bandwidth analysis, and interactive signal visualization through a Streamlit web interface.

## Features

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/block-party-features-dark.svg">
  <img alt="The features as an album tracklist: Modulation Classification, SNR Estimation, Bandwidth Estimation, Signal Generation, Digital Filtering, Signal Visualization, Signal Lab." src="./assets/block-party-features-light.svg" width="100%">
</picture>
</p>

- Modulation Classification: Identifies BPSK, QPSK, and 16-QAM signals using Random Forest.
- SNR Estimation: Estimates Signal-to-Noise Ratio.
- Bandwidth Estimation: Analyzes signal bandwidth.
- Signal Generation: Generates different waveforms with adjustable parameters.
- Digital Filtering: Supports low-pass, high-pass, band-pass, and band-stop filters.
- Signal Visualization: Displays waveforms, FFT spectrum, spectrograms, and constellation diagrams.
- Signal Lab: Supports signal analysis, CSV/TXT uploads, and data export.

## Installation

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/block-party-install-dark.svg">
  <img alt="The install steps as an obstacle course: Clone (Get the code)." src="./assets/block-party-install-light.svg" width="100%">
</picture>
</p>

1. Clone the repository

git clone https://github.com/nimishgaikwad456-ops/Wireless-Signal-Analyzer.git

2. Install dependencies

pip install numpy scipy scikit-learn joblib streamlit plotly matplotlib

3. Run the application

python -m streamlit run app.py

## Technologies used

- Python
- NumPy & SciPy
- Scikit-learn
- Streamlit
- Plotly & Matplotlib
- Joblib

## Project structure

```text
Wireless-Signal-Analyzer/
├── .streamlit/
├── app.py
├── constellations.png
├── dataset.npz
├── dataset.py
├── estimate.py
├── model_robust.joblib
├── model.joblib
├── README.md
├── results.png
├── signal_generator.py
├── signal_plots.py
├── stress_results.png
├── stress_test.py
└── train.py
```

🔮 Future Scope

Real-time signal analysis using SDR hardware.

Support for additional modulation schemes.

Improved classification under different channel conditions.

Real-world wireless signal testing.

👨‍💻 Author

Nimish Gaikwad
B.Tech – Electronics & Telecommunication Engineering

Areas of Interest: Wireless Communication | DSP | Machine Learning | Embedded Systems

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/block-party-encore-dark.svg">
  <img alt="The whole crowd waving goodbye. Badge unlocked: You stayed for the encore." src="./assets/block-party-encore-light.svg" width="100%">
</picture>
</p>
