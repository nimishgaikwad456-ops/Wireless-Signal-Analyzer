# Wireless Signal Analyzer

A Python web app for signal analysis and modulation classification.

## Features
- Classifies BPSK, QPSK and 16-QAM, and estimates SNR and bandwidth
- Signal Lab: waveform generator, filters, measurements, FFT, CSV/TXT import and export

## Result (simulated, 200 symbols, multipath, 0 dB SNR)
Accuracy improved from 86.8% to 99.3% after retraining on harsh signals.


## Run
    pip install -r requirements.txt
    python -m streamlit run app.py

## Limitations
- Not tested with real radio hardware
- Symbol timing and roll-off are assumed known

## Author
Nimish Gaikwad, ET&T
