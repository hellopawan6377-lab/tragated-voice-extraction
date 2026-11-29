# TetraVoice Studio

Web application for **4-capsule tetrahedral microphone array** 3D sound source localization, multi-speaker voice separation, and speech noise removal.

## Features
- **Input Modes**:
  - Upload 4-channel WAV/FLAC/OGG (`A-format` FLU/FRD/BLD/BRU, `B-format AmbiX SN3D`, or `B-format FuMa`).
  - Built-in **3D Cocktail-Party Demo Generator** (2–4 simultaneous speakers + diffuse noise + room reverb).
  - **Live 4-Channel Microphone Capture** via WebAudio (`channelCount: 4`).
  - **Custom 3D Mix** from 2–4 individual mono voice clips placed at chosen azimuth/elevation angles.
- **DSP Pipeline (`dsp/`)**:
  - A-format to SN3D B-format conversion with tetrahedral capsule spacing & directivity equalization.
  - 3D spherical DoA localization using active acoustic intensity & Direct-Path Dominance (DPD) weighting.
  - Three separation modes: **Hybrid LCMV + Directional TF Masking**, **Null-Steered LCMV**, and **AuxIVA** (with Minimal Distortion Principle projection-back).
  - Multi-stage denoising: spatial diffuseness attenuation + decision-directed MMSE-LSA spectral suppression + 75 Hz high-pass filter.
- **Interactive Studio UI (`static/`)**:
  - 360° Polar Acoustic Radar with spherical heatmap and click-to-steer custom directions.
  - Synchronized waveform players for raw mix and each separated voice, with **Separated + Denoised** vs **Beamformed Only** A/B toggle and `.wav` / `.zip` export.

## Running Locally

```bash
python app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
