# AI Deepfake Interaction System
> **CENG 384 · Digital Signal Processing · Course Project**  
> Group Project by Yusuf Yılmaz, Alperen Enes Yaman, Yiğit Burak Çetin, Hani Saleh Ali Saad Al-Shalal, & Mustafa Özkürkcü.

---

An advanced, interactive deepfake synthesis and evaluation platform. This system implements state-of-the-art AI and Digital Signal Processing (DSP) pipelines for real-time face swapping, high-fidelity voice cloning, text-to-speech prosody modification, and multi-participant virtual meeting simulations.

---

## 🌟 Key Module Features

### 🎙 1. High-Resolution Voice Cloning & Synthesis
*   **F5-TTS Integration**: One-shot voice cloning from a 3–10 second speaker reference.
*   **Speech-Optimized Phase Vocoder**: High-time-resolution STFT window framing (`n_fft=512`, `hop_length=128`) optimized for human speech dynamics ($\approx21\text{ms}$ frames) to eliminate metallic echoes and bubbling artifacts.
*   **Pure DSP Emotional Prosody Engine**: Clean emotional shaping (Happy, Sad, Angry, Whispering) using custom speed-stretching, gain profiles, pre/de-emphasis filters, and hyperbolic tangent soft-clipping saturation.

### 🎭 2. Ultra-Realistic Face Swap & Post-Processing
*   **buffalo_l & Inswapper 128**: Dense 106-landmark topological analysis for face alignment.
*   **Interactive Delaunay Mesh Visualization**: Live triangulation overlay demonstrating face tracking coverage.
*   **Strict Anatomical Hulls**: Constrains face swaps strictly to the facial features, eliminating hair, ears, and background bleeding.
*   **Pyramid Blending**: Multi-band frequency-domain blending using a 5-level Laplacian pyramid to seamlessly merge skin textures (computed on a padded face crop, then composited at full resolution).
*   **Per-Zone Colour Transfer**: Independent LAB-space colour correction for forehead, cheeks, nose, chin and mouth so lighting gradients survive the blend.
*   **CodeFormer / GFPGAN ONNX Face Restoration**: Integrated HD face restoration (CodeFormer preferred, GFPGAN fallback) for crisp high-resolution outputs.
*   **Confined Unsharp Mask**: Recovers skin texture lost during blending without affecting the surrounding frame.

### 💬 3. Multi-Tier Conversational AI personality
*   **Dynamic API Cascade**: Automatic fallback chain from Gemini 2.5 Flash → Groq (Llama 3.1 8B → Llama 3.3 70B) → offline keyword personality matcher.

### 📊 4. Academic Quality & Safety Evaluation
*   **Quantitative Metrics**: Dynamic calculation of SSIM, PSNR (image quality), MCD (Mel-Cepstral Distortion), and SNR (signal-to-noise ratio).
*   **Visual & Audio Watermarking**: Mandatory visual disclosure stamping and near-ultrasonic sine watermarking ($95\%$ Nyquist frequency limit) for ethics compliance.
*   **Persistent Metrics Logger**: Auto-saves every run's quality metrics into `session_metrics.csv` for student download.

---

## 🚀 Quickstart Guide

### Prerequisites
*   Python 3.11
*   Microsoft Visual C++ Build Tools (required for some packages)

### 1. Install Dependencies
`torch` / `torchaudio` 2.5.1 are **not published on PyPI** (the build tag `+cu121` only exists on the PyTorch wheel index), so they must be installed first:

```bash
python -m venv venv311
.\venv311\Scripts\activate
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For a CPU-only machine replace `cu121` with `cpu` in the index URL.
Alternatively, just run `start_server.bat` — it detects a missing `venv311`, installs Python 3.11 dependencies, and starts the server.

### 2. Download Model Weights
Run the one-shot model downloader to fetch the face-swap and restoration models (inswapper_128, SimSwap, cross-face, blendswap, CodeFormer, GFPGAN). Every download is validated (size + ONNX header) and written atomically, so an interrupted transfer is never mistaken for a complete model:
```bash
python download_models.py
```

### 3. Launch Server
Start the FastAPI server:
```bash
.\start_server.bat
```
Once active, visit **[http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/)** in your browser to experience the premium interactive UI.

---

## 🛠 Directory Layout
```text
deepfake_interaction_system/
├── backend/                  # DSP core, model wrappers, FastAPI server routes
│   ├── core/                 # evaluation, watermarking, conversation
│   └── dsp_models/           # face_swap, face_restorer, voice_cloning
├── docs/                     # Academic specs (SRS, SDD) and CHANGES.txt
├── frontend/                 # Glassmorphic HTML5 / Vanilla JS UI client
├── logs_and_temp/            # Local scratch space (logs/logs are git-ignored)
├── create_test_assets.py     # Generates verification images & audio
├── test_api_endpoints.py     # End-to-end endpoint smoke tests
├── test_backend.py           # Health / TTS / voice upload checks
├── test_direct.py            # Direct module-level checks
├── test_voice_features.py    # Voice-feature regression checks
├── download_models.py        # Validated, atomic model downloader
├── generate_templates.py     # Placeholder face templates
├── requirements.txt          # Python package dependencies
├── start_server.bat          # One-click bootstrap + launch (Windows)
└── README.md                 # Project overview and quickstart
```
Tests read `BASE_URL` from the environment (default `http://127.0.0.1:8000`), so they can be pointed at a running server.

---

## 🎓 Academic DSP Context & Formulas
This project acts as an educational showcase for time-domain and frequency-domain digital signal manipulation:
*   **Mel-Cepstral Distortion**: Uses Mel-frequency cepstral coefficients (MFCCs) to calculate acoustic spectral distance between original and synthesized envelopes:
    $$\text{MCD} = \frac{10}{\ln 10} \sqrt{2 \sum_{i=1}^{13} (c_i - c_i')^2}$$
*   **Laplacian Pyramids**: Implements frequency band division where low-frequency skin tones and high-frequency hair/pore detail are processed separately:
    $$L_i = G_i - \text{Expand}(G_{i+1})$$
