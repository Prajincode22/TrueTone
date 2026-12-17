# TrueTone

**Real-Time Cross-Lingual AI Voice Impersonation & Deepfake Defense System**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Wav2Vec2%20%7C%20AASIST-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Edge_Inference-005CED?logo=onnx&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

> *Detects the synthetic voice. Understands the intent. Verifies the actual person before a high-risk action.*

---

## Overview

Zero-shot voice cloning models can replicate a human voice from just **3–10 seconds** of public audio, enabling real-time vishing, fake family emergency scams, and "digital arrest" extortion. Legacy caller-ID filters and static voiceprint systems cannot detect neural vocoder artifacts during a live call, and English-only detectors fail on compressed 8–16 kHz Indian cellular audio.

**TrueTone** treats voice as a **risk signal, not identity**. Instead of relying on acoustic detection alone, it fuses cross-lingual acoustic forensics with real-time semantic intent analysis inside a deterministic **2D Decision Policy Engine**—evaluating live streams in **under 300 ms** without disrupting genuine calls.

---

## Key Features

- **Cross-Lingual Acoustic Forensics (`Wav2Vec2 XLS-R-300M`):** Pre-trained across 128 languages to maintain detection accuracy across Indian regional accents, code-mixed speech (Hinglish, Tanglish), and narrowband telecom codecs (Opus, G.711, AMR-WB).
- **Spectro-Temporal Graph Attention (`AASIST`):** Inspects raw audio frames for microscopic phase discontinuities and sub-band artifacts left by neural vocoders (e.g., HiFi-GAN, XTTS, ElevenLabs). Uses rolling median smoothing across consecutive windows to eliminate false spikes.
- **LLM Semantic Coercion Engine:** Analyzes rolling call transcripts in real time to extract structured JSON risk signals (`action`, `impact`, `urgency`), flagging social engineering cues such as urgent UPI transfers, OTP demands, and coercive threats.
- **Deterministic 2D Policy Engine:** Combines acoustic spoof probability with conversational action impact to trigger graduated interventions rather than binary call drops.
- **Live Security Dashboard:** WebSocket-powered frontend displaying real-time speech transcription, acoustic vs. semantic risk meters, dynamic security verdicts, and call-monitoring controls.
- **Privacy-by-Design Pipeline:** Audio chunks are processed in ephemeral memory buffers and discarded immediately after inference. No raw call audio is permanently stored—only auditable forensic telemetry logs.

---

## System Architecture

```mermaid
flowchart LR
    A[Live Audio Stream<br/>WebRTC / WebSockets] --> B[Chunking Engine<br/>200–500 ms / 4s Rolling Windows]
    B --> C[Acoustic Forensics<br/>Wav2Vec2 XLS-R-300M + AASIST]
    B --> D[Semantic Risk Engine<br/>ASR + Structured LLM Extraction]
    C -->|Spoof Probability| E[2D Deterministic Policy Engine]
    D -->|Action Impact & Urgency JSON| E
    E --> F[Live Dashboard / Alert Overlay<br/>Continue • Warn • Verify • Hold]
```

---

## 2D Decision Policy Matrix

TrueTone prevents false alarms on noisy genuine calls by introducing friction strictly proportional to combined risk:

| Acoustic Spoof Risk | Action Impact (Intent) | System Verdict | Automated Response |
| :---: | :---: | :---: | :--- |
| **Low** | **Low** | `SAFE` | Silent background monitoring; zero UI or call interruption. |
| **High** | **Low** | `WARN` | Displays non-intrusive visual alert; continues monitoring without blocking. |
| **Low** | **High** | `VERIFY` | Prompts out-of-band verification via a registered secondary/trusted device. |
| **High** | **High** | `HOLD` | Holds the sensitive action, triggers high-priority alert, and requires separate verification. |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Acoustic & ML Models** | PyTorch, Wav2Vec2 (`XLS-R-300M`), AASIST, ONNX Runtime (quantized inference) |
| **Semantic Analysis** | Structured LLM Output (validated JSON schemas) + local quantized SLM fallback |
| **Backend & Streaming** | Python, FastAPI, WebSockets, WebRTC |
| **Frontend Dashboard** | HTML5, CSS3, Tailwind CSS, JavaScript |
| **Edge / Next-Gen Core** *(in progress)* | C++ Headless Inference Engine, Kotlin / Jetpack Compose (Android Alert Overlay) |

---

## Getting Started

### Prerequisites
- Python 3.10+
- `pip` or `conda`
- (Optional) CUDA-compatible GPU or ONNX Runtime for accelerated inference

### Installation

```bash
# 1. Clone the repository
git clone [https://github.com/Prajincode22/TrueTone.git](https://github.com/Prajincode22/TrueTone.git)
cd TrueTone

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root with your required keys and model paths:

```env
LLM_API_KEY=your_api_key_here
MODEL_WEIGHTS_PATH=./models/aasist_xlsr.onnx
AUDIO_SAMPLE_RATE=16000
```

### Running Locally

```bash
# Start the FastAPI WebSocket backend (update module path if your entry point differs)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `frontend/index.html` in your browser (or serve it via your local dev server) and connect to the live WebSocket stream to begin real-time monitoring.

---

## Datasets & Evaluation Benchmarks

TrueTone's acoustic pipeline and robustness testing are anchored on established anti-spoofing benchmarks:
- **ASVspoof 2019 / 2021:** Logical Access (LA) and Deepfake (DF) evaluation protocols (AASIST benchmark: `0.83% EER` on ASVspoof 2019 LA).
- **CodecFake:** Detection of modern neural audio codec deepfakes.
- **RTCFake:** Out-of-domain robustness testing under telecom compression (`Opus`, `G.711`, `AMR-WB`) and simulated packet loss.

---

## Roadmap

- [x] Dual-model acoustic pipeline (`Wav2Vec2 XLS-R-300M` + `AASIST`)
- [x] FastAPI WebSocket streaming backend & 2D Policy Matrix
- [x] Real-time web monitoring dashboard (Tailwind CSS + JS)
- [ ] Quantized **C++ headless inference engine** for ultra-low-latency edge execution
- [ ] **Speaker voiceprint verification** layer to complement anti-spoofing detection
- [ ] **Android real-time call overlay** (Kotlin + Jetpack Compose) for native cellular calls

---

## Team

Built solely by **Prajin Sankar A.U (Team Horizon)** (Department of CSE – IoT, Nandha Engineering College) for **Smart India Hackathon (SIH) 2026** and the **Seva First Innovation Challenge**.

- **GitHub:** [@Prajincode22](https://github.com/Prajincode22)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
