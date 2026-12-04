# Project 47: Event-Driven Spiking Neural Networks for Neuromorphic Edge Vision

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15+-red.svg)](https://pytorch.org)
[![SpikingJelly](https://img.shields.io/badge/SpikingJelly-2.1.0-orange.svg)](https://github.com/fangwei123456/spikingjelly)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A complete neuromorphic gesture recognition prototype** demonstrating ultra-low-power edge vision via **event-driven Spiking Neural Networks (SNNs)**. Processes sparse ON/OFF brightness-change events instead of dense RGB frames, achieving **84–87.5% compute savings** and **87–99.5% input sparsity** on battery-constrained devices.

---

## 📐 Mathematical Foundations

### 1. Leaky Integrate-and-Fire (LIF) Neuron Dynamics

The fundamental spiking neuron model governing all layers:

```math
\tau \frac{dv(t)}{dt} = -v(t) + I_{\text{syn}}(t)
```

**Discrete-time update (Euler, step=1):**
```math
v[t] = v[t-1] + \frac{x[t] - v[t-1]}{\tau}, \quad \tau = 2.0
```

**Spike emission & reset:**
```math
s[t] = \Theta(v[t] - 1.0), \quad v[t] \leftarrow v[t] \cdot (1 - s[t])
```
where `Θ(·)` is the Heaviside step function. Implemented via `spikingjelly.activation_based.neuron.LIFNode(tau=2.0, detach_reset=True)`.

---

### 2. Surrogate Gradient Descent (ATan)

Since `∂s/∂v = 0` almost everywhere, we approximate the backward pass derivative:

```math
\frac{\partial s}{\partial v} \approx \sigma'_{\alpha}(v) = \frac{1}{\pi} \cdot \frac{\alpha}{1 + (\alpha v)^2}
```

**Forward:** `s = Θ(v - 1)` (binary spikes)  
**Backward:** `∂L/∂v = ∂L/∂s · σ'_α(v)` with `α = 2.0` (default `surrogate.ATan()`)

This enables **Backpropagation Through Time (BPTT)** through spiking layers.

---

### 3. DVSGestureNet Architecture

```
Input:  [T=8, B, 2, 128, 128]   # 8 time steps, 2 polarities (ON/OFF), 128×128

┌─────────────────────────────────────────────────────────────────┐
│  5 × Spiking Conv Blocks (channels: 2→16→32→64→128→128)        │
│  Each: Conv2d → BatchNorm2d → LIFNode(τ=2.0) → MaxPool2d(2)     │
│  Spatial: 128→64→32→16→8→4                                      │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│  2 × Spiking Linear Blocks                                      │
│  Linear(128×4×4=2048 → 512) → LIFNode                           │
│  Linear(512 → 110) → LIFNode                                    │
└─────────────────────────────────────────────────────────────────┘
                            ↓
                    VotingLayer(10)
                    11 classes × 10 neurons/class
                            ↓
                    Output: [T, B, 11] firing rates r_c = 1/T Σ_t s_{t,c}
```

**Total parameters:** 197,678  
**Step mode:** Multi-step (`functional.set_step_mode(model, 'm')`)

---

### 4. Temporal Integration: Equal-Event Binning (`split_by="number"`)

Unlike fixed-duration binning, DVS128Gesture uses **equal event count per bin**:

```math
\text{Given frame event counts } c_1, c_2, ..., c_N \text{ with total } E = \sum_{i=1}^N c_i
\text{Bin } k \text{ spans frames } [b_{k-1}, b_k) \text{ where } \sum_{i=b_{k-1}}^{b_k-1} c_i \approx \frac{k}{T}E
```

**Algorithm** (`snn_utils.py:bin_events_by_number`):
1. Compute cumulative sum: `cum[i] = Σ_{j≤i} c_j`
2. Target boundaries: `targets = linspace(0, E, T+1)[1:-1]`
3. `b_k = searchsorted(cum, targets[k])`
4. Sum frames within each bin → `binned[T, 2, 128, 128]`

**Property:** Invariant to gesture speed — fast/slow executions distribute events evenly across all 8 bins.

---

### 5. Domain-Adaptive Normalization: `log1p_max`

Bridges DVS event counts (0–286) and webcam events (1–5):

```math
z = \log(1 + x) \quad \text{(elementwise log1p)}
\hat{x} = \frac{z}{\max(z) + \epsilon} \quad \text{per clip, } \epsilon = 10^{-6}
```

**Why it works:**
- DVS: heavy bursts → `log1p` compresses dynamic range, max-scales to `[0,1]`
- Webcam: sparse events → `log1p` preserves relative ratios, max-scales to `[0,1]`
- Shared `BatchNorm2d` statistics and LIF threshold (1.0) work for both domains

---

### 6. Loss Function: MSE on Firing Rates

```math
\text{Output spikes } S \in [0,1]^{T \times B \times C}, \quad r_c = \frac{1}{T}\sum_{t=1}^T S_{t,c}
\text{Target one-hot } y \in \{0,1\}^{B \times C}
\mathcal{L}_{\text{MSE}} = \frac{1}{BC}\sum_{b,c} (r_{b,c} - y_{b,c})^2
```

**Probability calibration** (inference):
```math
p_c = \text{softmax}(r_c \cdot \tau), \quad \tau = 10.0 \text{ (temperature)}
```

---

### 7. Webcam ON/OFF Event Generation

From consecutive frames `I_t, I_{t-1} ∈ ℝ^{128×128}`:

```math
\Delta = I_t - I_{t-1} \quad \text{(int16 difference)}
\Delta' = \Delta - \text{median}(\Delta) \quad \text{(global flicker compensation)}
\tau_{\text{adaptive}} = \max(12, \; 2.2 \cdot \text{MAD}(\Delta') + 2)
\text{ON:  } \Delta' > \tau_{\text{adaptive}}
\text{OFF: } \Delta' < -\tau_{\text{adaptive}}
```

**Despeckling (3×3 neighborhood):**
```math
\text{keep}(x,y) \iff \text{event}(x,y) \land \sum_{(i,j)\in\mathcal{N}_3(x,y)} \text{event}(i,j) \geq 2
```

---

### 8. PowerMonitor: Computational Efficiency Metrics

**Input Event Sparsity:**
```math
\text{Sparsity} = \left(1 - \frac{\text{active pixels}}{32,768}\right) \times 100\%
```

**Inference Reduction (event-gated skipping):**
```math
\text{Reduction} = \left(1 - \frac{N_{\text{inferences}}}{N_{\text{frames}}}\right) \times 100\%
```

**Estimated Synaptic Compute Saving (vs. dense CNN baseline):**
```math
\rho = \max(0.02, \; 1 - \text{mean\_sparsity}/100) \quad \text{(active density)}
\text{RelOps}_{\text{SNN}} = \frac{N_{\text{inferences}}}{N_{\text{frames}}} \cdot \rho
\text{Compute Saving} = (1 - \text{RelOps}_{\text{SNN}}) \times 100\%
```

**Typical results:** 87–99.5% sparsity, 84–87.5% inference reduction, 26–33 ms CPU latency.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PROJECT 47 ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐    ┌──────────────────┐    ┌─────────────────────────┐   │
│   │   DVS128    │    │  SpikingJelly    │    │   DVSGestureNet         │   │
│   │   Gesture   │───▶│  Frame Cache     │───▶│   (LIF + ATan)          │   │
│   │   Dataset   │    │  T=8, split_by=  │    │   197K params           │   │
│   │  (1176/288) │    │  "number"        │    │   76.39% test acc       │   │
│   └─────────────┘    └──────────────────┘    └───────────┬─────────────┘   │
│                                                          │                 │
│                    ┌─────────────────────────────────────┘                 │
│                    ▼                                                       │
│         ┌────────────────────────┐                                        │
│         │   Training Pipeline    │                                        │
│         │  AdamW(lr=3e-3, wd=1e-4)                                    │
│         │  CosineAnnealingLR       │                                        │
│         │  Aug: translate ±8px, binarize 20%                          │
│         │  Loss: MSE(rates, one-hot)                                    │
│         └───────────┬────────────┘                                        │
│                     │                                                     │
│         ┌───────────┴───────────┐          ┌────────────────────────┐    │
│         ▼                       ▼          ▼                        ▼    │
│   ┌──────────┐          ┌─────────────┐ ┌──────────┐          ┌──────────┐
│   │ checkpoint│          │ checkpoint_ │ │ checkpoint│         │  Webcam  │
│   │ _best.pth │          │ _latest.pth │ │ _webcam.pth│        │ Calibration│
│   └──────────┘          └─────────────┘ └──────────┘          └──────────┘
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                            INFERENCE PIPELINE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Webcam/DVS ──▶ Frame Diff ──▶ Median Comp. ──▶ Adaptive Thresh ──▶      │
│       │            (Δ)           (Δ - med)        (τ=max(12,2.2·MAD+2))   │
│       ▼                                                                   │
│  3×3 Despeckle ──▶ Sliding Window (40 frames) ──▶ Equal-Event Binning   │
│       │              (T×accum=40)                  (8 bins)             │
│       ▼                                                                    │
│  log1p_max Norm ──▶ [8,1,2,128,128] ──▶ SNN Forward ──▶ Firing Rates   │
│       │                                                          │       │
│       ▼                                                          ▼       │
│  PowerMonitor ◀── EMA Smoothing ◀── Softmax(τ=10) ◀── VotingLayer(10)   │
│   (sparsity,                                                         │
│    compute saving,                                                  │
│    latency, CPU%)                                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **DVS128Gesture Test Accuracy** | 76.39% (checkpoint_best.pth) |
| **Webcam Calibrated Accuracy** | 91.7% (from 66.7% baseline) |
| **Demo Mode Accuracy (30 clips)** | 93.33% |
| **Input Event Sparsity** | 87–99.5% |
| **Inference Reduction** | 84–87.5% |
| **Est. Compute Saving vs CNN** | 84–87.5% |
| **Avg. Latency (CPU)** | 26–33 ms |
| **Model Size** | 197,678 parameters |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- 4 GB+ RAM (8 GB recommended for RAM preload training)
- Webcam (optional — DVS demo mode works without)

### Installation
```bash
git clone https://github.com/hackeranshuman/Neuromorphic-Edge-Vision.git
cd Neuromorphic-Edge-Vision
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### Dataset Setup (Required for Training/Eval)
1. Download `DvsGesture.tar.gz` (2.9 GB) from [IBM Box](https://ibm.ent.box.com/s/3hiq58ww1pbbjrinh367ykfdf60xsfm8)
2. Place at `DVS128Gesture/download/DvsGesture.tar.gz`
3. Extract & build frame cache:
```bash
python extract.py
```
*First run takes 3–5 minutes; subsequent runs use cached frames.*

---

## 🎮 Usage

### 1. Real-Time Demo (No Webcam Needed)
```bash
python realtime_snn_new2.py --demo-dvs
```
Streams real DVS128Gesture test clips with ON/OFF viewer, probability bars, PowerMonitor.

### 2. Live Webcam Recognition
```bash
python realtime_snn_new2.py
```
**Controls:** `M`=mirror, `+`/`-`=threshold, `R`=reset buffer, `Q`=quit & save report.

### 3. Web Dashboard
```bash
python app.py
```
Open `http://127.0.0.1:5000` — MJPEG video/events streams, live probabilities, PowerMonitor charts.

### 4. Webcam Calibration (Few-Shot Fine-Tuning)
```bash
python calibrate_webcam.py --quick
# Records 5 gestures × 3 clips, fine-tunes with DVS replay (prevents forgetting)
```
**Result:** 66.7% → 91.7% on user webcam clips.

### 5. Full Evaluation
```bash
python evaluate_snn.py
```
Outputs accuracy, classification report, confusion matrix on 288 test clips.

### 6. Training from Scratch
```bash
# Simple
python train_snn.py

# Optimized (RAM preload, threading, resume)
python train_snn_max_thread.py --threads 8 --epochs 12
```

---

## 📁 Project Structure

```
Neuromorphic-Edge-Vision/
├── README.md                      # This file
├── PROJECT_EXPLANATION_GUIDE.md   # Plain-English explanation & Q&A
├── requirements.txt               # Dependencies
├── .gitignore
│
├── snn_utils.py                   # CORE: LIF net, log1p_max, event extraction, binning
├── train_snn.py                   # Simple training script
├── train_snn_max_thread.py        # CPU-optimized trainer (preload, resume)
├── evaluate_snn.py                # Full test evaluation + sklearn metrics
├── calibrate_webcam.py            # Webcam recording + mixed-replay fine-tuning
├── realtime_snn_new2.py           # Live inference + PowerMonitor
├── power_monitor.py               # Efficiency telemetry (sparsity, compute, latency)
├── extract.py                     # Dataset extraction + SpikingJelly frame cache
├── debug_snn.py                   # Spike activity diagnostics
├── app.py                         # Flask web dashboard
├── templates/index.html           # Web UI
│
├── runs/dvsgesture/               # Checkpoints & reports (gitignored)
│   ├── checkpoint_best.pth        # 76.39% test accuracy
│   ├── checkpoint_latest.pth      # Latest epoch
│   ├── checkpoint_webcam.pth      # Calibrated model
│   ├── power_metrics.json         # PowerMonitor session
│   └── power_report.png           # 2×2 efficiency charts
│
├── DVS128Gesture/                 # Dataset (gitignored — download separately)
│   ├── download/DvsGesture.tar.gz # 2.9 GB archive
│   ├── extract/                   # Extracted .aedat files
│   ├── events_np/                 # .npz event cache
│   └── frames_number_8_split_by_number/  # T=8 frame cache
│
└── webcam_calibration/            # User recordings (gitignored)
    └── <class_id>/clip_*.npz
```

---

## 🔬 Key Mathematical Innovations

| Component | Innovation |
|-----------|------------|
| **Temporal Binning** | `split_by="number"` — equal-event bins invariant to gesture speed |
| **Normalization** | `log1p_max` — bridges DVS (0–286) and webcam (1–5) dynamic ranges |
| **Event Generation** | Median-compensated differencing + adaptive threshold + 3×3 despeckling |
| **Gating** | `MIN_WINDOW_EVENTS=60` — SNN sleeps when idle (0 inferences) |
| **Smoothing** | EMA on probabilities: `p_t = α·p_new + (1-α)·p_{t-1}` |
| **Telemetry** | Compute saving estimate: `(1 - (inf_rate × active_density)) × 100%` |

---

## 📚 References

1. **DVS128Gesture Dataset**: Amir et al., *A Low Power, Fully Event-Based Gesture Recognition System*, CVPR 2017
2. **SpikingJelly**: Fang et al., *SpikingJelly: An Open-Source Machine Learning Platform for Spiking Neural Networks*, 2023
3. **Surrogate Gradients**: Neftci et al., *Surrogate Gradient Learning in Spiking Neural Networks*, IEEE Signal Processing Magazine 2019
4. **LIF Neuron**: Gerstner & Kistler, *Spiking Neuron Models*, Cambridge 2002

---

## 📄 License

MIT License — see `LICENSE` file.

---

## 🙏 Acknowledgments

- **IBM Research** for DVS128Gesture dataset
- **SpikingJelly team** (Fang et al.) for the SNN framework
- **PyTorch team** for the deep learning foundation

---

> **Built for neuromorphic edge vision** — where every spike counts, and silence computes for free. ⚡