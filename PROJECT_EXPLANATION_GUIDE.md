# Project 47 — Plain-English Explanation & Presentation / Viva Guide

Use this guide whenever someone asks you to explain **what Project 47 does, how it works internally, why it aligns with the problem statement, and how you built it**.

---

## 1. 30-Second Summary (What to Say First)

> *"Project 47 is an event-driven Spiking Neural Network prototype for ultra-low-power edge vision—like drones or IoT cameras. Instead of processing every pixel of every dense RGB frame like a normal CNN, our system only reacts to moving brightness changes (ON and OFF events). We trained SpikingJelly's `DVSGestureNet` using Leaky Integrate-and-Fire (LIF) neurons and `ATan` surrogate gradients on the DVS128Gesture neuromorphic dataset, connected it to a live webcam ON/OFF event emulator, added few-shot webcam calibration, and built a live `PowerMonitor` that tracks event sparsity, skipped idle frames, latency, and estimated compute savings."*

---

## 2. How to Explain the Problem Statement & Motivation

- **Why normal CNNs fail on battery-powered drones / IoT cameras:**
  A standard CNN runs heavy matrix multiplications across all pixels (`H × W × 3`) on every single frame (30–60 times per second), even when the room or sky is completely still. That drains batteries and adds latency.
- **How our Neuromorphic SNN solves it:**
  1. **Event-driven input:** It only creates **ON** (pixel got brighter, green) and **OFF** (pixel got darker, red) events where motion happens. Static background pixels produce `0`.
  2. **Event gating:** If total motion in the window is below `60` events (`MIN_WINDOW_EVENTS`), the SNN stays asleep (`Idle`) and runs **0 neural inferences**.
  3. **Leaky Integrate-and-Fire (LIF) neurons:** Neurons accumulate membrane voltage over `T = 8` time steps (`v = v + (x - v)/2.0`) and only fire a binary `1` spike when voltage crosses threshold `1.0`, then reset to `0`.

---

## 3. Step-by-Step Story: What Happens When You Wave Your Hand

If someone asks *"Walk me through what happens from the camera to the prediction label"*, explain these 6 steps:

1. **Camera Capture & Denoising (`snn_utils.py`):**
   OpenCV captures a webcam frame, converts it to grayscale, resizes it cleanly to `128×128` using `INTER_AREA` (so thin hand edges aren't lost), and applies a `3×3` Gaussian blur.
2. **ON/OFF Spike Generation (`extract_webcam_event_frame`):**
   It subtracts the previous frame (`current - previous`), subtracts the global median (so webcam auto-exposure brightness jumps don't create fake events), applies an adaptive threshold, and uses a `3×3` neighbor check (`>= 2` neighbors) to drop isolated single-pixel noise.
3. **Equal-Event Binning (`bin_events_by_number`):**
   The sliding window keeps the last 40 frames (~1.3 seconds at 30 FPS) and splits them into **8 temporal bins of equal event count**—matching how `DVS128Gesture` creates its 8 frames (`split_by="number"`). Extreme 1% hot-pixel outliers are clamped (`p99`).
4. **Shared `log1p_max` Normalization (`preprocess_event_clip`):**
   Compresses event counts with `log1p(x)` and scales each clip into `[0, 1]`. This bridges raw DVS event counts (up to `286`) and webcam event counts (`1–5`) so `DVSGestureNet`'s `BatchNorm2d` layers and LIF thresholds always fire reliably.
5. **Spiking Forward Pass (`DVSGestureNet`):**
   The `[8, 1, 2, 128, 128]` tensor runs through 5 spiking `Conv2d + BatchNorm2d + LIFNode + MaxPool2d` blocks, two spiking `Linear + LIFNode` layers, and `VotingLayer(10)` (10 output neurons per class × 11 classes = 110 neurons), producing class firing rates in `[0, 1]`. Afterwards, `functional.reset_net(model)` clears all neuron voltages.
6. **Smoothing & Efficiency Telemetry (`realtime_snn_new2.py` + `power_monitor.py`):**
   Firing rates are converted to probabilities (`softmax(rates * 10)`), smoothed with an EMA filter, and shown on screen alongside the **PowerMonitor** dashboard (`Inference Reduction %`, `Input Event Sparsity %`, `Est. Synaptic Compute Saving %`, and `Latency ms`).

---

## 4. Plain-English Cheat Sheet for Key Terms

| Term | Simple Meaning You Can Say |
| --- | --- |
| **DVS128Gesture** | IBM's neuromorphic camera dataset (`1,176` train, `288` test clips) of 11 hand/arm gestures recorded with a `128×128` event camera. |
| **ON / OFF Events** | `ON` (green) = pixel brightness increased; `OFF` (red) = pixel brightness decreased. Static pixels = `0`. |
| **LIF Neuron** | *Leaky Integrate-and-Fire*: adds incoming spikes into a voltage bucket (`v`) that slowly leaks (`tau=2.0`); when `v >= 1.0`, it fires a spike `1` and resets. |
| **ATan Surrogate Gradient** | A spike is a sharp step (`0` or `1`) whose true derivative is `0` almost everywhere, so backprop can't train it. We use the smooth `ATan` curve derivative during training so gradients flow. |
| **`VotingLayer(10)`** | Uses 10 spiking output neurons per gesture class and averages their spikes so one noisy neuron doesn't ruin the prediction. |
| **`reset_net(model)`** | Clears every LIF neuron's stored voltage back to `0` after each gesture window so previous gestures don't leak into the next one. |
| **`log1p_max`** | `log(1 + x) / max` normalization that puts heavy DVS event bursts and light webcam events onto the exact same `[0, 1]` scale. |
| **`split_by="number"`** | Splits a gesture into 8 bins with equal event counts per bin rather than fixed clock time, making predictions robust to gesture speed. |

---

## 5. Common Questions Someone Might Ask You (With Ready Answers)

**Q1: Why didn't you just use a normal CNN like ResNet or MobileNet?**
> *"Normal CNNs process full RGB frames every time step even when nothing is moving. Our project targets battery-constrained edge vision, where an event-driven SNN processes sparse ON/OFF motion changes, skips inference completely when idle, and tracks ~87%–99.5% input sparsity and ~84%–87.5% fewer model evaluations."*

**Q2: How do you train a spiking network if spikes (`0/1`) aren't differentiable?**
> *"We use Surrogate Gradient Descent (`surrogate.ATan()` in SpikingJelly). In the forward pass the neuron still emits crisp `0/1` spikes, while in the backward pass PyTorch uses the smooth `ATan` derivative so weights update via Backpropagation Through Time (BPTT)."*

**Q3: Why does a model trained on DVS128Gesture need calibration (`calibrate_webcam.py`) for a laptop webcam?**
> *"A real DVS128 neuromorphic camera captures microsecond events from a person standing 2–3 meters back against a static studio wall. A laptop webcam runs at 30 FPS with auto-exposure, closer framing, and room lighting. Calibration records 4 short clips per gesture on your own camera and fine-tunes with a DVS replay subset—boosting accuracy on our recorded webcam clips from `66.7%` to `91.7%` without forgetting DVS128Gesture."*

**Q4: Does `PowerMonitor` measure real hardware watts?**
> *"No—we explicitly report it honestly as computational efficiency telemetry, not a hardware watt-meter. It measures real frame skipping, input event sparsity, process CPU time, and reaction latency (`~26–33 ms` on CPU), and estimates synaptic compute savings against an every-frame dense CNN baseline."*

**Q5: How can I demonstrate the project even if there is no webcam or lighting is bad?**
> *"Run `.\.venv\Scripts\python.exe -u .\realtime_snn_new2.py --demo-dvs` to stream real neuromorphic DVS128Gesture test clips live with the ON/OFF spike viewer, 11-class probability bars, and the PowerMonitor efficiency dashboard (scoring `93.33%` on the first 30 test clips at `27.6 ms` average latency)."*
