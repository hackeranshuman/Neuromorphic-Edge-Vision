# Project 47: Event-Driven Spiking Neural Networks (SNNs) for Neuromorphic Edge Vision

A neuromorphic gesture-recognition prototype built with **PyTorch** and **SpikingJelly**, trained on **DVS128Gesture** and equipped with real-time webcam ON/OFF event emulation, few-shot webcam calibration, and live efficiency telemetry (`PowerMonitor`).

## Project Structure

```text
project47/
├── .venv/                         # Python 3.12 virtual environment (recreate via requirements.txt when sharing)
├── requirements.txt               # Project dependencies
├── README.md                      # Quick-start & architecture overview
├── PROJECT_EXPLANATION_GUIDE.md   # Plain-English explanation & Viva/Review Q&A guide
├── Project_47_Full_Report.docx    # Full Word technical report with diagrams & key snippets
├── Project_47_Judge_Pitch_Guide.docx # Judge presentation & pitch guide
├── Project_47_Code_Reference_Guide.docx # File-by-file code reference, outputs & snippets
├── runs/dvsgesture/
│   ├── checkpoint_best.pth        # Base DVS128Gesture model (76.39% test accuracy)
│   ├── checkpoint_latest.pth      # Latest training checkpoint
│   ├── checkpoint_webcam.pth      # Webcam-calibrated checkpoint (auto-selected at runtime)
│   ├── power_metrics.json         # Latest PowerMonitor session metrics
│   └── power_report.png           # Latest PowerMonitor 2x2 efficiency chart
├── snn_utils.py                   # Shared DVSGestureNet builder, log1p_max norm, event extraction, equal-event binning
├── app.py                         # Simple Flask web dashboard (Camera + ON/OFF + Probabilities + PowerMonitor)
├── templates/index.html           # Web frontend UI for app.py
├── train_snn.py                   # Simple, clean SNN training script on DVS128Gesture
├── train_snn_max_thread.py        # CPU-optimized DVS128Gesture SNN trainer (with RAM preload & resume)
├── evaluate_snn.py                # 288-sample test accuracy, classification report & confusion matrix
├── calibrate_webcam.py            # Interactive webcam recorder & mixed-replay fine-tuner
├── realtime_snn_new2.py           # Real-time webcam, video, and --demo-dvs gesture predictor + PowerMonitor
├── power_monitor.py               # Event sparsity, compute saving, latency & CPU telemetry monitor
├── debug_snn.py                   # Spike activity diagnostic script
├── extract.py                     # Extracts DvsGesture.tar.gz & builds SpikingJelly T=8 frame cache
├── DVS128Gesture/                 # IBM DVS128Gesture dataset & cached T=8 frames
└── webcam_calibration/            # Recorded webcam calibration clips (.npz)
```

## Setup on a New Machine (When Sharing)

All paths in the codebase are resolved dynamically relative to `Path(__file__)`. Skip `.venv/` when zipping/sharing, then recreate it on the target machine:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Quick Start

0. **Run the Flask Web Dashboard (Recommended for Demo):**
   ```powershell
   .\.venv\Scripts\python.exe -u .\app.py
   ```
   Open `http://127.0.0.1:5000` in your browser (supports Live Webcam & DVS128 Demo mode).

1. **Test immediately without a webcam (DVS128Gesture live demo + PowerMonitor):**
   ```powershell
   .\.venv\Scripts\python.exe -u .\realtime_snn_new2.py --demo-dvs
   ```

2. **Run real-time webcam gesture recognition:**
   ```powershell
   .\.venv\Scripts\python.exe -u .\realtime_snn_new2.py
   ```
   Live controls: **`M`** = toggle mirror, **`+`/`-`** = adjust threshold, **`R`** = reset buffer, **`Q`** = quit & save power report.

3. **Calibrate to your own webcam lighting & distance:**
   ```powershell
   .\.venv\Scripts\python.exe -u .\calibrate_webcam.py --classes 0 1 2 3 4 7 10 --clips-per-class 4
   ```

4. **Evaluate model on the full DVS128Gesture test set (288 clips):**
   ```powershell
   .\.venv\Scripts\python.exe -u .\evaluate_snn.py
   ```
