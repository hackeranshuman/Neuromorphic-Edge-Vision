"""Diagnostic test for trained SNN on DVS128Gesture and simulated webcam events."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    GESTURE_NAMES,
    load_snn_checkpoint,
    preprocess_event_clip,
    rates_to_probabilities,
    resolve_project_path,
)


def inspect_clip(model, clip_tchw: torch.Tensor, preprocessing: str, label_name: str, device: torch.device):
    processed = preprocess_event_clip(clip_tchw.to(device), mode=preprocessing)
    x = processed.unsqueeze(1)  # [T, 1, 2, 128, 128]
    with torch.inference_mode():
        try:
            outputs = model(x)
            rates = outputs.mean(dim=0)
            probabilities = rates_to_probabilities(rates)
        finally:
            functional.reset_net(model)

    nonzero = torch.count_nonzero(outputs).item()
    pred = int(rates.argmax(dim=1).item())
    conf = float(probabilities.max(dim=1).values.item())
    print(f"\n[{label_name}]")
    print(f"  Raw input nonzero: {torch.count_nonzero(clip_tchw).item()} | max: {clip_tchw.max().item():.2f}")
    print(f"  Preprocessed mean: {processed.mean().item():.4f} | max: {processed.max().item():.2f}")
    print(f"  Output nonzero spikes: {nonzero} | mean rate: {outputs.mean().item():.4f}")
    print(f"  Class firing rates: {[round(v, 3) for v in rates[0].tolist()]}")
    print(f"  Predicted: {pred} ({GESTURE_NAMES[pred]}) | Confidence: {conf * 100:.2f}%")
    return nonzero, pred


def main():
    parser = argparse.ArgumentParser(description="Debug trained SNN spikes and predictions")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args()

    device = torch.device("cpu")
    model, checkpoint, config = load_snn_checkpoint(args.model, device)
    preprocessing = config.get("preprocessing", "raw")
    time_steps = int(config["time_steps"])

    print("Checkpoint configuration:", config)
    print(f"Best validation accuracy: {checkpoint.get('best_test_acc', 0):.2%}")

    dataset = DVS128Gesture(
        root=str(resolve_project_path(args.data_dir)),
        train=False,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )

    print("\nTesting DVS128Gesture test samples...")
    for idx in [0, 30, 90]:
        frames, label = dataset[idx]
        clip = torch.as_tensor(frames, dtype=torch.float32)
        inspect_clip(
            model,
            clip,
            preprocessing,
            f"DVS sample {idx} | true={label} ({GESTURE_NAMES[label]})",
            device,
        )

    # Simulate sparse binary webcam-style moving hand wave (ON/OFF edges on left side)
    synthetic = torch.zeros((time_steps, 2, 128, 128), dtype=torch.float32)
    for t in range(time_steps):
        cx = 36 + int(12 * np.sin(t * 0.9))
        cy = 58
        synthetic[t, 0, cy - 12 : cy + 12, cx - 2 : cx + 2] = 1.0
        synthetic[t, 1, cy - 12 : cy + 12, cx - 6 : cx - 2] = 1.0
    inspect_clip(
        model,
        synthetic,
        preprocessing,
        "Simulated sparse binary webcam wave",
        device,
    )
    print("\nDVS diagnostic completed.")


if __name__ == "__main__":
    main()
