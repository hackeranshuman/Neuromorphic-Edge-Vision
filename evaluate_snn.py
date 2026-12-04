"""Evaluate a trained SpikingJelly DVSGestureNet checkpoint on the test set."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    GESTURE_NAMES,
    NUM_CLASSES,
    load_snn_checkpoint,
    preprocess_event_clip,
    resolve_project_path,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained DVS128Gesture SNN")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    print("Device:", device, flush=True)
    model, checkpoint, config = load_snn_checkpoint(args.model, device)
    time_steps = int(config["time_steps"])
    preprocessing = config.get("preprocessing", "raw")
    print(f"Loaded checkpoint | config={config} | best_test_acc={checkpoint.get('best_test_acc', 0):.2%}")

    data_dir = resolve_project_path(args.data_dir)
    test_dataset = DVS128Gesture(
        root=str(data_dir),
        train=False,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    print("Test samples:", len(test_dataset), flush=True)

    all_predictions: list[int] = []
    all_labels: list[int] = []
    total_nonzero_spikes = 0

    with torch.inference_mode():
        for batch_idx, (events, labels) in enumerate(test_loader):
            events = preprocess_event_clip(events.to(device), mode=preprocessing)
            events = events.transpose(0, 1).contiguous()  # [T, B, 2, 128, 128]
            try:
                outputs = model(events)
                total_nonzero_spikes += torch.count_nonzero(outputs).item()
                rates = outputs.mean(dim=0)
                predictions = rates.argmax(dim=1)
            finally:
                functional.reset_net(model)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())
            print(
                f"Evaluated batch {batch_idx + 1}/{len(test_loader)}",
                flush=True,
            )

    accuracy = float(np.mean(np.array(all_predictions) == np.array(all_labels))) * 100.0
    print("\n========== EVALUATION RESULTS ==========")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Total non-zero output spikes: {total_nonzero_spikes}")
    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=GESTURE_NAMES,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(
        confusion_matrix(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
        )
    )


if __name__ == "__main__":
    main()
