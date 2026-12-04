"""Project 47 - Interactive Webcam Calibration & Few-Shot SNN Fine-Tuning.

Records short gesture clips from your own webcam using the exact same ON/OFF
event generator as realtime_snn_new2.py, mixes them with a DVS128Gesture
replay subset to prevent forgetting, and fine-tunes the trained SNN checkpoint.

Usage:
  Record & fine-tune selected gestures (recommended first run):
    .\\.venv\\Scripts\\python.exe -u .\\calibrate_webcam.py --classes 0 1 2 7 10 --clips-per-class 4

  Fine-tune again from already recorded clips:
    .\\.venv\\Scripts\\python.exe -u .\\calibrate_webcam.py --train-only
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    EVENT_HEIGHT,
    EVENT_WIDTH,
    GESTURE_NAMES,
    NUM_CLASSES,
    PREPROCESSING_MODE,
    PROJECT_ROOT,
    augment_event_batch,
    bin_events_by_number,
    extract_webcam_event_frame,
    load_snn_checkpoint,
    preprocess_event_clip,
    resolve_project_path,
)

DEFAULT_CALIB_DIR = PROJECT_ROOT / "webcam_calibration"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record webcam gesture clips and fine-tune the trained SNN"
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--calib-dir", default=str(DEFAULT_CALIB_DIR))
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_DIR / "checkpoint_webcam.pth"),
    )
    parser.add_argument(
        "--replace-best",
        action="store_true",
        help="Also overwrite runs/dvsgesture/checkpoint_best.pth after fine-tuning",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=int, default=12)
    parser.add_argument("--accumulation", type=int, default=5)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4, 7, 10],
        help="Class IDs to record (default: key hand/arm gestures)",
    )
    parser.add_argument("--clips-per-class", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--replay-per-class", type=int, default=5)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick 5-gesture preset (clapping, R/L wave, arm roll, other; 3 clips each)",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Skip recording and fine-tune on existing clips in --calib-dir",
    )
    args = parser.parse_args()
    if args.quick:
        args.classes = [0, 1, 2, 7, 10]
        args.clips_per_class = 3
    return args


def record_webcam_clips(args, time_steps: int, calib_dir: Path):
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 256)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(
            f"Webcam {args.camera} could not be opened. "
            "Connect a webcam or pass --train-only with existing calibration clips."
        )

    frames_per_clip = time_steps * args.accumulation
    print("\n=== WEBCAM CALIBRATION RECORDING ===")
    print("Press SPACE to start recording each clip, Q to abort.")

    try:
        for class_id in args.classes:
            if not (0 <= class_id < NUM_CLASSES):
                raise ValueError(f"Invalid class id: {class_id}")
            class_dir = calib_dir / str(class_id)
            class_dir.mkdir(parents=True, exist_ok=True)
            gesture_name = GESTURE_NAMES[class_id]

            for clip_idx in range(args.clips_per_class):
                # Wait for user trigger
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        raise RuntimeError("Failed to read webcam frame.")
                    preview = cv2.flip(frame, 1) if args.mirror else frame
                    preview = cv2.resize(preview, (384, 307))
                    cv2.putText(
                        preview,
                        f"Class {class_id}: {gesture_name}",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        preview,
                        f"Clip {clip_idx + 1}/{args.clips_per_class} - Press SPACE",
                        (10, 56),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("Project 47 - Calibration", preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(" "):
                        break
                    if key == ord("q"):
                        return

                # Capture frames_per_clip event frames
                prev_gray = None
                captured: list[np.ndarray] = []
                while len(captured) < frames_per_clip:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    gray_128, ev_frame, _, _, _, _ = extract_webcam_event_frame(
                        frame,
                        prev_gray,
                        threshold=args.threshold,
                        mirror=args.mirror,
                    )
                    prev_gray = gray_128.copy()
                    if ev_frame is not None:
                        captured.append(ev_frame)

                    preview = cv2.flip(frame, 1) if args.mirror else frame
                    preview = cv2.resize(preview, (384, 307))
                    cv2.putText(
                        preview,
                        f"RECORDING {gesture_name} ({len(captured)}/{frames_per_clip})",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow("Project 47 - Calibration", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                if len(captured) == frames_per_clip:
                    binned = bin_events_by_number(
                        captured,
                        time_steps=time_steps,
                        clamp_p99=True,
                    )
                    stamp = int(time.time() * 1000)
                    out_path = class_dir / f"clip_{stamp}_{clip_idx}.npz"
                    np.savez_compressed(out_path, frames=binned.astype(np.float32))
                    print(f"Saved {out_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def load_calibration_clips(calib_dir: Path, time_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    clips: list[torch.Tensor] = []
    labels: list[int] = []
    if not calib_dir.is_dir():
        return torch.empty(0), torch.empty(0, dtype=torch.long)

    for class_dir in sorted(calib_dir.iterdir()):
        if not class_dir.is_dir() or not class_dir.name.isdigit():
            continue
        label = int(class_dir.name)
        for npz_path in sorted(class_dir.glob("*.npz")):
            with np.load(npz_path, allow_pickle=False) as data:
                arr = data["frames"].astype(np.float32, copy=False)
            if arr.shape == (time_steps, 2, EVENT_HEIGHT, EVENT_WIDTH):
                clips.append(torch.from_numpy(np.ascontiguousarray(arr)))
                labels.append(label)

    if not clips:
        return torch.empty(0), torch.empty(0, dtype=torch.long)
    return torch.stack(clips), torch.tensor(labels, dtype=torch.long)


def build_replay_subset(
    data_dir: Path,
    time_steps: int,
    per_class: int,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    ds = DVS128Gesture(
        root=str(data_dir),
        train=True,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )
    by_class: dict[int, list[int]] = {c: [] for c in range(NUM_CLASSES)}
    for idx in range(len(ds)):
        _, label = ds.samples[idx] if hasattr(ds, "samples") else ds[idx]
        by_class[int(label)].append(idx)

    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for c, indices in by_class.items():
        chosen = rng.sample(indices, min(per_class, len(indices)))
        for idx in chosen:
            frames, label = ds[idx]
            xs.append(torch.from_numpy(frames.astype(np.float32, copy=False)))
            ys.append(int(label))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def main():
    args = parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cpu")

    model, checkpoint, config = load_snn_checkpoint(args.model, device)
    time_steps = int(config["time_steps"])
    preprocessing = config.get("preprocessing", PREPROCESSING_MODE)

    calib_dir = Path(args.calib_dir)
    if not calib_dir.is_absolute():
        calib_dir = resolve_project_path(calib_dir)

    if not args.train_only:
        record_webcam_clips(args, time_steps, calib_dir)

    web_x, web_y = load_calibration_clips(calib_dir, time_steps)
    if web_x.numel() == 0:
        raise RuntimeError(
            f"No calibration clips found in {calib_dir}. "
            "Run without --train-only to record webcam clips first."
        )

    print(f"\nLoaded {len(web_x)} webcam calibration clips across classes {sorted(set(web_y.tolist()))}.")
    data_dir = resolve_project_path(args.data_dir)
    rep_x, rep_y = build_replay_subset(data_dir, time_steps, args.replay_per_class)

    # Balance webcam calibration clips with the DVS replay subset (10x repeat + augmentation).
    repeat_factor = max(4, min(10, max(1, len(rep_x) // max(1, len(web_x)))))
    all_x = torch.cat([web_x.repeat(repeat_factor, 1, 1, 1, 1), rep_x], dim=0)
    all_y = torch.cat([web_y.repeat(repeat_factor), rep_y], dim=0)
    loader = DataLoader(
        TensorDataset(all_x, all_y),
        batch_size=min(args.batch_size, len(all_x)),
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"Fine-tuning for {args.epochs} epochs on {len(all_x)} mixed clips...")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            bx = augment_event_batch(bx)
            bx = preprocess_event_clip(bx, mode=preprocessing).transpose(0, 1).contiguous()
            targets = F.one_hot(by, num_classes=NUM_CLASSES).to(dtype=bx.dtype)
            optimizer.zero_grad(set_to_none=True)
            try:
                outputs = model(bx)
                rates = outputs.mean(dim=0)
                loss = F.mse_loss(rates, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * by.size(0)
                correct += (rates.detach().argmax(dim=1) == by).sum().item()
                total += by.size(0)
            finally:
                functional.reset_net(model)
        print(
            f"Calibration Epoch {epoch + 1}/{args.epochs} | "
            f"loss={total_loss / total:.4f} | acc={correct / total:.2%}"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_state = {
        "epoch": int(checkpoint.get("epoch", 0)) + args.epochs,
        "model": model.state_dict(),
        "best_test_acc": checkpoint.get("best_test_acc", 0.0),
        "config": {
            **config,
            "webcam_calibrated": True,
            "preprocessing": preprocessing,
        },
    }
    torch.save(new_state, out_path)
    print(f"Saved calibrated checkpoint: {out_path}")

    if args.replace_best:
        best_path = resolve_project_path(args.model)
        torch.save(new_state, best_path)
        print(f"Updated primary checkpoint: {best_path}")


if __name__ == "__main__":
    main()
