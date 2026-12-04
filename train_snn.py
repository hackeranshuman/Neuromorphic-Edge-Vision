"""Simple, clean SNN training script for Project 47 (DVS128Gesture).

Run:
  .\\.venv\\Scripts\\python.exe -u .\\train_snn.py
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    NUM_CLASSES,
    PREPROCESSING_MODE,
    augment_event_batch,
    build_dvsgesture_snn,
    preprocess_event_clip,
)

# ============================================================
# 1. TRAINING SETTINGS
# ============================================================

TIME_STEPS = 8
BATCH_SIZE = 32
EPOCHS = 12
CHANNELS = 16
LEARNING_RATE = 3e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. ONE EPOCH (TRAIN OR VALIDATION)
# ============================================================

def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for frames, labels in tqdm(loader, desc="Train" if training else "Val", leave=False):
            frames = frames.to(device=DEVICE, dtype=torch.float32)
            labels = labels.to(device=DEVICE, dtype=torch.long)

            if training:
                frames = augment_event_batch(frames)

            # Match live webcam preprocessing and convert [B, T, C, H, W] -> [T, B, C, H, W]
            frames = preprocess_event_clip(frames, mode=PREPROCESSING_MODE)
            frames = frames.transpose(0, 1).contiguous()
            targets = F.one_hot(labels, num_classes=NUM_CLASSES).to(dtype=frames.dtype)

            if training:
                optimizer.zero_grad(set_to_none=True)

            try:
                outputs = model(frames)         # [T, B, 11]
                rates = outputs.mean(dim=0)     # [B, 11] firing rates
                loss = F.mse_loss(rates, targets)

                if training:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.detach().item() * labels.size(0)
                total_correct += (rates.detach().argmax(dim=1) == labels).sum().item()
                total_samples += labels.size(0)
            finally:
                functional.reset_net(model)

    return total_loss / total_samples, total_correct / total_samples


# ============================================================
# 3. MAIN TRAINING PIPELINE
# ============================================================

def main():
    torch.manual_seed(1)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE} | Channels: {CHANNELS} | Time steps: {TIME_STEPS}")

    train_set = DVS128Gesture(
        root=str(DEFAULT_DATA_DIR),
        train=True,
        data_type="frame",
        frames_number=TIME_STEPS,
        split_by="number",
    )
    test_set = DVS128Gesture(
        root=str(DEFAULT_DATA_DIR),
        train=False,
        data_type="frame",
        frames_number=TIME_STEPS,
        split_by="number",
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train samples: {len(train_set)} | Test samples: {len(test_set)}")

    model = build_dvsgesture_snn(channels=CHANNELS).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(EPOCHS):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, test_loader, optimizer=None)
        scheduler.step()

        improved = val_acc > best_acc
        best_acc = max(best_acc, val_acc)

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "best_test_acc": best_acc,
            "config": {
                "time_steps": TIME_STEPS,
                "channels": CHANNELS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "preprocessing": PREPROCESSING_MODE,
            },
        }
        torch.save(checkpoint, DEFAULT_OUTPUT_DIR / "checkpoint_latest.pth")
        if improved:
            torch.save(checkpoint, DEFAULT_OUTPUT_DIR / "checkpoint_best.pth")

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train loss {train_loss:.4f}, acc {train_acc:.2%} | "
            f"Val loss {val_loss:.4f}, acc {val_acc:.2%} | "
            f"Best {best_acc:.2%} ({time.time() - t0:.1f}s)"
        )

    print(f"\nTraining done! Best val accuracy: {best_acc:.2%}")
    print(f"Saved best checkpoint to: {DEFAULT_OUTPUT_DIR / 'checkpoint_best.pth'}")


if __name__ == "__main__":
    main()
