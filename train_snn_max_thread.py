"""
DVS128Gesture - CPU-Optimized SNN Training

Features:
- Uses optimal CPU threads (configurable via --threads)
- Preloads cached dataset into RAM for fast epoch loops
- Shared log1p + energy normalization and webcam-domain augmentations
- SpikingJelly DVSGestureNet with AdamW + CosineAnnealingLR
- Best and latest checkpoints saved to runs/dvsgesture/
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    NUM_CLASSES,
    PREPROCESSING_MODE,
    augment_event_batch,
    build_dvsgesture_snn,
    load_torch_checkpoint,
    preprocess_event_clip,
    resolve_project_path,
)


def arguments():
    parser = argparse.ArgumentParser(
        description="CPU-Optimized DVS128Gesture SNN Training"
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--time-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU intra-op threads (8 is optimal on 16-thread CPUs)",
    )
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Stream samples from disk instead of preloading into RAM",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable spatial/webcam-domain data augmentation",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="Optional fresh learning rate + cosine schedule when resuming",
    )
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_device(device: torch.device, threads: int):
    if device.type == "cpu":
        available_threads = os.cpu_count() or 1
        active_threads = max(1, min(threads, available_threads))
        torch.set_num_threads(active_threads)
        torch.set_num_interop_threads(1)

        print("\n========== CPU CONFIGURATION ==========")
        print("Available logical CPU threads:", available_threads)
        print("Active PyTorch CPU threads:", torch.get_num_threads())
        print("Inter-op threads:", torch.get_num_interop_threads())
        print("=======================================\n")

    print("Training device:", device)


def load_datasets(args):
    print("\nLoading DVS128Gesture dataset...")
    data_dir = resolve_project_path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_set = DVS128Gesture(
        root=str(data_dir),
        train=True,
        data_type="frame",
        frames_number=args.time_steps,
        split_by="number",
    )
    test_set = DVS128Gesture(
        root=str(data_dir),
        train=False,
        data_type="frame",
        frames_number=args.time_steps,
        split_by="number",
    )

    if not args.no_preload:
        t0 = time.perf_counter()
        print("Preloading cached frames into RAM...")
        train_x = torch.stack(
            [torch.from_numpy(train_set[i][0]) for i in range(len(train_set))]
        )
        train_y = torch.tensor(
            [int(train_set[i][1]) for i in range(len(train_set))],
            dtype=torch.long,
        )
        test_x = torch.stack(
            [torch.from_numpy(test_set[i][0]) for i in range(len(test_set))]
        )
        test_y = torch.tensor(
            [int(test_set[i][1]) for i in range(len(test_set))],
            dtype=torch.long,
        )
        print(f"Preloaded into RAM in {time.perf_counter() - t0:.2f}s")
        train_set = TensorDataset(train_x, train_y)
        test_set = TensorDataset(test_x, test_y)

    print("Training samples:", len(train_set))
    print("Testing samples:", len(test_set))
    return train_set, test_set


def create_loaders(train_set, test_set, args, device):
    options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    if args.workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=True,
        **options,
    )
    test_loader = DataLoader(
        test_set,
        shuffle=False,
        drop_last=False,
        **options,
    )
    if len(train_loader) == 0:
        raise RuntimeError("Training DataLoader is empty. Reduce --batch-size.")
    return train_loader, test_loader


def epoch_pass(
    model,
    loader,
    device,
    optimizer=None,
    use_augment: bool = False,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_output_nonzero = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        progress = tqdm(
            loader,
            desc="Training" if training else "Validation",
            leave=False,
        )
        for frames, labels in progress:
            frames = frames.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)

            if training and use_augment:
                frames = augment_event_batch(frames)

            frames = preprocess_event_clip(frames, mode=PREPROCESSING_MODE)

            # [B, T, C, H, W] -> [T, B, C, H, W]
            frames = frames.transpose(0, 1).contiguous()
            targets = F.one_hot(labels, num_classes=NUM_CLASSES).to(dtype=frames.dtype)

            if training:
                optimizer.zero_grad(set_to_none=True)

            try:
                outputs = model(frames)
                rates = outputs.mean(dim=0)
                loss = F.mse_loss(rates, targets)

                if training:
                    loss.backward()
                    optimizer.step()

                predictions = rates.detach().argmax(dim=1)
                batch_size = labels.size(0)
                total_loss += loss.detach().item() * batch_size
                total_correct += (predictions == labels).sum().item()
                total_samples += batch_size
                total_output_nonzero += torch.count_nonzero(outputs.detach()).item()
            finally:
                functional.reset_net(model)

            progress.set_postfix(loss=f"{loss.item():.4f}")

    if total_samples == 0:
        raise RuntimeError("No samples processed.")

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        total_output_nonzero,
    )


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_accuracy,
    args,
    output_dir: Path,
):
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": None,
        "best_test_acc": best_accuracy,
        "config": {
            "time_steps": args.time_steps,
            "channels": args.channels,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "preprocessing": PREPROCESSING_MODE,
        },
    }
    torch.save(state, output_dir / "checkpoint_latest.pth")
    return state


def main():
    args = arguments()

    if args.time_steps < 1 or args.channels < 1:
        raise ValueError("Time steps and channels must be positive.")
    if args.batch_size < 2:
        raise ValueError("Batch size must be at least 2.")
    if args.validate_every < 1:
        raise ValueError("Validation interval must be positive.")
    if args.workers < 0:
        raise ValueError("Workers cannot be negative.")

    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but PyTorch cannot see a CUDA GPU.")

    configure_device(device, args.threads)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = resolve_project_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========================================")
    print("DVS128GESTURE SNN TRAINING")
    print("========================================")

    train_set, test_set = load_datasets(args)
    train_loader, test_loader = create_loaders(train_set, test_set, args, device)

    sample, label = train_set[0]
    expected_shape = (args.time_steps, 2, 128, 128)
    if tuple(sample.shape) != expected_shape:
        raise ValueError(f"Expected {expected_shape}, got {tuple(sample.shape)}")
    print("Sample shape:", tuple(sample.shape), "| Label:", int(label))

    model = build_dvsgesture_snn(channels=args.channels).to(device)
    print("Model channels:", args.channels)
    print("Time steps:", args.time_steps)
    print("Preprocessing:", PREPROCESSING_MODE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    start_epoch = 0
    best_test_acc = 0.0

    if args.resume:
        print("\nLoading checkpoint...")
        state = load_torch_checkpoint(args.resume, device)
        old_config = state.get("config", {})
        if (
            old_config.get("channels") != args.channels
            or old_config.get("time_steps") != args.time_steps
        ):
            raise ValueError("Checkpoint architecture does not match.")
        model.load_state_dict(state["model"])
        start_epoch = state["epoch"] + 1
        best_test_acc = state.get("best_test_acc", 0.0)
        if args.resume_lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = args.resume_lr
            remaining = max(1, args.epochs - start_epoch)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining,
            )
        else:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        print("Resuming at epoch:", start_epoch + 1)

    print("\nStarting training...\n")
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        print(f"Epoch {epoch + 1}/{args.epochs}", flush=True)

        train_loss, train_acc, train_nz = epoch_pass(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            use_augment=not args.no_augment,
        )

        should_validate = (
            (epoch + 1) % args.validate_every == 0
            or epoch == args.epochs - 1
        )
        improved = False
        if should_validate:
            test_loss, test_acc, test_nz = epoch_pass(
                model,
                test_loader,
                device,
                optimizer=None,
                use_augment=False,
            )
            improved = test_acc > best_test_acc
            best_test_acc = max(best_test_acc, test_acc)
        else:
            test_loss = float("nan")
            test_acc = float("nan")
            test_nz = 0

        scheduler.step()

        state = save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_test_acc,
            args,
            output_dir,
        )

        if should_validate and (
            improved or not (output_dir / "checkpoint_best.pth").exists()
        ):
            torch.save(state, output_dir / "checkpoint_best.pth")

        elapsed = time.time() - started
        print("----------------------------------------")
        print(f"Epoch: {epoch + 1}/{args.epochs}")
        print(f"Training loss: {train_loss:.4f} | acc: {train_acc:.2%} | out spikes: {train_nz}")
        if should_validate:
            print(f"Validation loss: {test_loss:.4f} | acc: {test_acc:.2%} | out spikes: {test_nz}")
        else:
            print("Validation: skipped")
        print(f"Best validation accuracy: {best_test_acc:.2%}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.7f}")
        print(f"Epoch time: {elapsed:.2f}s")
        print("----------------------------------------", flush=True)

    print("\n========================================")
    print("TRAINING COMPLETED")
    print("========================================")
    print("Best validation accuracy:", f"{best_test_acc:.2%}")
    print("Best checkpoint:", output_dir / "checkpoint_best.pth")
    print("Latest checkpoint:", output_dir / "checkpoint_latest.pth")


if __name__ == "__main__":
    main()
