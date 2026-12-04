"""Shared SNN model, preprocessing, and checkpoint utilities for Project 47."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from spikingjelly.activation_based import functional, neuron, surrogate
from spikingjelly.activation_based.model import parametric_lif_net

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "DVS128Gesture"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "dvsgesture"
DEFAULT_MODEL_PATH = DEFAULT_OUTPUT_DIR / "checkpoint_best.pth"
WEBCAM_MODEL_PATH = DEFAULT_OUTPUT_DIR / "checkpoint_webcam.pth"

NUM_CLASSES = 11
EVENT_WIDTH = 128
EVENT_HEIGHT = 128
PREPROCESSING_MODE = "log1p_max"

GESTURE_NAMES = [
    "Hand clapping",
    "Right hand wave",
    "Left hand wave",
    "Right arm clockwise",
    "Right arm counterclockwise",
    "Left arm clockwise",
    "Left arm counterclockwise",
    "Arm roll",
    "Air drums",
    "Air guitar",
    "Other",
]


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve an existing path from CWD or project root."""
    candidate = Path(path_like).expanduser()
    if candidate.exists():
        return candidate
    alt = PROJECT_ROOT / candidate
    if alt.exists():
        return alt
    return candidate


def preprocess_event_clip(
    frames: torch.Tensor,
    mode: str = PREPROCESSING_MODE,
) -> torch.Tensor:
    """Normalize [T, C, H, W] or [B, T, C, H, W] event frames to [0, 1].

    Compresses raw DVS event counts with log1p and scales each clip by its peak
    value so DVS128Gesture clips and webcam frame differences share the same
    [0, 1] dynamic range.
    """
    x = frames.to(dtype=torch.float32).clamp(min=0.0)
    if mode == "raw":
        return x

    z = torch.log1p(x)
    if mode == "log1p_mean0.5_clip5.0":
        clip_mean = z.mean(dim=(-4, -3, -2, -1), keepdim=True)
        has_signal = clip_mean > 1e-6
        scaled = torch.where(
            has_signal,
            z * (0.5 / clip_mean.clamp(min=1e-6)),
            torch.zeros_like(z),
        )
        return scaled.clamp(max=5.0)

    clip_max = z.amax(dim=(-4, -3, -2, -1), keepdim=True)
    return torch.where(
        clip_max > 1e-6,
        z / clip_max.clamp(min=1e-6),
        torch.zeros_like(z),
    )


def augment_event_batch(frames: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving spatial translation and mild binarization.

    Expects frames of shape [B, T, 2, H, W] before preprocessing.
    """
    batch_size, _, _, height, width = frames.shape
    augmented = frames.clone()

    for idx in range(batch_size):
        clip = augmented[idx]  # [T, 2, H, W]

        # Crisp integer pixel shift (no bilinear blur) on 40% of samples.
        if torch.rand(1).item() < 0.40:
            dx = int(torch.randint(-8, 9, (1,)).item())
            dy = int(torch.randint(-8, 9, (1,)).item())
            shifted = torch.zeros_like(clip)
            src_y0 = max(0, -dy)
            src_y1 = min(height, height - dy)
            dst_y0 = max(0, dy)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            src_x0 = max(0, -dx)
            src_x1 = min(width, width - dx)
            dst_x0 = max(0, dx)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            shifted[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = clip[
                :, :, src_y0:src_y1, src_x0:src_x1
            ]
            clip = shifted

        # Simulate webcam-like binary edge events on 20% of samples.
        if torch.rand(1).item() < 0.20:
            thr = 0.5 + torch.rand(1).item() * 1.5
            clip = (clip > thr).to(dtype=clip.dtype)

        augmented[idx] = clip

    return augmented


def build_dvsgesture_snn(channels: int = 16) -> torch.nn.Module:
    """Create SpikingJelly's DVSGestureNet configured for multi-step mode."""
    model = parametric_lif_net.DVSGestureNet(
        channels=channels,
        spiking_neuron=neuron.LIFNode,
        surrogate_function=surrogate.ATan(),
        detach_reset=True,
    )
    functional.set_step_mode(model, "m")
    return model


def load_torch_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely across PyTorch versions."""
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {resolved}\n"
            "Train the model first with: python .\\train_snn_max_thread.py"
        )
    try:
        return torch.load(resolved, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(resolved, map_location=device)


def load_snn_checkpoint(
    model_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    """Load trained DVSGestureNet and its config from a checkpoint."""
    checkpoint = load_torch_checkpoint(model_path, device)
    config = dict(checkpoint.get("config", {}))
    channels = int(config.get("channels", 16))
    config.setdefault("time_steps", 8)
    config.setdefault("preprocessing", "raw")

    model = build_dvsgesture_snn(channels=channels)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    functional.reset_net(model)
    return model, checkpoint, config


def rates_to_probabilities(
    rates: torch.Tensor,
    temperature: float = 10.0,
) -> torch.Tensor:
    """Convert [B, C] firing rates in [0, 1] to calibrated class probabilities."""
    return torch.softmax(rates * temperature, dim=1)


def extract_webcam_event_frame(
    frame_bgr: np.ndarray,
    previous_gray_128: np.ndarray | None,
    threshold: int = 12,
    mirror: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    int,
    int,
]:
    """Convert an RGB/BGR camera frame into a denoised 128x128 ON/OFF event frame.

    Applies area downscaling, mild Gaussian smoothing, global median flicker
    compensation (against auto-exposure jumps), and 3x3 neighbor despeckling.
    """
    if mirror:
        frame_bgr = cv2.flip(frame_bgr, 1)

    gray_128 = cv2.resize(
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
        (EVENT_WIDTH, EVENT_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    gray_128 = cv2.GaussianBlur(gray_128, (3, 3), 0)

    if previous_gray_128 is None:
        return gray_128, None, None, None, 0, 0

    diff = gray_128.astype(np.int16) - previous_gray_128.astype(np.int16)
    # Compensate global auto-exposure / brightness flicker.
    diff = diff - int(np.median(diff))
    mad = int(np.median(np.abs(diff)))
    eff_threshold = max(int(threshold), int(2.2 * mad) + 2)

    raw_pos = (diff > eff_threshold).astype(np.float32)
    raw_neg = (diff < -eff_threshold).astype(np.float32)

    # Suppress isolated single-pixel sensor noise while keeping moving edges.
    pos_neighbors = cv2.boxFilter(
        raw_pos, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    neg_neighbors = cv2.boxFilter(
        raw_neg, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    positive_events = (raw_pos > 0.5) & (pos_neighbors >= 2.0)
    negative_events = (raw_neg > 0.5) & (neg_neighbors >= 2.0)

    event_frame = np.zeros((2, EVENT_HEIGHT, EVENT_WIDTH), dtype=np.float32)
    event_frame[0] = positive_events.astype(np.float32)
    event_frame[1] = negative_events.astype(np.float32)

    on_count = int(np.count_nonzero(positive_events))
    off_count = int(np.count_nonzero(negative_events))
    return gray_128, event_frame, positive_events, negative_events, on_count, off_count


def bin_events_by_number(
    event_frames: list[np.ndarray],
    time_steps: int,
    clamp_p99: bool = True,
) -> np.ndarray:
    """Group a sequence of [2, H, W] frames into `time_steps` equal-event bins.

    Emulates SpikingJelly's `split_by='number'` temporal integration so slow and
    fast webcam gestures distribute events evenly across all `time_steps` bins.
    """
    stacked = np.stack(event_frames, axis=0)  # [N, 2, H, W]
    num_frames = stacked.shape[0]
    if num_frames <= time_steps:
        pad = np.zeros(
            (time_steps - num_frames, *stacked.shape[1:]),
            dtype=np.float32,
        )
        binned = np.concatenate([stacked, pad], axis=0)
    else:
        per_frame_counts = stacked.sum(axis=(1, 2, 3))
        total_events = float(per_frame_counts.sum())
        if total_events <= 0.0:
            splits = np.array_split(stacked, time_steps, axis=0)
            binned = np.stack([chunk.sum(axis=0) for chunk in splits], axis=0)
        else:
            cum = np.cumsum(per_frame_counts)
            targets = np.linspace(0.0, total_events, time_steps + 1)[1:-1]
            boundaries = np.searchsorted(cum, targets, side="right")
            # Ensure monotonic, non-empty slices where possible
            binned = np.zeros((time_steps, *stacked.shape[1:]), dtype=np.float32)
            prev = 0
            for t in range(time_steps):
                end = num_frames if t == time_steps - 1 else int(boundaries[t])
                end = max(prev + 1, min(end, num_frames - (time_steps - 1 - t)))
                binned[t] = stacked[prev:end].sum(axis=0)
                prev = end

    if clamp_p99:
        nz = binned[binned > 0]
        if nz.size > 20:
            cap = float(np.percentile(nz, 99))
            if cap > 0.0:
                binned = np.minimum(binned, cap)

    return binned.astype(np.float32, copy=False)
