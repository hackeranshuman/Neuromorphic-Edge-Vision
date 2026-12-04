"""
PROJECT 47 - REAL-TIME EVENT-DRIVEN SNN GESTURE RECOGNITION

Checkpoint:
runs/dvsgesture/checkpoint_best.pth

Run:
.\\.venv\\Scripts\\python.exe -u .\\realtime_snn_new2.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from spikingjelly.activation_based import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from power_monitor import PowerMonitor
from snn_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    EVENT_HEIGHT,
    EVENT_WIDTH,
    GESTURE_NAMES,
    NUM_CLASSES,
    WEBCAM_MODEL_PATH,
    bin_events_by_number,
    extract_webcam_event_frame,
    load_snn_checkpoint,
    preprocess_event_clip,
    rates_to_probabilities,
    resolve_project_path,
)

CAMERA_WIDTH = 320
CAMERA_HEIGHT = 256
DEFAULT_THRESHOLD = 12
MIN_WINDOW_EVENTS = 60
INFERENCE_INTERVAL = 3
BIN_FRAMES = 5
DEFAULT_MIN_CONFIDENCE = 0.40


def get_arguments():
    parser = argparse.ArgumentParser(
        description="Real-time SpikingJelly Gesture Recognition with Power Monitor"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to checkpoint (.pth); auto-prefers checkpoint_webcam.pth if present",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional path to a video file instead of live webcam",
    )
    parser.add_argument(
        "--demo-dvs",
        action="store_true",
        help="Stream DVS128Gesture test clips to test/preview without a webcam",
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--interval", type=int, default=INFERENCE_INTERVAL)
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.55,
        help="EMA weight for new probability predictions (0.1..1.0)",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help="Minimum smoothed confidence required to display a gesture label",
    )
    parser.add_argument(
        "--accumulation",
        type=int,
        default=BIN_FRAMES,
        help="Frames per temporal bin (sliding window of time_steps * accumulation)",
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=MIN_WINDOW_EVENTS,
        help="Minimum window event sum required to run SNN inference",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror webcam horizontally (can also toggle live with M key)",
    )
    parser.add_argument(
        "--no-monitor",
        action="store_true",
        help="Disable the PowerMonitor window and report export",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run without OpenCV GUI windows (headless verification)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop automatically after N frames (0 = run until Q is pressed)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print detailed input/output tensor statistics",
    )
    return parser.parse_args()


@torch.inference_mode()
def predict_gesture(
    model: torch.nn.Module,
    temporal_events: np.ndarray,
    device: torch.device,
    preprocessing: str,
    debug: bool = False,
):
    raw_tensor = torch.from_numpy(temporal_events).to(
        device=device,
        dtype=torch.float32,
    )
    processed_tensor = preprocess_event_clip(raw_tensor, mode=preprocessing)
    input_tensor = processed_tensor.unsqueeze(1)  # [T, 1, 2, 128, 128]

    if debug:
        print("\n========== INPUT DEBUG ==========")
        print("Input shape:", tuple(input_tensor.shape))
        print(
            f"Raw nonzero: {torch.count_nonzero(raw_tensor).item()} | "
            f"sum: {raw_tensor.sum().item():.1f}"
        )
        print(
            f"Normalized min/mean/max: {input_tensor.min().item():.3f} / "
            f"{input_tensor.mean().item():.3f} / {input_tensor.max().item():.3f}"
        )

    start = time.perf_counter()
    try:
        outputs = model(input_tensor)
        rates = outputs.mean(dim=0)
        output_nonzero = int(torch.count_nonzero(outputs).item())

        if debug:
            print("Output nonzero:", output_nonzero)
            print("Class firing rates:", [round(v, 3) for v in rates[0].tolist()])

        if output_nonzero == 0:
            return (
                None,
                0.0,
                np.zeros(NUM_CLASSES, dtype=np.float32),
                time.perf_counter() - start,
                0,
                False,
            )

        probabilities = rates_to_probabilities(rates)
        confidence, prediction = probabilities.max(dim=1)
        predicted_class = int(prediction.item())
        probability_values = probabilities[0].cpu().numpy()
        confidence_value = float(confidence.item())
    finally:
        functional.reset_net(model)

    inference_time = time.perf_counter() - start
    return (
        predicted_class,
        confidence_value,
        probability_values,
        inference_time,
        output_nonzero,
        True,
    )


def create_event_display(positive_events: np.ndarray, negative_events: np.ndarray) -> np.ndarray:
    display = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    positive_display = cv2.resize(
        positive_events.astype(np.uint8),
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )
    negative_display = cv2.resize(
        negative_events.astype(np.uint8),
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )
    display[:, :, 1] = positive_display * 255
    display[:, :, 2] = negative_display * 255
    return display


def draw_text(image, text: str, position: tuple[int, int], color=(0, 255, 0)):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        color,
        2,
        cv2.LINE_AA,
    )


def create_probability_display(probabilities: np.ndarray) -> np.ndarray:
    display = np.zeros((350, 520, 3), dtype=np.uint8)
    cv2.putText(
        display,
        "SNN GESTURE PROBABILITIES",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    for i, name in enumerate(GESTURE_NAMES):
        y = 55 + i * 26
        value = float(probabilities[i]) * 100.0
        cv2.putText(
            display,
            name,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
        )
        bar_width = min(200, max(0, int(value * 2)))
        cv2.rectangle(
            display,
            (250, y - 12),
            (250 + bar_width, y),
            (0, 200, 0),
            -1,
        )
        cv2.putText(
            display,
            f"{value:.1f}%",
            (460, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
        )
    return display


def run_dvs_demo(
    args,
    model,
    device: torch.device,
    time_steps: int,
    preprocessing: str,
    monitor: PowerMonitor | None,
):
    """Replay real DVS128Gesture test samples through the live inference pipeline."""
    from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

    data_dir = resolve_project_path(args.data_dir)
    dataset = DVS128Gesture(
        root=str(data_dir),
        train=False,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )
    print(f"\nRunning DVS128Gesture demo on {len(dataset)} test clips...")
    correct = 0
    total = 0
    limit = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)

    try:
        for idx in range(limit):
            frames, label = dataset[idx]
            predicted_class, conf_val, probabilities, inf_time, out_nz, valid = predict_gesture(
                model,
                frames.astype(np.float32),
                device,
                preprocessing,
                debug=args.debug,
            )
            if monitor is not None:
                for t in range(time_steps):
                    monitor.record_frame(int(np.count_nonzero(frames[t])))
                monitor.record_inference(
                    inf_time,
                    output_nonzero=out_nz,
                    output_elements=time_steps * NUM_CLASSES,
                )
                monitor.update()

            total += 1
            if valid and predicted_class == int(label):
                correct += 1
            pred_name = GESTURE_NAMES[predicted_class] if valid else "No SNN spikes"
            true_name = GESTURE_NAMES[int(label)]
            print(
                f"[{idx + 1}/{limit}] True: {true_name:<25} | "
                f"Pred: {pred_name:<25} ({conf_val * 100:5.1f}%) | "
                f"{inf_time * 1000:5.1f} ms"
            )

            if not args.no_gui:
                for t in range(time_steps):
                    pos = frames[t, 0] > 0
                    neg = frames[t, 1] > 0
                    ev_disp = create_event_display(pos, neg)
                    draw_text(ev_disp, f"True: {true_name}", (8, 24), (255, 255, 255))
                    draw_text(ev_disp, f"Pred: {pred_name}", (8, 50), (0, 255, 0))
                    draw_text(ev_disp, f"Conf: {conf_val * 100:.1f}%", (8, 76), (0, 255, 255))
                    cv2.imshow("Generated ON-OFF Events", ev_disp)
                    cv2.imshow(
                        "SNN Prediction Probabilities",
                        create_probability_display(probabilities),
                    )
                    if monitor is not None:
                        cv2.imshow("Project 47 - Power & Efficiency Monitor", monitor.render_dashboard())
                    if cv2.waitKey(80) & 0xFF == ord("q"):
                        return
    finally:
        if not args.no_gui:
            cv2.destroyAllWindows()
        functional.reset_net(model)
        if monitor is not None:
            monitor.close(save=True)
        if total > 0:
            print(f"\nDemo accuracy: {correct}/{total} ({100.0 * correct / total:.2f}%)")


def main():
    args = get_arguments()
    if args.interval < 1:
        raise ValueError("Inference interval must be at least 1.")
    if not (0.0 < args.smooth <= 1.0):
        raise ValueError("Smoothing EMA alpha must be in (0, 1].")
    if args.accumulation < 1:
        raise ValueError("Accumulation must be at least 1.")
    if args.threshold < 0:
        raise ValueError("Threshold cannot be negative.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    model_path = (
        args.model
        if args.model is not None
        else (
            str(WEBCAM_MODEL_PATH)
            if WEBCAM_MODEL_PATH.is_file()
            else str(DEFAULT_MODEL_PATH)
        )
    )
    model, checkpoint, config = load_snn_checkpoint(model_path, device)
    time_steps = int(config["time_steps"])
    preprocessing = config.get("preprocessing", "raw")

    monitor = None if args.no_monitor else PowerMonitor(report_dir=DEFAULT_OUTPUT_DIR)

    print("\n======================================")
    print(" PROJECT 47 - REAL-TIME SNN")
    print("======================================")
    print("Model:", model_path)
    print("Device:", device)
    print("Channels:", config.get("channels", 16))
    print("Time steps:", time_steps)
    print("Preprocessing:", preprocessing)
    print(f"Checkpoint val accuracy: {checkpoint.get('best_test_acc', 0):.2%}")

    if args.demo_dvs:
        run_dvs_demo(args, model, device, time_steps, preprocessing, monitor)
        return

    source = args.video if args.video is not None else args.camera
    if args.video is not None:
        source = str(resolve_project_path(args.video))
    cap = cv2.VideoCapture(source)
    if args.video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(
            f"Video source could not be opened ({source}).\n"
            "Connect a webcam, pass --video <file>, or test offline with --demo-dvs."
        )

    print("\nVideo capture started! Step back so torso & arms are visible.")
    print("Controls: Q=Quit | M=Mirror | R=Reset Buffer | +/-=Threshold")

    window_frames = time_steps * args.accumulation
    raw_event_history: deque[np.ndarray] = deque(maxlen=window_frames)
    ema_probs = np.zeros(NUM_CLASSES, dtype=np.float32)
    has_ema = False

    previous_gray_128 = None
    predicted_gesture = "Buffering..."
    confidence = 0.0
    inference_time = 0.0
    last_probabilities = np.zeros(NUM_CLASSES, dtype=np.float32)

    mirror = bool(args.mirror)
    threshold = int(args.threshold)
    frame_count = 0
    on_count = 0
    off_count = 0
    fps_start = time.perf_counter()
    fps_frames = 0
    fps = 0.0
    last_saving_pct = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            fps_frames += 1

            display_source = cv2.flip(frame, 1) if mirror else frame
            display_frame = cv2.resize(display_source, (CAMERA_WIDTH, CAMERA_HEIGHT))

            gray_128, event_frame, positive_events, negative_events, on_count, off_count = (
                extract_webcam_event_frame(
                    frame,
                    previous_gray_128,
                    threshold=threshold,
                    mirror=mirror,
                )
            )
            previous_gray_128 = gray_128.copy()

            if event_frame is None or positive_events is None or negative_events is None:
                continue

            if monitor is not None:
                monitor.record_frame(on_count + off_count)

            raw_event_history.append(event_frame)

            if (
                len(raw_event_history) == window_frames
                and frame_count % args.interval == 0
            ):
                binned = bin_events_by_number(
                    list(raw_event_history),
                    time_steps=time_steps,
                    clamp_p99=True,
                )
                total_events = float(binned.sum())

                if total_events < args.min_events:
                    predicted_gesture = "Idle (move hand/arm)"
                    confidence = 0.0
                    has_ema = False
                    ema_probs.fill(0.0)
                    last_probabilities.fill(0.0)
                else:
                    (
                        predicted_class,
                        _,
                        probabilities,
                        inference_time,
                        out_nz,
                        valid,
                    ) = predict_gesture(
                        model,
                        binned,
                        device,
                        preprocessing,
                        debug=args.debug,
                    )
                    if monitor is not None and valid:
                        monitor.record_inference(
                            inference_time,
                            output_nonzero=out_nz,
                            output_elements=time_steps * NUM_CLASSES,
                        )

                    if valid and predicted_class is not None:
                        if not has_ema:
                            ema_probs = probabilities.copy()
                            has_ema = True
                        else:
                            ema_probs = (
                                args.smooth * probabilities
                                + (1.0 - args.smooth) * ema_probs
                            )

                        last_probabilities = ema_probs.copy()
                        top_idx = int(np.argmax(ema_probs))
                        top_conf = float(ema_probs[top_idx])
                        confidence = top_conf * 100.0
                        if top_conf >= args.min_conf:
                            predicted_gesture = GESTURE_NAMES[top_idx]
                        else:
                            predicted_gesture = "Uncertain / Moving..."

                        print("\n========== REAL-TIME SNN ==========")
                        print("Prediction:", predicted_gesture)
                        print(f"Confidence: {confidence:.2f}%")
                        print(f"Inference time: {inference_time * 1000:.2f} ms")
                        top_indices = np.argsort(ema_probs)[-3:][::-1]
                        for index in top_indices:
                            print(
                                f"  {GESTURE_NAMES[index]}: "
                                f"{ema_probs[index] * 100:.2f}%"
                            )
                    else:
                        predicted_gesture = "No SNN spikes"
                        confidence = 0.0
                        has_ema = False
                        ema_probs.fill(0.0)
                        last_probabilities.fill(0.0)
                        print("\nWARNING: SNN produced zero spikes.")

            if monitor is not None and frame_count % 5 == 0:
                stats = monitor.update()
                last_saving_pct = stats.get("estimated_compute_saving_pct", last_saving_pct)

            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_frames = 0
                fps_start = time.perf_counter()

            if not args.no_gui:
                camera_display = display_frame.copy()
                # Framing guide box
                cv2.rectangle(
                    camera_display,
                    (24, 24),
                    (CAMERA_WIDTH - 24, CAMERA_HEIGHT - 16),
                    (70, 140, 70),
                    1,
                )
                draw_text(camera_display, f"Gesture: {predicted_gesture}", (10, 24), (0, 255, 0))
                draw_text(camera_display, f"Confidence: {confidence:.1f}%", (10, 48), (255, 255, 0))
                draw_text(camera_display, f"ON: {on_count} OFF: {off_count}", (10, 72), (255, 255, 255))
                draw_text(
                    camera_display,
                    f"Window: {len(raw_event_history)}/{window_frames} | Thr: {threshold}",
                    (10, 96),
                    (255, 255, 255),
                )
                draw_text(
                    camera_display,
                    f"Latency: {inference_time * 1000:.1f} ms | FPS: {fps:.1f}",
                    (10, 120),
                    (0, 255, 255),
                )
                draw_text(
                    camera_display,
                    f"Compute Saving: {last_saving_pct:.1f}% | Mirror: {'ON' if mirror else 'OFF'}",
                    (10, 144),
                    (120, 255, 160),
                )

                event_display = create_event_display(positive_events, negative_events)
                probability_display = create_probability_display(last_probabilities)

                cv2.imshow("Project 47 - Real-time SNN", camera_display)
                cv2.imshow("Generated ON-OFF Events", event_display)
                cv2.imshow("SNN Prediction Probabilities", probability_display)
                if monitor is not None:
                    cv2.imshow(
                        "Project 47 - Power & Efficiency Monitor",
                        monitor.render_dashboard(),
                    )

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    mirror = not mirror
                    raw_event_history.clear()
                    previous_gray_128 = None
                elif key == ord("r"):
                    raw_event_history.clear()
                    has_ema = False
                    ema_probs.fill(0.0)
                    last_probabilities.fill(0.0)
                    predicted_gesture = "Buffering..."
                    functional.reset_net(model)
                elif key in (ord("+"), ord("=")):
                    threshold = min(60, threshold + 2)
                elif key in (ord("-"), ord("_")):
                    threshold = max(2, threshold - 2)

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        functional.reset_net(model)
        if monitor is not None:
            monitor.close(save=True)
        print("\n======================================")
        print("Real-time SNN stopped.")
        print("======================================")


if __name__ == "__main__":
    main()
