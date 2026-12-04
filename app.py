"""Project 47 - Simple Flask Web Dashboard for Real-Time SNN Gesture Recognition.

Run:
  .\\.venv\\Scripts\\python.exe -u .\\app.py
Then open http://127.0.0.1:5000 in your browser.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request
from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

from power_monitor import PowerMonitor
from realtime_snn_new2 import predict_gesture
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
)

CAMERA_WIDTH = 320
CAMERA_HEIGHT = 256
ACCUMULATION_FRAMES = 5
INFERENCE_INTERVAL = 3
MIN_WINDOW_EVENTS = 60
EMA_ALPHA = 0.55
MIN_CONFIDENCE = 0.40

app = Flask(__name__)


def _encode_jpeg(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


def _make_event_image(pos_mask: np.ndarray, neg_mask: np.ndarray) -> np.ndarray:
    img = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    pos = cv2.resize(pos_mask.astype(np.uint8), (CAMERA_WIDTH, CAMERA_HEIGHT), interpolation=cv2.INTER_NEAREST)
    neg = cv2.resize(neg_mask.astype(np.uint8), (CAMERA_WIDTH, CAMERA_HEIGHT), interpolation=cv2.INTER_NEAREST)
    img[:, :, 1] = pos * 255
    img[:, :, 2] = neg * 255
    return img


class SNNWebEngine:
    """Background capture/inference worker shared by Flask routes."""

    def __init__(self):
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_path = WEBCAM_MODEL_PATH if WEBCAM_MODEL_PATH.is_file() else DEFAULT_MODEL_PATH
        self.model_name = model_path.name
        self.model, checkpoint, config = load_snn_checkpoint(model_path, self.device)
        self.time_steps = int(config["time_steps"])
        self.preprocessing = config.get("preprocessing", "log1p_max")
        self.val_acc = float(checkpoint.get("best_test_acc", 0.0))

        self.monitor = PowerMonitor(report_dir=DEFAULT_OUTPUT_DIR, window_size=60)
        self.dvs_dataset = None

        self.lock = threading.Lock()
        self.mode = "webcam"
        self.threshold = 12
        self.status_note = "Starting..."
        self.reset_requested = False

        blank = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(blank, "Initializing...", (70, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 200, 220), 2)
        self.latest_video_jpg = _encode_jpeg(blank)
        self.latest_event_jpg = _encode_jpeg(np.zeros_like(blank))

        self.state = {
            "predicted_gesture": "Buffering...",
            "true_gesture": None,
            "confidence": 0.0,
            "probabilities": [0.0] * NUM_CLASSES,
            "on_count": 0,
            "off_count": 0,
            "window_fill": 0,
            "window_max": self.time_steps * ACCUMULATION_FRAMES,
            "fps": 0.0,
            "mode": self.mode,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "val_acc": round(self.val_acc * 100.0, 2),
            "status_note": self.status_note,
        }

        self._started = False
        self._start_lock = threading.Lock()

    def ensure_started(self):
        with self._start_lock:
            if not self._started:
                self._started = True
                threading.Thread(target=self._run_loop, daemon=True).start()

    def _get_dvs_dataset(self):
        if self.dvs_dataset is None:
            self.dvs_dataset = DVS128Gesture(
                root=str(DEFAULT_DATA_DIR),
                train=False,
                data_type="frame",
                frames_number=self.time_steps,
                split_by="number",
            )
        return self.dvs_dataset

    def _run_loop(self):
        window_frames = self.time_steps * ACCUMULATION_FRAMES
        raw_history: deque[np.ndarray] = deque(maxlen=window_frames)
        ema_probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        has_ema = False
        prev_gray = None
        cap = None

        frame_count = 0
        fps_start = time.perf_counter()
        fps_frames = 0
        fps = 0.0
        dvs_idx = 0

        predicted_gesture = "Buffering..."
        true_gesture = None
        confidence = 0.0
        last_probs = np.zeros(NUM_CLASSES, dtype=np.float32)

        while True:
            with self.lock:
                mode = self.mode
                threshold = self.threshold
                if self.reset_requested:
                    raw_history.clear()
                    ema_probs.fill(0.0)
                    last_probs.fill(0.0)
                    has_ema = False
                    prev_gray = None
                    predicted_gesture = "Buffering..."
                    confidence = 0.0
                    functional.reset_net(self.model)
                    self.reset_requested = False

            # ------------------------------------------------
            # MODE A: LIVE WEBCAM
            # ------------------------------------------------
            if mode == "webcam":
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(0)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    if not cap.isOpened():
                        cap.release()
                        cap = None
                        with self.lock:
                            self.mode = "dvs"
                            self.status_note = "No webcam detected — switched to DVS128 Demo mode"
                        continue
                    with self.lock:
                        self.status_note = "Live webcam active"

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.03)
                    continue

                frame_count += 1
                fps_frames += 1
                true_gesture = None

                disp = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
                cv2.rectangle(disp, (24, 24), (CAMERA_WIDTH - 24, CAMERA_HEIGHT - 16), (70, 180, 90), 1)

                gray_128, ev_frame, pos, neg, on_cnt, off_cnt = extract_webcam_event_frame(
                    frame, prev_gray, threshold=threshold, mirror=False
                )
                prev_gray = gray_128.copy()
                if ev_frame is None or pos is None or neg is None:
                    continue

                self.monitor.record_frame(on_cnt + off_cnt)
                raw_history.append(ev_frame)

                if len(raw_history) == window_frames and frame_count % INFERENCE_INTERVAL == 0:
                    binned = bin_events_by_number(list(raw_history), self.time_steps, clamp_p99=True)
                    if float(binned.sum()) < MIN_WINDOW_EVENTS:
                        predicted_gesture = "Idle (move hand/arm)"
                        confidence = 0.0
                        has_ema = False
                        ema_probs.fill(0.0)
                        last_probs.fill(0.0)
                    else:
                        pred_cls, _, probs, inf_time, out_nz, valid = predict_gesture(
                            self.model, binned, self.device, self.preprocessing
                        )
                        if valid and pred_cls is not None:
                            self.monitor.record_inference(inf_time, out_nz, self.time_steps * NUM_CLASSES)
                            ema_probs = probs.copy() if not has_ema else (EMA_ALPHA * probs + (1.0 - EMA_ALPHA) * ema_probs)
                            has_ema = True
                            last_probs = ema_probs.copy()
                            top_idx = int(np.argmax(ema_probs))
                            top_conf = float(ema_probs[top_idx])
                            confidence = top_conf * 100.0
                            predicted_gesture = GESTURE_NAMES[top_idx] if top_conf >= MIN_CONFIDENCE else "Uncertain / Moving..."
                        else:
                            predicted_gesture = "No SNN spikes"
                            confidence = 0.0
                            has_ema = False
                            ema_probs.fill(0.0)
                            last_probs.fill(0.0)

                if frame_count % 4 == 0:
                    self.monitor.update()

                elapsed = time.perf_counter() - fps_start
                if elapsed >= 1.0:
                    fps = fps_frames / elapsed
                    fps_frames = 0
                    fps_start = time.perf_counter()

                ev_img = _make_event_image(pos, neg)
                self._publish(disp, ev_img, predicted_gesture, true_gesture, confidence, last_probs, on_cnt, off_cnt, len(raw_history), window_frames, fps)

            # ------------------------------------------------
            # MODE B: DVS128GESTURE DEMO PLAYBACK
            # ------------------------------------------------
            else:
                if cap is not None:
                    cap.release()
                    cap = None

                ds = self._get_dvs_dataset()
                frames, label = ds[dvs_idx % len(ds)]
                dvs_idx = (dvs_idx + 1) % len(ds)
                true_gesture = GESTURE_NAMES[int(label)]

                pred_cls, conf_val, probs, inf_time, out_nz, valid = predict_gesture(
                    self.model, frames.astype(np.float32), self.device, self.preprocessing
                )
                for t in range(self.time_steps):
                    self.monitor.record_frame(int(np.count_nonzero(frames[t])))
                if valid and pred_cls is not None:
                    self.monitor.record_inference(inf_time, out_nz, self.time_steps * NUM_CLASSES)
                    predicted_gesture = GESTURE_NAMES[pred_cls]
                    confidence = conf_val * 100.0
                    last_probs = probs
                else:
                    predicted_gesture = "No SNN spikes"
                    confidence = 0.0
                    last_probs = np.zeros(NUM_CLASSES, dtype=np.float32)

                self.monitor.update()
                with self.lock:
                    if not self.status_note.startswith("No webcam"):
                        self.status_note = f"DVS128Gesture Test Clip #{dvs_idx}/{len(ds)}"

                for t in range(self.time_steps):
                    with self.lock:
                        if self.mode != "dvs" or self.reset_requested:
                            break
                    pos = frames[t, 0] > 0
                    neg = frames[t, 1] > 0
                    on_cnt = int(np.count_nonzero(pos))
                    off_cnt = int(np.count_nonzero(neg))
                    ev_img = _make_event_image(pos, neg)
                    preview = ev_img.copy()
                    cv2.putText(preview, f"DVS Clip {dvs_idx} | Step {t + 1}/{self.time_steps}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(preview, f"True: {true_gesture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 230, 255), 1, cv2.LINE_AA)
                    self._publish(preview, ev_img, predicted_gesture, true_gesture, confidence, last_probs, on_cnt, off_cnt, t + 1, self.time_steps, 10.0)
                    time.sleep(0.10)

    def _publish(self, video_img, event_img, pred, true_lbl, conf, probs, on_cnt, off_cnt, w_fill, w_max, fps):
        v_jpg = _encode_jpeg(video_img)
        e_jpg = _encode_jpeg(event_img)
        with self.lock:
            self.latest_video_jpg = v_jpg
            self.latest_event_jpg = e_jpg
            self.state = {
                "predicted_gesture": pred,
                "true_gesture": true_lbl,
                "confidence": round(float(conf), 1),
                "probabilities": [round(float(p) * 100.0, 1) for p in probs],
                "on_count": int(on_cnt),
                "off_count": int(off_cnt),
                "window_fill": int(w_fill),
                "window_max": int(w_max),
                "fps": round(float(fps), 1),
                "mode": self.mode,
                "threshold": self.threshold,
                "model_name": self.model_name,
                "val_acc": round(self.val_acc * 100.0, 2),
                "status_note": self.status_note,
            }


engine = SNNWebEngine()


def _mjpeg_stream(kind: str):
    while True:
        with engine.lock:
            frame = engine.latest_video_jpg if kind == "video" else engine.latest_event_jpg
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.04)


@app.route("/")
def index():
    engine.ensure_started()
    return render_template("index.html", gesture_names=GESTURE_NAMES)


@app.route("/video_feed")
def video_feed():
    engine.ensure_started()
    return Response(_mjpeg_stream("video"), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/events_feed")
def events_feed():
    engine.ensure_started()
    return Response(_mjpeg_stream("events"), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    engine.ensure_started()
    stats = engine.monitor._compute_metrics()
    with engine.lock:
        payload = dict(engine.state)
    payload["power"] = {
        "saving_pct": round(stats["estimated_compute_saving_pct"], 1),
        "sparsity_pct": round(stats["event_sparsity_pct"], 1),
        "inf_reduction_pct": round(stats["inference_reduction"], 1),
        "last_latency_ms": round(stats["last_latency_ms"], 1),
        "avg_latency_ms": round(stats["avg_latency_ms"], 1),
        "cpu_pct": round(stats["cpu_percent"], 1),
        "total_frames": int(stats["total_frames"]),
        "active_frames": int(stats["active_frames"]),
        "skipped_frames": int(stats["skipped_frames"]),
        "inference_count": int(stats["inference_count"]),
        "saving_history": [round(float(v), 1) for v in engine.monitor.saving_history],
        "sparsity_history": [round(float(v), 1) for v in engine.monitor.sparsity_history],
        "latency_history": [round(float(v), 1) for v in engine.monitor.latency_history],
    }
    return jsonify(payload)


@app.route("/api/control", methods=["POST"])
def api_control():
    data = request.get_json(silent=True) or {}
    action = data.get("action")
    with engine.lock:
        if action == "set_mode" and data.get("mode") in ("webcam", "dvs"):
            engine.mode = data["mode"]
            engine.status_note = "Switching input source..."
            engine.reset_requested = True
        elif action == "set_threshold":
            val = int(data.get("threshold", engine.threshold))
            engine.threshold = max(2, min(60, val))
    return jsonify({"ok": True})


if __name__ == "__main__":
    engine.ensure_started()
    print("\nProject 47 Web Dashboard running at: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
