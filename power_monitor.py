"""Project 47 - Event-Driven SNN Computational Efficiency & Power Monitor.

Tracks frame sparsity, event-gated inference skipping, reaction latency,
CPU utilization, and estimated synaptic compute savings compared against
a dense frame-by-frame CNN baseline.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


TOTAL_EVENT_SLOTS = 2 * 128 * 128  # 32,768 ON/OFF polarity slots at 128x128


class PowerMonitor:
    """Real-time efficiency, sparsity, and latency telemetry for Project 47."""

    def __init__(
        self,
        report_dir: str | Path | None = None,
        window_size: int = 120,
        dense_baseline_ms: float = 45.0,
    ):
        self.process = psutil.Process()
        self.process.cpu_percent(interval=None)

        self.report_dir = (
            Path(report_dir)
            if report_dir is not None
            else Path(__file__).resolve().parent / "runs" / "dvsgesture"
        )
        self.dense_baseline_ms = dense_baseline_ms

        self.start_time = time.perf_counter()
        self.previous_cpu_time = self.get_cpu_time()

        self.total_frames = 0
        self.active_frames = 0
        self.skipped_frames = 0
        self.inference_count = 0

        self.total_inference_time = 0.0
        self.total_cpu_time = 0.0
        self.last_latency_ms = 0.0
        self.min_latency_ms = float("inf")
        self.max_latency_ms = 0.0

        self.last_sparsity_pct = 100.0
        self.last_output_spike_sparsity_pct = 100.0
        self.last_cpu_percent = 0.0

        self.time_history: deque[float] = deque(maxlen=window_size)
        self.cpu_history: deque[float] = deque(maxlen=window_size)
        self.sparsity_history: deque[float] = deque(maxlen=window_size)
        self.saving_history: deque[float] = deque(maxlen=window_size)
        self.latency_history: deque[float] = deque(maxlen=window_size)
        self.inference_history: deque[int] = deque(maxlen=window_size)
        self.active_history: deque[int] = deque(maxlen=window_size)

        self.closed = False

    def get_cpu_time(self) -> float:
        times = self.process.cpu_times()
        return float(times.user + times.system)

    def record_frame(self, event_count: int, total_slots: int = TOTAL_EVENT_SLOTS):
        """Record an incoming sensor frame and its event sparsity."""
        self.total_frames += 1
        if event_count > 0:
            self.active_frames += 1
        else:
            self.skipped_frames += 1

        density = min(1.0, max(0.0, event_count / max(1, total_slots)))
        self.last_sparsity_pct = (1.0 - density) * 100.0

    def record_inference(
        self,
        elapsed_time: float,
        output_nonzero: int | None = None,
        output_elements: int = 8 * 11,
    ):
        """Record an executed SNN inference pass and its reaction latency."""
        self.inference_count += 1
        self.total_inference_time += elapsed_time
        latency_ms = elapsed_time * 1000.0
        self.last_latency_ms = latency_ms
        self.min_latency_ms = min(self.min_latency_ms, latency_ms)
        self.max_latency_ms = max(self.max_latency_ms, latency_ms)

        if output_nonzero is not None and output_elements > 0:
            spike_density = min(1.0, max(0.0, output_nonzero / output_elements))
            self.last_output_spike_sparsity_pct = (1.0 - spike_density) * 100.0

    def _compute_metrics(self) -> dict[str, float]:
        elapsed = max(1e-6, time.perf_counter() - self.start_time)
        cpu_usage = float(self.process.cpu_percent(interval=None))
        # Normalize multi-core cpu_percent if needed while keeping raw value visible
        self.last_cpu_percent = cpu_usage

        current_cpu_time = self.get_cpu_time()
        self.total_cpu_time += max(0.0, current_cpu_time - self.previous_cpu_time)
        self.previous_cpu_time = current_cpu_time

        if self.total_frames > 0:
            inference_reduction = (1.0 - self.inference_count / self.total_frames) * 100.0
            skip_rate = (self.skipped_frames / self.total_frames) * 100.0
        else:
            inference_reduction = 0.0
            skip_rate = 0.0

        inference_reduction = float(max(0.0, min(100.0, inference_reduction)))
        mean_sparsity = (
            float(np.mean(self.sparsity_history))
            if self.sparsity_history
            else self.last_sparsity_pct
        )

        # Estimated synaptic compute reduction vs a dense frame-by-frame CNN:
        # combines skipped-frame savings with active-pixel event sparsity.
        active_density = max(0.02, 1.0 - mean_sparsity / 100.0)
        if self.total_frames > 0:
            rel_snn_ops = (self.inference_count / self.total_frames) * active_density
            compute_saving = max(0.0, min(99.9, (1.0 - rel_snn_ops) * 100.0))
        else:
            compute_saving = 0.0

        avg_latency_ms = (
            (self.total_inference_time / self.inference_count) * 1000.0
            if self.inference_count > 0
            else 0.0
        )

        return {
            "elapsed_sec": elapsed,
            "cpu_percent": cpu_usage,
            "cpu_time": self.total_cpu_time,
            "total_frames": float(self.total_frames),
            "active_frames": float(self.active_frames),
            "skipped_frames": float(self.skipped_frames),
            "skip_rate_pct": skip_rate,
            "inference_count": float(self.inference_count),
            "inference_rate": self.inference_count / elapsed,
            "inference_reduction": inference_reduction,
            "event_sparsity_pct": self.last_sparsity_pct,
            "mean_event_sparsity_pct": mean_sparsity,
            "estimated_compute_saving_pct": compute_saving,
            "last_latency_ms": self.last_latency_ms,
            "avg_latency_ms": avg_latency_ms,
            "inference_time": self.total_inference_time,
        }

    def update(self) -> dict[str, float]:
        """Sample metrics and append to telemetry history."""
        if self.closed:
            return {}

        stats = self._compute_metrics()
        self.time_history.append(stats["elapsed_sec"])
        self.cpu_history.append(stats["cpu_percent"])
        self.sparsity_history.append(stats["event_sparsity_pct"])
        self.saving_history.append(stats["estimated_compute_saving_pct"])
        self.latency_history.append(stats["last_latency_ms"])
        self.inference_history.append(self.inference_count)
        self.active_history.append(self.active_frames)
        return stats

    def _draw_sparkline(
        self,
        canvas: np.ndarray,
        origin: tuple[int, int],
        size: tuple[int, int],
        values: deque[float] | list[float],
        title: str,
        value_label: str,
        color: tuple[int, int, int],
        y_min: float = 0.0,
        y_max: float | None = None,
    ):
        x0, y0 = origin
        w, h = size
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (35, 38, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (70, 76, 90), 1)

        cv2.putText(
            canvas,
            title,
            (x0 + 10, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 225, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            value_label,
            (x0 + 10, y0 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        pts_list = list(values)
        if len(pts_list) < 2:
            return

        vmax = y_max if y_max is not None else max(max(pts_list) * 1.15, y_min + 1.0)
        span = max(1e-6, vmax - y_min)
        gx0, gy0 = x0 + 10, y0 + 52
        gw, gh = w - 20, h - 62

        points = []
        for idx, val in enumerate(pts_list):
            px = int(gx0 + (idx / max(1, len(pts_list) - 1)) * gw)
            norm = min(1.0, max(0.0, (float(val) - y_min) / span))
            py = int(gy0 + gh - norm * gh)
            points.append((px, py))

        cv2.polylines(
            canvas,
            [np.array(points, dtype=np.int32)],
            False,
            color,
            2,
            cv2.LINE_AA,
        )

    def render_dashboard(self) -> np.ndarray:
        """Render a real-time OpenCV telemetry panel without GUI blocking."""
        stats = self._compute_metrics()
        canvas = np.full((460, 720, 3), 20, dtype=np.uint8)

        cv2.putText(
            canvas,
            "PROJECT 47 - NEUROMORPHIC SNN EFFICIENCY MONITOR",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        summary = (
            f"Frames: {self.total_frames} | Active: {self.active_frames} | "
            f"Skipped: {self.skipped_frames} | Inferences: {self.inference_count}"
        )
        cv2.putText(
            canvas,
            summary,
            (16, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 210, 255),
            1,
            cv2.LINE_AA,
        )

        self._draw_sparkline(
            canvas,
            (16, 68),
            (336, 165),
            self.saving_history,
            "Est. Synaptic Compute Saving vs CNN",
            f"{stats['estimated_compute_saving_pct']:.1f}%",
            (80, 230, 120),
            0.0,
            100.0,
        )
        self._draw_sparkline(
            canvas,
            (368, 68),
            (336, 165),
            self.sparsity_history,
            "Input Event Sparsity (Zero Pixels)",
            f"{stats['event_sparsity_pct']:.1f}%",
            (0, 220, 255),
            0.0,
            100.0,
        )
        self._draw_sparkline(
            canvas,
            (16, 248),
            (336, 165),
            self.latency_history,
            "SNN Reaction Latency (ms)",
            f"{stats['last_latency_ms']:.1f} ms (avg {stats['avg_latency_ms']:.1f})",
            (0, 180, 255),
            0.0,
            None,
        )
        self._draw_sparkline(
            canvas,
            (368, 248),
            (336, 165),
            self.cpu_history,
            "Process CPU Utilization (%)",
            f"{stats['cpu_percent']:.1f}% | Inf Red: {stats['inference_reduction']:.1f}%",
            (255, 160, 80),
            0.0,
            None,
        )

        cv2.putText(
            canvas,
            "Note: Compute saving estimates sparse SNN ops vs dense frame CNN (not watt meter).",
            (16, 442),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (150, 155, 170),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def save_report(self, output_dir: str | Path | None = None) -> tuple[Path | None, Path | None]:
        """Export summary metrics JSON and a matplotlib PNG chart."""
        target_dir = Path(output_dir) if output_dir is not None else self.report_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        stats = self._compute_metrics()
        stats["min_latency_ms"] = (
            0.0 if self.min_latency_ms == float("inf") else self.min_latency_ms
        )
        stats["max_latency_ms"] = self.max_latency_ms

        json_path = target_dir / "power_metrics.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)

        png_path = target_dir / "power_report.png"
        if len(self.time_history) >= 2:
            fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
            fig.suptitle(
                "Project 47 - Event-Driven SNN Efficiency Report",
                fontsize=13,
                fontweight="bold",
            )
            t = list(self.time_history)
            axes[0, 0].plot(t, list(self.saving_history), color="green")
            axes[0, 0].set_title("Est. Compute Saving vs Dense CNN (%)")
            axes[0, 0].set_ylim(0, 102)

            axes[0, 1].plot(t, list(self.sparsity_history), color="teal")
            axes[0, 1].set_title("Input Event Sparsity (%)")
            axes[0, 1].set_ylim(0, 102)

            axes[1, 0].plot(t, list(self.latency_history), color="darkorange")
            axes[1, 0].set_title("SNN Inference Latency (ms)")

            axes[1, 1].plot(t, list(self.cpu_history), color="royalblue")
            axes[1, 1].set_title("Process CPU Utilization (%)")

            for ax in axes.flat:
                ax.set_xlabel("Time (s)")
                ax.grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(png_path, dpi=140)
            plt.close(fig)
        else:
            png_path = None

        return json_path, png_path

    def close(self, save: bool = True) -> dict[str, float]:
        if self.closed:
            return {}
        self.closed = True
        stats = self._compute_metrics()

        json_path = png_path = None
        if save:
            json_path, png_path = self.save_report()

        print("\n========== PROJECT 47 MONITOR REPORT ==========")
        print(f"Runtime: {stats['elapsed_sec']:.2f} s")
        print(f"Total frames: {self.total_frames}")
        print(f"Active frames: {self.active_frames} | Skipped frames: {self.skipped_frames}")
        print(f"SNN inference executions: {self.inference_count}")
        print(f"Inference reduction vs every-frame baseline: {stats['inference_reduction']:.2f}%")
        print(f"Mean input event sparsity: {stats['mean_event_sparsity_pct']:.2f}%")
        print(f"Est. synaptic compute saving vs dense CNN: {stats['estimated_compute_saving_pct']:.2f}%")
        print(
            f"Reaction latency (avg/last): {stats['avg_latency_ms']:.2f} ms / "
            f"{stats['last_latency_ms']:.2f} ms"
        )
        print(f"Process CPU time: {stats['cpu_time']:.3f} s")
        if json_path is not None:
            print(f"Saved metrics JSON: {json_path}")
        if png_path is not None:
            print(f"Saved report chart: {png_path}")
        print("Note: Compute metrics estimate sparse SNN savings; they are not watt-meter readings.")
        return stats
