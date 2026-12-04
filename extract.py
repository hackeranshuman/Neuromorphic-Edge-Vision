"""Fast dataset extraction & SpikingJelly frame cache builder for Project 47.

Usage:
  Extract DvsGesture.tar.gz (if needed) and build T=8 frame cache:
    .\\.venv\\Scripts\\python.exe -u .\\extract.py

  Only unpack the .tar.gz archive:
    .\\.venv\\Scripts\\python.exe -u .\\extract.py --archive-only

  Clean interrupted .building markers and retry:
    .\\.venv\\Scripts\\python.exe -u .\\extract.py --clean-partial
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

# Uncompressed .npz caching is ~3-5x faster to build and load on laptops.
os.environ.setdefault("SJ_SAVE_DATASETS_COMPRESSED", "0")

from tqdm import tqdm  # noqa: E402
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_utils import DEFAULT_DATA_DIR, resolve_project_path  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast extraction of DvsGesture.tar.gz and SpikingJelly frame caching"
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Root DVS128Gesture folder (contains download/DvsGesture.tar.gz)",
    )
    parser.add_argument(
        "--time-steps",
        type=int,
        default=8,
        help="Number of temporal frame bins to cache (default: 8)",
    )
    parser.add_argument(
        "--archive-only",
        action="store_true",
        help="Only extract DvsGesture.tar.gz without building SpikingJelly frame cache",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract DvsGesture.tar.gz even if extracted files already exist",
    )
    parser.add_argument(
        "--clean-partial",
        action="store_true",
        help="Remove unfinished .building markers/folders from interrupted runs before retrying",
    )
    return parser.parse_args()


def clean_unfinished_markers(data_dir: Path, clean_partial: bool):
    """Detect or clean interrupted SpikingJelly .building markers."""
    for marker in data_dir.glob("*.building"):
        target = marker.with_suffix("")
        if clean_partial:
            print(f"Removing unfinished marker {marker.name}...")
            marker.unlink(missing_ok=True)
            if target.is_dir():
                print(f"Removing incomplete directory {target}...")
                shutil.rmtree(target)
        else:
            raise RuntimeError(
                f"Found unfinished dataset marker from an interrupted run: {marker}\n"
                "Re-run with: .\\.venv\\Scripts\\python.exe -u .\\extract.py --clean-partial"
            )


def extract_archive(data_dir: Path, force: bool = False):
    archive = data_dir / "download" / "DvsGesture.tar.gz"
    extract_dir = data_dir / "extract"
    extracted_marker = extract_dir / "DvsGesture"
    legacy_extracted = data_dir / "DvsGesture"

    if extracted_marker.is_dir() and any(extracted_marker.glob("*.aedat")) and not force:
        aedat_count = len(list(extracted_marker.glob("*.aedat")))
        print(f"[1/3] Archive already extracted ({aedat_count} .aedat files in {extracted_marker}).")
        print("      (Pass --force to re-extract.)")
        return

    # If the user previously unpacked DvsGesture.tar.gz directly into DVS128Gesture/DvsGesture,
    # move it into DVS128Gesture/extract/DvsGesture instantly instead of re-extracting 2.94 GB.
    if legacy_extracted.is_dir() and any(legacy_extracted.glob("*.aedat")) and not force:
        extract_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_extracted), str(extracted_marker))
        aedat_count = len(list(extracted_marker.glob("*.aedat")))
        print(
            f"[1/3] Reused existing extracted folder ({aedat_count} .aedat files) -> {extracted_marker}."
        )
        return

    if not archive.is_file():
        raise FileNotFoundError(
            f"Dataset archive not found: {archive}\n"
            "Place DvsGesture.tar.gz inside DVS128Gesture/download/ and try again."
        )

    extract_dir.mkdir(parents=True, exist_ok=True)
    size_gb = archive.stat().st_size / (1024 ** 3)
    print(f"[1/3] Extracting {archive.name} ({size_gb:.2f} GB) -> {extract_dir}")

    tar_bin = shutil.which("tar")
    if tar_bin is not None:
        # Native C tar is several times faster than pure-Python tarfile on Windows.
        proc = subprocess.Popen(
            [tar_bin, "-xzvf", str(archive), "-C", str(extract_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        with tqdm(desc="Extracting files", unit=" file") as pbar:
            for line in proc.stdout:
                if line.strip():
                    pbar.update(1)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"tar extraction failed with exit code {rc}")
    else:
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(extract_dir, filter="data")
            except TypeError:
                tar.extractall(extract_dir)

    print("Archive extraction completed successfully!")


def prepare_spikingjelly_frames(data_dir: Path, time_steps: int):
    events_np_dir = data_dir / "events_np"
    frames_dir = data_dir / f"frames_number_{time_steps}_split_by_number"

    if not events_np_dir.is_dir():
        print(
            "\n[2/3] Converting 122 .aedat recordings into events_np/ (.npz)..."
            "\n      First-time conversion takes ~1-2 minutes."
        )
    else:
        print(f"\n[2/3] Found existing raw event cache: {events_np_dir}")

    if not frames_dir.is_dir():
        print(
            f"[3/3] Integrating events into {frames_dir.name}/ (T={time_steps})..."
            "\n      First-time frame caching takes ~30-90 seconds."
        )
    else:
        print(f"[3/3] Found existing frame cache: {frames_dir}")

    train_set = DVS128Gesture(
        root=str(data_dir),
        train=True,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )
    test_set = DVS128Gesture(
        root=str(data_dir),
        train=False,
        data_type="frame",
        frames_number=time_steps,
        split_by="number",
    )
    print(f"\nDataset ready! Train samples: {len(train_set)} | Test samples: {len(test_set)}")


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = resolve_project_path(data_dir)

    clean_unfinished_markers(data_dir, clean_partial=args.clean_partial)

    events_np_dir = data_dir / "events_np"
    if events_np_dir.is_dir() and not args.archive_only and not args.force:
        print(f"[1/3] Skipping archive extraction because {events_np_dir} already exists.")
    else:
        extract_archive(data_dir, force=args.force)

    if not args.archive_only:
        prepare_spikingjelly_frames(data_dir, time_steps=args.time_steps)


if __name__ == "__main__":
    main()
