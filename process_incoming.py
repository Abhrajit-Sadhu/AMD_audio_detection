from pathlib import Path
import sys
import os
import time
import shutil

# Locate project folders
PROJECT_ROOT = Path(__file__).resolve().parent
MIMII_FOLDER = PROJECT_ROOT / "dataset" / "mimii"
AUDIO_FOLDER = PROJECT_ROOT / "audio"
INCOMING = PROJECT_ROOT / "recordings" / "incoming"
ARCHIVE = PROJECT_ROOT / "recordings" / "archive"
FLAGGED = PROJECT_ROOT / "recordings" / "flagged"

# Make the existing modules accessible
sys.path.insert(0, str(MIMII_FOLDER))
sys.path.insert(0, str(AUDIO_FOLDER))

# Load the trained detector
os.chdir(MIMII_FOLDER)
try:
    from audio_detector import analyse
finally:
    os.chdir(PROJECT_ROOT)

# Load the inspection logger
from inspection_logger import log_inspection

# Create necessary folders
for folder in [INCOMING, ARCHIVE, FLAGGED]:
    folder.mkdir(parents=True, exist_ok=True)


def get_unique_destination(dest_folder: Path, filename: str) -> Path:
    """Return a non-colliding destination path inside dest_folder."""
    candidate = dest_folder / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_folder / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def process_file(wav_path: Path) -> None:
    """Analyse one WAV recording, move it to archive/flagged, and log the result."""
    print(f"\nProcessing: {wav_path.name}")

    result = analyse(wav_path)
    status = result["status"]
    anomaly_score = result["anomaly_score"]

    print(f"Detected: {status}")
    print(f"Anomaly score: {anomaly_score}")

    dest_folder = ARCHIVE if status == "NORMAL" else FLAGGED
    dest_path = get_unique_destination(dest_folder, wav_path.name)
    shutil.move(str(wav_path), str(dest_path))

    print(f"Recording moved to: {dest_folder.name}")

    log_inspection(
        checkpoint="incoming_monitor",
        component="fan",
        status=status,
        anomaly_score=anomaly_score,
        recording_file=str(dest_path.relative_to(PROJECT_ROOT)),
    )
    print("Inspection result logged!")


def main() -> None:
    print("Audio monitoring system started.")
    print(f"Watching: {INCOMING}")

    failed_files: set[Path] = set()

    try:
        while True:
            wav_files = sorted(INCOMING.glob("*.wav"))
            for wav_path in wav_files:
                if wav_path in failed_files:
                    continue
                try:
                    process_file(wav_path)
                except Exception as exc:
                    print(f"Error processing {wav_path.name}: {exc}")
                    failed_files.add(wav_path)

            time.sleep(1)
    except KeyboardInterrupt:
        print("\nAudio monitoring system stopped.")


if __name__ == "__main__":
    main()
