
from pathlib import Path
import csv
from datetime import datetime

# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Location of the inspection log
LOG_FOLDER = PROJECT_ROOT / "recordings" / "logs"
LOG_FILE = LOG_FOLDER / "inspection_log.csv"

FIELDS = [
    "timestamp",
    "checkpoint",
    "component",
    "status",
    "anomaly_score",
    "recording_file"
]


def prepare_log_file():
    LOG_FOLDER.mkdir(parents=True, exist_ok=True)

    if not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0:
        with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()


def log_inspection(checkpoint, component, status,
                   anomaly_score, recording_file):

    prepare_log_file()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        writer.writerow({
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "checkpoint": checkpoint,
            "component": component,
            "status": status,
            "anomaly_score": anomaly_score,
            "recording_file": recording_file
        })


if __name__ == "__main__":
    prepare_log_file()
    print("Inspection logger is ready!")
    print("Log file:", LOG_FILE)
