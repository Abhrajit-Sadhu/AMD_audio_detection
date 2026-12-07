# AMD Audio Detection

An audio anomaly detection module developed for the **Autonomous Monitoring Robot (AMD)** project.

## Overview
The system captures audio recordings from the robot's surroundings and uses a machine learning model (Isolation Forest) to identify unusual sound patterns that may indicate potential machine abnormalities.

## Key Features
- Audio recording and WAV file management.
- Audio feature extraction and preprocessing.
- Isolation Forest-based anomaly detection.
- Automatic processing of incoming recordings.
- Inspection logging and anomaly reporting.
- Mission planner for triggering audio recording at inspection checkpoints.

## Technology Stack
- Python
- NumPy
- SoundFile
- SoundDevice
- Scikit-learn
- Joblib

## Project Structure
- `audio/` – Audio recording and inspection logging.
- `dataset/mimii/` – Dataset processing, feature extraction, and trained anomaly detection model.
- `recordings/` – Incoming, archived and flagged recordings, along with inspection logs.
- `mission_planner.py` – Coordinates audio recording at inspection checkpoints.
- `process_incoming.py` – Automatically processes incoming WAV recordings.
- `requirements.txt` – Python dependencies.

## Current Status
The initial audio anomaly detection and file-processing pipeline has been developed and tested using the MIMII fan dataset.

Raspberry Pi 5 deployment, physical microphone testing and integration with the robot's navigation module are pending.

## Important Note
The current Isolation Forest model is experimental and trained on MIMII fan recordings. It detects unusual audio patterns and does not independently diagnose specific machine faults.
