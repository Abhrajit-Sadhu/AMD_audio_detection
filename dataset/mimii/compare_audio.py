
from pathlib import Path
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

# Locate the normal and anomalous audio folders
base_folder = Path(__file__).resolve().parent

normal_folder = base_folder / "audio" / "fan" / "id_06" / "normal"
anomaly_folder = base_folder / "audio" / "fan" / "id_06" / "anomaly"

# Find WAV files
normal_files = sorted(normal_folder.rglob("*.wav"))
anomaly_files = sorted(anomaly_folder.rglob("*.wav"))

if not normal_files or not anomaly_files:
    raise FileNotFoundError("Could not find WAV files in both folders.")

# Select one recording from each category
normal_path = normal_files[0]
anomaly_path = anomaly_files[0]

# Function to load audio and calculate RMS
def analyse_audio(file_path):
    audio, sample_rate = sf.read(file_path)

    # Convert stereo to mono if needed
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    rms = np.sqrt(np.mean(audio ** 2))

    return audio, sample_rate, rms


# Analyse both recordings
normal_audio, normal_sr, normal_rms = analyse_audio(normal_path)
anomaly_audio, anomaly_sr, anomaly_rms = analyse_audio(anomaly_path)

# Display results
print("NORMAL RECORDING")
print("-------------------------")
print("File:", normal_path.name)
print("RMS:", normal_rms)

print("\nANOMALOUS RECORDING")
print("-------------------------")
print("File:", anomaly_path.name)
print("RMS:", anomaly_rms)

# Plot both waveforms
fig, axes = plt.subplots(2, 1, figsize=(12, 7))

normal_time = np.arange(len(normal_audio)) / normal_sr
anomaly_time = np.arange(len(anomaly_audio)) / anomaly_sr

axes[0].plot(normal_time, normal_audio)
axes[0].set_title("Normal Fan Audio")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

axes[1].plot(anomaly_time, anomaly_audio)
axes[1].set_title("Anomalous Fan Audio")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True)

plt.tight_layout()
plt.show()
