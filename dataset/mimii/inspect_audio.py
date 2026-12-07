
from pathlib import Path
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

# Locate the normal fan recordings
dataset_folder = Path(__file__).resolve().parent

normal_folder = (
    dataset_folder / "audio" / "fan" / "id_06" / "normal"
)

# Find all WAV files
wav_files = sorted(normal_folder.rglob("*.wav"))

if not wav_files:
    raise FileNotFoundError(
        "No WAV files found. Check the dataset folder."
    )

# Select the first recording
wav_path = wav_files[0]

# Load audio
audio, sample_rate = sf.read(wav_path)

# Convert stereo audio to mono, if necessary
if audio.ndim > 1:
    audio = audio.mean(axis=1)

# Calculate duration
duration = len(audio) / sample_rate

# Calculate audio features
rms = np.sqrt(np.mean(audio ** 2))
peak_amplitude = np.max(np.abs(audio))

# Display information
print("AUDIO INFORMATION")
print("-------------------------")
print("File:", wav_path.name)
print("Sample Rate:", sample_rate, "Hz")
print("Number of Samples:", len(audio))
print("Duration:", duration, "seconds")
print("Maximum Amplitude:", np.max(np.abs(audio)))
print("RMS Value:", rms)
print("Peak Amplitude:", peak_amplitude)

# Create time values
time = np.arange(len(audio)) / sample_rate

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, audio)
plt.title("Normal Fan Audio - Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
