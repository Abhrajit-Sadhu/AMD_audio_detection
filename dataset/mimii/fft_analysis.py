
from pathlib import Path
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

# Locate the normal and anomalous recordings
base_folder = Path(__file__).resolve().parent

normal_folder = base_folder / "audio" / "fan" / "id_06" / "normal"
anomaly_folder = base_folder / "audio" / "fan" / "id_06" / "anomaly"


def analyse_audio(folder):
    # Find the first WAV file
    files = sorted(folder.rglob("*.wav"))

    if not files:
        raise FileNotFoundError(f"No WAV files found in {folder}")

    file_path = files[0]

    # Load audio
    audio, sample_rate = sf.read(file_path)

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float64)

    # Remove any DC offset
    audio = audio - np.mean(audio)

    # Calculate RMS
    rms = np.sqrt(np.mean(audio ** 2))

    # Apply a Hann window
    window = np.hanning(len(audio))
    windowed_audio = audio * window

    # Perform FFT
    fft_values = np.fft.rfft(windowed_audio)

    # Calculate magnitude
    magnitude = np.abs(fft_values)

    # Calculate corresponding frequencies
    frequencies = np.fft.rfftfreq(
        len(audio), d=1 / sample_rate
    )

    # Ignore the zero-frequency component
    magnitude[0] = 0

    # Find dominant frequency
    dominant_index = np.argmax(magnitude)
    dominant_frequency = frequencies[dominant_index]

    # Calculate spectral centroid
    if np.sum(magnitude) > 0:
        spectral_centroid = (
            np.sum(frequencies * magnitude) / np.sum(magnitude)
        )
    else:
        spectral_centroid = 0

    # Normalize spectrum for comparing its shape
    normalized_magnitude = magnitude / (
        np.max(magnitude) + 1e-12
    )

    return {
        "file": file_path.name,
        "sample_rate": sample_rate,
        "rms": rms,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "frequencies": frequencies,
        "magnitude": normalized_magnitude
    }


# Analyse normal and anomalous recordings
normal = analyse_audio(normal_folder)
anomaly = analyse_audio(anomaly_folder)

# Display numerical results
print("\nNORMAL FAN")
print("-------------------------------")
print("File:", normal["file"])
print("RMS:", normal["rms"])
print("Dominant Frequency:", normal["dominant_frequency"], "Hz")
print("Spectral Centroid:", normal["spectral_centroid"], "Hz")

print("\nANOMALOUS FAN")
print("-------------------------------")
print("File:", anomaly["file"])
print("RMS:", anomaly["rms"])
print("Dominant Frequency:", anomaly["dominant_frequency"], "Hz")
print("Spectral Centroid:", anomaly["spectral_centroid"], "Hz")

# Plot frequency spectra
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].plot(
    normal["frequencies"],
    normal["magnitude"]
)
axes[0].set_title("Normal Fan - Frequency Spectrum")
axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Normalised Magnitude")
axes[0].grid(True)

axes[1].plot(
    anomaly["frequencies"],
    anomaly["magnitude"]
)
axes[1].set_title("Anomalous Fan - Frequency Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Normalised Magnitude")
axes[1].grid(True)

plt.tight_layout()
plt.show()
