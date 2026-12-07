
from pathlib import Path
import soundfile as sf
import numpy as np
import csv
import matplotlib.pyplot as plt

# Locate dataset folders
base_folder = Path(__file__).resolve().parent

normal_folder = base_folder / "audio" / "fan" / "id_06" / "normal"
anomaly_folder = base_folder / "audio" / "fan" / "id_06" / "anomaly"

# Extract features from one audio recording
def extract_features(file_path):

    audio, sample_rate = sf.read(file_path)

    # Convert stereo audio to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float64)

    # Remove DC offset
    audio = audio - np.mean(audio)

    duration = len(audio) / sample_rate

    # 1. RMS
    rms = np.sqrt(np.mean(audio ** 2))

    # 2. Peak amplitude
    peak_amplitude = np.max(np.abs(audio))

    # 3. Zero-crossing rate
    zero_crossings = np.count_nonzero(
        np.diff(np.signbit(audio))
    )

    zero_crossing_rate = zero_crossings / max(len(audio) - 1, 1)

    # Apply Hann window before FFT
    window = np.hanning(len(audio))
    windowed_audio = audio * window

    # FFT
    fft_values = np.fft.rfft(windowed_audio)

    magnitude = np.abs(fft_values)

    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

    # Ignore DC component
    magnitude[0] = 0

    total_magnitude = np.sum(magnitude)

    if total_magnitude > 0:

        # 4. Dominant frequency
        dominant_index = np.argmax(magnitude)
        dominant_frequency = frequencies[dominant_index]

        # 5. Spectral centroid
        spectral_centroid = (
            np.sum(frequencies * magnitude) / total_magnitude
        )

        # 6. Spectral bandwidth
        spectral_bandwidth = np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2) * magnitude
            ) / total_magnitude
        )

        # 7. Spectral rolloff (85%)
        cumulative_magnitude = np.cumsum(magnitude)

        rolloff_index = np.searchsorted(
            cumulative_magnitude,
            0.85 * total_magnitude
        )

        rolloff_index = min(rolloff_index, len(frequencies) - 1)

        spectral_rolloff = frequencies[rolloff_index]

    else:
        dominant_frequency = 0
        spectral_centroid = 0
        spectral_bandwidth = 0
        spectral_rolloff = 0

    return {
        "recording": file_path.name,
        "sample_rate": sample_rate,
        "duration": duration,
        "rms": rms,
        "peak_amplitude": peak_amplitude,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_bandwidth": spectral_bandwidth,
        "spectral_rolloff": spectral_rolloff,
        "zero_crossing_rate": zero_crossing_rate
    }


# Process every recording in a folder
def process_folder(folder, label):

    files = sorted(folder.rglob("*.wav"))

    results = []

    print(f"\nProcessing {label} recordings...")

    for i, file_path in enumerate(files, start=1):

        features = extract_features(file_path)

        features["label"] = label

        results.append(features)

        print(f"Processed {i}/{len(files)}: {file_path.name}")

    return results


# Process normal and anomalous recordings
normal_results = process_folder(normal_folder, "normal")

anomaly_results = process_folder(anomaly_folder, "anomaly")

all_results = normal_results + anomaly_results

if not all_results:
    raise FileNotFoundError("No WAV recordings were found.")

# Save extracted features to CSV
output_file = base_folder / "fan_features.csv"

fieldnames = list(all_results[0].keys())

with open(output_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(all_results)

print("\nFEATURE EXTRACTION COMPLETED")
print("-----------------------------")
print("Normal recordings:", len(normal_results))
print("Anomalous recordings:", len(anomaly_results))
print("Total recordings:", len(all_results))
print("CSV saved at:", output_file)


# Compare distributions of selected features
features_to_plot = [
    "rms",
    "spectral_centroid",
    "dominant_frequency",
    "zero_crossing_rate"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes = axes.flatten()

for i, feature in enumerate(features_to_plot):

    normal_values = [
        result[feature] for result in normal_results
    ]

    anomaly_values = [
        result[feature] for result in anomaly_results
    ]

    axes[i].boxplot(
        [normal_values, anomaly_values],
        tick_labels=["Normal", "Anomaly"]
    )

    axes[i].set_title(feature.replace("_", " ").title())
    axes[i].set_ylabel("Feature Value")
    axes[i].grid(True, axis="y")

plt.tight_layout()
plt.show()
