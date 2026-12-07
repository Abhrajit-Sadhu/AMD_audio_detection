
from pathlib import Path
import soundfile as sf
import numpy as np
import joblib

# Load the trained model
BASE_FOLDER = Path(__file__).resolve().parent

saved_data = joblib.load(
    BASE_FOLDER / "audio_anomaly_model.joblib"
)

model = saved_data["model"]
scaler = saved_data["scaler"]
feature_columns = saved_data["features"]


def analyse(recording_path):

    # Load audio
    audio, sample_rate = sf.read(recording_path)

    if len(audio) == 0:
        raise ValueError("Audio recording is empty.")

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float64)
    audio = audio - np.mean(audio)

    # Calculate features
    rms = np.sqrt(np.mean(audio ** 2))
    peak_amplitude = np.max(np.abs(audio))

    zero_crossings = np.count_nonzero(
        np.diff(np.signbit(audio))
    )

    zero_crossing_rate = zero_crossings / max(len(audio) - 1, 1)

    # FFT
    window = np.hanning(len(audio))
    fft_values = np.fft.rfft(audio * window)

    magnitude = np.abs(fft_values)

    frequencies = np.fft.rfftfreq(
        len(audio), d=1 / sample_rate
    )

    magnitude[0] = 0

    total_magnitude = np.sum(magnitude)

    if total_magnitude > 0:

        dominant_frequency = frequencies[np.argmax(magnitude)]

        spectral_centroid = (
            np.sum(frequencies * magnitude) / total_magnitude
        )

        spectral_bandwidth = np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2) * magnitude
            ) / total_magnitude
        )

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

    # Arrange features in the exact training order
    feature_values = {
        "rms": rms,
        "peak_amplitude": peak_amplitude,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_bandwidth": spectral_bandwidth,
        "spectral_rolloff": spectral_rolloff,
        "zero_crossing_rate": zero_crossing_rate
    }

    data = np.array([
        [feature_values[name] for name in feature_columns]
    ])

    # Scale and predict
    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)[0]
    score = model.decision_function(scaled_data)[0]

    status = "ANOMALOUS" if prediction == -1 else "NORMAL"

    return {
        "status": status,
        "anomaly_score": float(score)
    }


# Test using one normal and one anomalous sample
if __name__ == "__main__":

    normal_folder = BASE_FOLDER / "audio" / "fan" / "id_06" / "normal"
    anomaly_folder = BASE_FOLDER / "audio" / "fan" / "id_06" / "anomaly"

    normal_file = sorted(normal_folder.rglob("*.wav"))[0]
    anomaly_file = sorted(anomaly_folder.rglob("*.wav"))[0]

    for file_path in [normal_file, anomaly_file]:

        result = analyse(file_path)

        print("\nFile:", file_path.name)
        print("Detection:", result["status"])
        print("Anomaly score:", result["anomaly_score"])
