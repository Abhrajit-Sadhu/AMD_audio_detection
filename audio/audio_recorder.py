
from pathlib import Path
from datetime import datetime
import re
import sounddevice as sd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INCOMING_FOLDER = PROJECT_ROOT / "recordings" / "incoming"

SAMPLE_RATE = 16000
CHANNELS = 1
DEFAULT_DURATION = 10


def record_audio(duration=DEFAULT_DURATION,
                 checkpoint="TEST",
                 component="unknown",
                 device=None):

    if duration <= 0:
        raise ValueError("Recording duration must be positive.")

    INCOMING_FOLDER.mkdir(parents=True, exist_ok=True)

    # Create a unique recording filename
    checkpoint_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_", str(checkpoint)
    ).strip("_") or "unknown"

    component_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_", str(component)
    ).strip("_") or "unknown"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = f"{checkpoint_name}_{component_name}_{timestamp}.wav"
    recording_path = INCOMING_FOLDER / filename

    print(f"Recording for {duration} seconds...")
    print("Please keep the microphone active.")

    try:
        sd.check_input_settings(
            device=device,
            channels=CHANNELS,
            samplerate=SAMPLE_RATE
        )

        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            device=device
        )

        sd.wait()

        if audio.size == 0:
            raise RuntimeError("No audio samples were captured.")

        sf.write(
            str(recording_path),
            audio,
            SAMPLE_RATE,
            subtype="PCM_16"
        )

    except Exception as error:
        raise RuntimeError(f"Audio recording failed: {error}") from error

    print("Recording completed!")
    print("Saved at:", recording_path)

    return recording_path


if __name__ == "__main__":

    try:
        saved_file = record_audio(
            duration=5,
            checkpoint="TEST",
            component="Microphone"
        )

        print("\nRecording successfully saved!")
        print(saved_file)

    except Exception as error:
        print("\nERROR:", error)
