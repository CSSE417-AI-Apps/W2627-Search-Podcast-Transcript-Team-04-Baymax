"""Check that Whisper is installed and works on this laptop, by transcribing hello_world.wav."""

import os
import platform
import sys

import ctranslate2  # the engine faster-whisper runs on; installed with it
from faster_whisper import WhisperModel

MODEL = "large-v3-turbo"
AUDIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hello_world.wav")  # next to this file


def main():
    """Transcribe hello_world.wav on the best device that works on this laptop."""
    if not os.path.exists(AUDIO):
        sys.exit(f"Can't find {AUDIO}\nPut hello_world.wav in the same folder as this script.")

    for device, compute_type in whisper_devices():
        try:
            print("Whisper heard:", transcribe(device, compute_type))
            return
        except Exception as error:
            print(f"Whisper didn't work on {device} ({error}).")
    sys.exit("Whisper didn't work on any device.")


def whisper_devices():
    """Return the (device, compute_type) pairs to try, best first.

    An NVIDIA GPU (cuda) is fastest, but it also needs the CUDA 12 libraries installed. The count
    below only sees the GPU, so if those libraries are missing, cuda fails and main() moves on.
    Apple silicon Macs have a built-in GPU (mps). GPUs are fast with 16-bit floats.
    The CPU works everywhere and is fast with 8-bit integers, so it is always the last choice.
    """
    devices = []
    if ctranslate2.get_cuda_device_count() > 0:
        devices.append(("cuda", "float16"))
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # The Apple silicon GPU is experimentally supported, but device="auto" never picks it, so ask for mps by name
        devices.append(("mps", "float16"))
    devices.append(("cpu", "int8"))
    print("My devices:", devices)
    return devices


def transcribe(device, compute_type):
    """Load Whisper on device and return the text it hears in hello_world.wav."""
    print(f"Loading Whisper {MODEL} on {device} ({compute_type}) ...")
    model = WhisperModel(MODEL, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        AUDIO,
        language="en",                     # every show is English; skips language detection
        vad_filter=True,                   # skip silence and music: faster, fewer invented lines
        condition_on_previous_text=False,  # stops one mistake from repeating for minutes
    )
    return " ".join(s.text.strip() for s in segments)  # Whisper does its work here, inside main()'s try


if __name__ == "__main__":
    main()