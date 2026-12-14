import argparse
import importlib.util
import os
import time
from pathlib import Path

_torch = importlib.util.find_spec("torch")
if os.name == "nt" and _torch and _torch.origin:
    os.environ["PATH"] = str(Path(_torch.origin).parent / "lib") + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel 

from s1_discover import DATA_DIR


def vtt_time(seconds):
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def transcribe(model, audio_path, vtt_path):
    segments, info = model.transcribe(str(audio_path), language="en", vad_filter=True)

    part_path = vtt_path.with_suffix(".vtt.part")
    with open(part_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            f.write(f"{vtt_time(seg.start)} --> {vtt_time(seg.end)}\n{seg.text.strip()}\n\n")
    part_path.replace(vtt_path)
    return info.duration


def main():
    parser = argparse.ArgumentParser(description="Transcribe downloaded audio to VTT.")
    parser.add_argument("podcast", help="folder_name of a podcast in podcasts.json")
    parser.add_argument("--model", default="small", help="tiny, base, small, medium, ... (default small)")
    parser.add_argument("--limit", type=int, help="transcribe at most N episodes")
    parser.add_argument("--cpu", action="store_true", help="run on the CPU instead of the GPU")
    args = parser.parse_args()

    folder = DATA_DIR / args.podcast
    out_dir = folder / "raw_transcripts"
    out_dir.mkdir(exist_ok=True)

    audio_files = sorted(p for p in (folder / "audio").glob("*.*") if p.suffix != ".part")
    todo = [p for p in audio_files if not (out_dir / f"{p.stem}.vtt").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(audio_files)} audio files, {len(todo)} to transcribe.")

    if args.cpu:
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
    else:
        model = WhisperModel(args.model, device="cuda", compute_type="float16")

    run_start = time.time()
    for i, audio_path in enumerate(todo, start=1):
        start = time.time()
        try:
            duration = transcribe(model, audio_path, out_dir / f"{audio_path.stem}.vtt")
        except Exception as error: 
            print(f"[{i}/{len(todo)}] {audio_path.name} FAILED: {error}")
            continue
        took = time.time() - start
        print(f"[{i}/{len(todo)}] {audio_path.name}  {duration / 60:.0f} min audio in "
              f"{took / 60:.1f} min ({duration / took:.0f}x real time)", flush=True)

    print(f"Done in {(time.time() - run_start) / 3600:.1f} h.")


if __name__ == "__main__":
    main()
