"""Stage 3: Transcripts.

For each episode in data/{folder_name}/episodes.json, write transcripts/{filename}.json from
what stage 2 downloaded:
    raw_transcripts/{filename}.vtt   converted: about a second per episode
    audio/{filename}.*               transcribed with Whisper: minutes per episode

Run from the repo root:
    python phase_0_command_line_search/s3_transcribe.py                  # every podcast
    python phase_0_command_line_search/s3_transcribe.py practical-ai     # one podcast
    python phase_0_command_line_search/s3_transcribe.py --limit 1        # one transcript: test your speed
    python phase_0_command_line_search/s3_transcribe.py --force          # make transcripts again
    python phase_0_command_line_search/s3_transcribe.py --batch-size 16  # batched Whisper: faster on a GPU

Every transcript has the same shape, whichever way it was made:
    {"guid": ..., "title": ..., "source": "VTT" or "Whisper",
     "segments": [{"start": 5, "end": 7, "text": "..."}, ...]}
Times are whole seconds. There are no speakers: VTT <v Name> tags are dropped.

A job is one episode to transcribe. A non-job is one we won't, with its reason:
    job = {
        "podcast": "rosepod",
        "episode": {"guid": "1f41...", "filename": "1a47...", "title": "Why STEM?", ...},
        "transcript_path": Path("data/rosepod/transcripts/1a4768e98f60b41e.json"),
        "vtt_path": None,
        "audio_path": Path("data/rosepod/audio/1a4768e98f60b41e.mp3"),
        "status": "Not started",  # then "Done" or "Failed"
    }
    non_job = {"podcast": "rosepod", "episode": {...}, "reason": "No VTT or audio file"}
"""

import argparse
import html
import json
import re
import time

# Reuse stage 1's data folder and stage 2's podcast choice, so they live in one place.
from s1_discover import DATA_DIR
from s2_download import choose_podcasts

# Rough Whisper speeds, in seconds of audio per second of work, for print_estimate().
# These are guesses: run with --limit 1 to measure your own machine's speed.
GUESSED_SPEED = {"GPU": 20, "CPU": 1}


# ---------------------------------------------------------------- command line


def parse_args():
    """Read the command line: an optional podcast folder_name, --limit N and --force."""
    parser = argparse.ArgumentParser(description="Convert each episode's VTT, or run Whisper on its audio.")
    parser.add_argument("podcast", nargs="?",
                        help="folder_name of one podcast from podcasts.json (default: all of them)")
    parser.add_argument("--limit", type=int,
                        help="make at most N transcripts, for testing")
    parser.add_argument("--force", action="store_true",
                        help="make the transcript again even if it already exists")
    parser.add_argument("--batch-size", type=int,
                        help="run Whisper on N pieces of an episode at once (try 8 or 16 on a GPU; "
                             "uses more GPU memory). Default: off, one piece at a time")
    return parser.parse_args()


# ---------------------------------------------------------------- planning the work


def find_audio(folder, filename):
    """The episode's downloaded audio file (any extension), or None. A .part file is unfinished."""
    for path in (folder / "audio").glob(f"{filename}.*"):
        if path.suffix != ".part":
            return path
    return None


def plan_podcast(podcast, force, jobs, non_jobs):
    """Sort one podcast's episodes into jobs and non-jobs, in episodes.json order.

    podcast is the folder_name, like "practical-ai". Appends to jobs and non_jobs; returns nothing.
    """
    folder = DATA_DIR / podcast
    episodes_file = folder / "episodes.json"
    if not episodes_file.exists():
        print(f"{podcast}: no episodes.json, run s1_discover.py first")
        return
    episodes = json.loads(episodes_file.read_text(encoding="utf-8"))

    for episode in episodes:
        filename = episode["filename"]
        transcript_path = folder / "transcripts" / f"{filename}.json"
        if transcript_path.exists() and not force:
            non_jobs.append({"podcast": podcast, "episode": episode, "reason": "Already transcribed"})
            continue

        vtt_path = folder / "raw_transcripts" / f"{filename}.vtt"
        audio_path = find_audio(folder, filename)
        if not vtt_path.exists():
            vtt_path = None
        if vtt_path is None and audio_path is None:
            non_jobs.append({"podcast": podcast, "episode": episode, "reason": "No VTT or audio file"})
            continue

        jobs.append({"podcast": podcast, "episode": episode, "transcript_path": transcript_path,
                     "vtt_path": vtt_path, "audio_path": audio_path, "status": "Not started"})


def print_plan(podcasts, jobs, non_jobs):
    """Print a table: per podcast, how many episodes go to VTT, to Whisper, and why the rest won't."""
    reasons = sorted({non_job["reason"] for non_job in non_jobs})
    columns = ["VTT", "Whisper"] + reasons
    names = [podcast["folder_name"] for podcast in podcasts]
    width = max(len(name) for name in names + ["podcast"])

    print(f"{'podcast':<{width}}  " + "  ".join(f"{c:>20}" for c in columns))
    for name in names:
        counts = [sum(j["podcast"] == name and j["vtt_path"] is not None for j in jobs),
                  sum(j["podcast"] == name and j["vtt_path"] is None for j in jobs)]
        counts += [sum(n["podcast"] == name and n["reason"] == r for n in non_jobs) for r in reasons]
        print(f"{name:<{width}}  " + "  ".join(f"{c:>20}" for c in counts))
    print()


def format_seconds(seconds):
    """3725 -> '1 h 2 min 5 s'"""
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} h {minutes} min {secs} s"


def print_estimate(jobs):
    """Print how many transcripts this run makes and roughly how long Whisper will take."""
    vtt_count = sum(job["vtt_path"] is not None for job in jobs)
    whisper_jobs = [job for job in jobs if job["vtt_path"] is None]
    print(f"{len(jobs)} transcripts to make: {vtt_count} from VTT (about a second each), "
          f"{len(whisper_jobs)} with Whisper.")
    if whisper_jobs:
        # duration_seconds comes from the feed (stage 1). Some feeds leave it out: count those as 0.
        audio_seconds = sum(job["episode"].get("duration_seconds") or 0 for job in whisper_jobs)
        guesses = ", ".join(f"{format_seconds(audio_seconds / speed)} on a {device}"
                            for device, speed in GUESSED_SPEED.items())
        print(f"Whisper has {audio_seconds / 3600:.1f} hours of audio: roughly {guesses}.")
    print()


# ---------------------------------------------------------------- Whisper


def load_whisper_model(jobs, batch_size=None):
    """Load Whisper on the best device that works, or return None if no job needs it or none works.

    With a batch_size, wrap the model in a BatchedInferencePipeline: it cuts each episode into
    pieces at the silences and runs batch_size pieces through the model at once. A GPU has room
    to do that in parallel, so it's several times faster there; on a CPU it helps much less.

    Uses check_whisper.py's device list. Loading can succeed on a GPU whose libraries are missing
    and then fail on the first audio, so each device must transcribe hello_world.wav before we trust it.
    """
    if all(job["vtt_path"] is not None for job in jobs):
        return None  # every job has a VTT: skip the slow model load

    # Imported here, not at the top, so VTT-only runs work without faster-whisper installed.
    try:
        from check_whisper import AUDIO, MODEL, whisper_devices
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ImportError as error:
        print(f"Can't load Whisper ({error}): the Whisper jobs will fail.\n")
        return None

    for device, compute_type in whisper_devices():
        try:
            print(f"Loading Whisper {MODEL} on {device} ({compute_type}) ...")
            model = WhisperModel(MODEL, device=device, compute_type=compute_type)
            segments, _ = model.transcribe(AUDIO, language="en")
            list(segments)  # transcribe() is lazy: this is where it really runs
            print(f"Whisper works on {device}.")
            if batch_size:
                if device == "cpu":
                    print("Batching on a CPU: expect a small speedup at best.")
                print(f"Batching {batch_size} pieces of each episode at once.")
                model = BatchedInferencePipeline(model=model)
            print()
            return model
        except Exception as error:
            print(f"Whisper didn't work on {device} ({error}).")
    print("Whisper didn't work on any device: the Whisper jobs will fail.\n")
    return None


# ---------------------------------------------------------------- the main action


def transcribe_job(k, jobs, whisper_model, batch_size=None):
    """Make the transcript for jobs[k]: from its VTT if it has one, else with Whisper.

    Sets the job's status to "Done" or "Failed". A failure is printed and the run goes on.
    """
    job = jobs[k]
    episode = job["episode"]
    prefix = f"[{k + 1}/{len(jobs)}] {job['podcast']} {episode['title'][:60]!r}"
    start = time.monotonic()
    try:
        if job["vtt_path"] is not None:
            segments, source = parse_vtt(job["vtt_path"]), "VTT"
        else:
            if whisper_model is None:
                raise RuntimeError("Whisper isn't loaded")
            print(f"{prefix} Whisper ...", flush=True)  # takes minutes: show what it's working on
            segments, source = parse_audio(whisper_model, job["audio_path"], batch_size), "Whisper"
        if not segments:
            raise ValueError("no speech found")
        write_transcript(job["transcript_path"], episode, source, segments)
    except Exception as error:  # one bad episode never stops the run; a rerun tries it again
        job["status"] = "Failed"
        job["error"] = str(error)
        print(f"{prefix} FAILED: {error}")
        return

    job["status"] = "Done"
    print(f"{prefix} {source}: {len(segments)} segments in {time.monotonic() - start:.1f} s")


def parse_vtt(vtt_path):
    """Path 1: return the VTT's cues as segments, one {start, end, text} per cue, speaker tags dropped.

    A VTT file is blocks separated by blank lines. A cue block has an optional ID line, a timing
    line, then text lines. Other blocks (the WEBVTT header, NOTE, STYLE) have no timing line.
    """
    # A timing line: "00:01:25.385 --> 00:01:26.825", maybe with settings after. Hours are optional.
    timing = re.compile(r"((?:\d+:)?\d{2}:\d{2}[.,]\d{3})\s+-->\s+((?:\d+:)?\d{2}:\d{2}[.,]\d{3})")
    tag = re.compile(r"<[^>]*>")  # <v Dan>, </v>, <i>, <00:01:02.000>, ...

    segments = []
    text = vtt_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            match = timing.search(line)
            if match:
                break
        else:
            continue  # no timing line: not a cue
        # Drop the tags, turn entities like &amp; back into characters, and tidy the spaces.
        words = " ".join(html.unescape(tag.sub("", " ".join(lines[i + 1:]))).split())
        if words:
            segments.append({"start": round(vtt_seconds(match.group(1))),
                             "end": round(vtt_seconds(match.group(2))),
                             "text": words})
    return segments


def vtt_seconds(timestamp):
    """'01:25.385' or '00:01:25.385' -> 85.385"""
    seconds = 0.0
    for part in timestamp.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_audio(whisper_model, audio_path, batch_size=None):
    """Path 2: transcribe the audio file with Whisper and return its segments.

    whisper_model is a WhisperModel, or a BatchedInferencePipeline when batch_size is set.
    The pipeline's transcribe() takes the same arguments plus batch_size.
    """
    batching = {"batch_size": batch_size} if batch_size else {}
    segments, _ = whisper_model.transcribe(
        str(audio_path),
        language="en",                     # every show is English; a wrong guess ruins a whole episode
        vad_filter=True,                   # skip silence and music: faster, fewer invented lines
        condition_on_previous_text=False,  # stops one mistake from repeating for minutes
        **batching,                        # nothing, or batch_size=N for the batched pipeline
    )
    # segments is a generator: the minutes of work happen inside this loop.
    return [{"start": round(s.start), "end": round(s.end), "text": s.text.strip()}
            for s in segments if s.text.strip()]


def write_transcript(path, episode, source, segments):
    """Write the transcript JSON to path.part, then rename it to path.

    One segment per line, so the files are readable and git diffs stay small.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_name(path.name + ".part")
    header = {"guid": episode["guid"], "title": episode["title"], "source": source}
    lines = [f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)},"
             for k, v in header.items()]
    rows = [f"    {json.dumps(s, ensure_ascii=False)}" for s in segments]
    text = "{\n" + "\n".join(lines) + '\n  "segments": [\n' + ",\n".join(rows) + "\n  ]\n}\n"
    part_path.write_text(text, encoding="utf-8")
    # Only a complete transcript gets the real name, so a crash never leaves one that looks finished.
    part_path.replace(path)


# ---------------------------------------------------------------- summary


def print_summary(podcasts, jobs, non_jobs, start_time):
    """Print the ending table: per podcast, Done, Failed, Not started and skipped; then the run time."""
    columns = ["Done", "Failed", "Not started", "Skipped"]
    names = [podcast["folder_name"] for podcast in podcasts]
    width = max(len(name) for name in names + ["podcast"])

    print()
    print(f"{'podcast':<{width}}  " + "  ".join(f"{c:>11}" for c in columns))
    for name in names:
        counts = [sum(j["podcast"] == name and j["status"] == status for j in jobs)
                  for status in columns[:3]]
        counts.append(sum(n["podcast"] == name for n in non_jobs))
        print(f"{name:<{width}}  " + "  ".join(f"{c:>11}" for c in counts))

    print(f"\nRun time: {format_seconds(time.monotonic() - start_time)}.")
    failed = [job for job in jobs if job["status"] == "Failed"]
    if failed:
        print(f"{len(failed)} failed (rerun to try them again):")
        for job in failed:
            print(f"  {job['podcast']} {job['episode']['title'][:60]!r}: {job['error']}")


# ---------------------------------------------------------------- main


def main():
    args = parse_args()
    start_time = time.monotonic()  # monotonic: a clock change mid-run can't break the run time
    podcasts = choose_podcasts(args.podcast)
    jobs = []      # episodes to transcribe this run
    non_jobs = []  # episodes we won't, each with its reason
    for podcast in podcasts:
        plan_podcast(podcast["folder_name"], args.force, jobs, non_jobs)
    print_plan(podcasts, jobs, non_jobs)
    if args.limit is not None:
        jobs = jobs[:args.limit]  # for testing run only the first N jobs
    print_estimate(jobs)
    whisper_model = load_whisper_model(jobs, args.batch_size)  # load the Whisper model only if needed
    try:
        for k in range(len(jobs)):
            transcribe_job(k, jobs, whisper_model, args.batch_size)
    except KeyboardInterrupt:
        print("\nStopped with Ctrl+C")
    print_summary(podcasts, jobs, non_jobs, start_time)


if __name__ == "__main__":
    main()
