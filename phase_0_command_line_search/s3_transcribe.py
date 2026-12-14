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

Every transcript has the same shape, whichever way it was made:
    {"guid": ..., "title": ..., "source": "VTT" or "Whisper",
     "segments": [{"start": 5, "end": 7, "text": "..."}, ...]}
Times are whole seconds. There are no speakers: VTT <v Name> tags are dropped.
"""

import argparse
import functools
import html
import json
import re
import time

# Reuse stage 1's paths, stage 2's podcast choice and --limit, and the Whisper check's device list.
from s1_discover import DATA_DIR
from s2_download import apply_limit, choose_podcasts
from check_whisper import AUDIO as TEST_AUDIO, MODEL, whisper_devices

from faster_whisper import WhisperModel


# ---------------------------------------------------------------- planning the work


def find_audio(folder, filename):
    """The episode's downloaded audio file (any extension), or None. A .part file is unfinished."""
    for path in (folder / "audio").glob(f"{filename}.*"):
        if path.suffix != ".part":
            return path
    return None


def plan_podcast(podcast, force, stats):
    """The transcripts this podcast still needs, in episodes.json order (newest first).

    Each job is a dict: podcast, kind ("vtt" or "whisper"), source_path, out_path, guid, title.
    Fills in stats for episodes, skipped, and missing (nothing downloaded for it yet).
    """
    folder = DATA_DIR / podcast["folder_name"]
    episodes_file = folder / "episodes.json"
    if not episodes_file.exists():
        print(f"{podcast['folder_name']}: no episodes.json, run s1_discover.py first")
        return []

    episodes = json.loads(episodes_file.read_text(encoding="utf-8"))
    stats["episodes"] = len(episodes)

    jobs = []
    for episode in episodes:
        filename = episode["filename"]
        out_path = folder / "transcripts" / f"{filename}.json"
        if not force and out_path.exists():
            stats["skipped"] += 1
            continue

        # Prefer the VTT: the podcast's own transcript, and seconds instead of minutes.
        vtt_path = folder / "raw_transcripts" / f"{filename}.vtt"
        audio_path = find_audio(folder, filename)
        if vtt_path.exists():
            kind, source_path = "vtt", vtt_path
        elif audio_path is not None:
            kind, source_path = "whisper", audio_path
        else:
            stats["missing"] += 1  # s2 hasn't downloaded anything for this episode
            continue

        jobs.append({"podcast": podcast["folder_name"], "kind": kind, "source_path": source_path,
                     "out_path": out_path, "guid": episode["guid"], "title": episode["title"]})
    return jobs


# ---------------------------------------------------------------- VTT


# A cue's timing line: "00:01:25.385 --> 00:01:26.825", maybe followed by settings like "align:start".
# The hours are optional in VTT ("01:25.385"), so they're an optional group.
TIMING = re.compile(r"((?:\d+:)?\d{2}:\d{2}[.,]\d{3})\s+-->\s+((?:\d+:)?\d{2}:\d{2}[.,]\d{3})")
TAG = re.compile(r"<[^>]*>")  # <v Dan>, </v>, <i>, <00:01:02.000>, ...


def vtt_seconds(timestamp):
    """'01:25.385' or '00:01:25.385' -> 85.385"""
    seconds = 0.0
    for part in timestamp.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_vtt(path):
    """Return the VTT's cues as segments: one {start, end, text} per cue, speaker tags dropped.

    A VTT file is blocks separated by blank lines. A cue block has an optional ID line, a timing
    line, then one or more text lines. Other blocks (the WEBVTT header, NOTE, STYLE) have no
    timing line, so they're skipped.
    """
    segments = []
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").replace("\r\n", "\n"))
    for block in blocks:
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            match = TIMING.search(line)
            if match:
                break
        else:
            continue  # no timing line: not a cue
        # Drop the tags, then turn entities like &amp; back into characters.
        text = html.unescape(TAG.sub("", " ".join(lines[i + 1:])))
        text = " ".join(text.split())  # one space between words, none at the ends
        if text:
            segments.append({"start": round(vtt_seconds(match.group(1))),
                             "end": round(vtt_seconds(match.group(2))),
                             "text": text})
    return segments


# ---------------------------------------------------------------- Whisper


@functools.cache  # load the model once per run, not once per episode
def load_whisper():
    """Whisper on the best device that works, or None if none does.

    Loading can succeed on a GPU whose libraries are missing, and then fail on the first audio.
    So each device has to transcribe the little hello_world.wav test file before we trust it.
    """
    for device, compute_type in whisper_devices():
        try:
            print(f"Loading Whisper {MODEL} on {device} ({compute_type}) ...")
            model = WhisperModel(MODEL, device=device, compute_type=compute_type)
            segments, _ = model.transcribe(str(TEST_AUDIO), language="en")
            list(segments)  # transcribe() is lazy: this is where it really runs
            print(f"Whisper works on {device}.")
            return model
        except Exception as error:
            print(f"Whisper didn't work on {device} ({error}).")
    return None


def whisper_segments(path):
    """Transcribe the audio file. Returns (segments, seconds of audio)."""
    model = load_whisper()
    if model is None:
        raise RuntimeError("Whisper didn't work on any device")
    segments, info = model.transcribe(
        str(path),
        language="en",                     # every show is English; a wrong guess ruins a whole episode
        beam_size=5,                       # already the default; written so you see it
        vad_filter=True,                   # skip silence and music: faster, fewer invented lines
        condition_on_previous_text=False,  # stops one mistake from repeating for minutes
    )
    # segments is a generator: the minutes of work happen inside this loop.
    result = [{"start": round(s.start), "end": round(s.end), "text": s.text.strip()}
              for s in segments if s.text.strip()]
    return result, info.duration


# ---------------------------------------------------------------- writing


def write_transcript(path, transcript):
    """Write the transcript to path.part, then rename it to path.

    One segment per line, so the committed files are readable and git diffs stay small.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_name(path.name + ".part")
    header = {key: transcript[key] for key in ("guid", "title", "source")}
    lines = [f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}," for k, v in header.items()]
    segments = [f"    {json.dumps(s, ensure_ascii=False)}" for s in transcript["segments"]]
    text = "{\n" + "\n".join(lines) + '\n  "segments": [\n' + ",\n".join(segments) + "\n  ]\n}\n"
    part_path.write_text(text, encoding="utf-8")
    # Only a complete transcript gets the real name, so a crash never leaves one that looks finished.
    part_path.replace(path)


# ---------------------------------------------------------------- running


def run_jobs(jobs, stats_by_podcast):
    """Make every transcript, printing [i/total] progress. Adds to each podcast's stats as it goes,
    so the counts are right even if Ctrl-C stops the run partway."""
    for i, job in enumerate(jobs, start=1):
        stats = stats_by_podcast[job["podcast"]]
        prefix = f"[{i}/{len(jobs)}] {job['podcast']} {job['kind']:<7} {job['title'][:60]!r}"
        try:
            if job["kind"] == "vtt":
                segments, source = parse_vtt(job["source_path"]), "VTT"
            else:
                print(prefix, flush=True)  # Whisper takes minutes: show what it's working on
                start = time.monotonic()
                segments, audio_seconds = whisper_segments(job["source_path"])
                minutes = (time.monotonic() - start) / 60
                source = "Whisper"
            if not segments:
                raise ValueError("no speech found")
            write_transcript(job["out_path"], {"guid": job["guid"], "title": job["title"],
                                               "source": source, "segments": segments})
        except Exception as error:  # one bad episode never stops the run; a rerun tries again
            print(f"{prefix} FAILED: {error}")
            stats["failed"] += 1
            continue

        if job["kind"] == "vtt":
            stats["vtt"] += 1
            print(f"{prefix} {len(segments)} segments")
        else:
            stats["whisper"] += 1
            stats["whisper_seconds"] += audio_seconds
            speed = audio_seconds / 60 / minutes if minutes else 0
            print(f"    {audio_seconds / 60:.0f} min of audio in {minutes:.1f} min ({speed:.1f}x realtime),"
                  f" {len(segments)} segments")


# ---------------------------------------------------------------- summary


def print_summary(stats_by_podcast, seconds):
    columns = ["episodes", "vtt", "whisper", "skipped", "failed"]
    width = max([len("podcast")] + [len(name) for name in stats_by_podcast])
    print()
    print(f"{'podcast':<{width}}  " + "  ".join(f"{c:>8}" for c in columns))
    for name, stats in stats_by_podcast.items():
        print(f"{name:<{width}}  " + "  ".join(f"{stats[c]:>8}" for c in columns))

    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    whisper_hours = sum(stats["whisper_seconds"] for stats in stats_by_podcast.values()) / 3600
    print(f"\nRun time: {hours} h {minutes} min {secs} s.  Whisper transcribed {whisper_hours:.1f} hours of audio.")

    # Episodes that are in none of the columns above, so the numbers add up.
    for name, stats in stats_by_podcast.items():
        if stats["missing"]:
            print(f"{name}: {stats['missing']} episodes have no VTT or audio yet (run s2_download.py)")


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description="Convert each episode's VTT, or run Whisper on its audio.")
    parser.add_argument("podcast", nargs="?",
                        help="folder_name of one podcast from podcasts.json (default: all of them)")
    parser.add_argument("--limit", type=int,
                        help="make at most N new transcripts in total, spread over the podcasts")
    parser.add_argument("--force", action="store_true",
                        help="make the transcript again even if it already exists")
    args = parser.parse_args()

    started = time.monotonic()
    podcasts = choose_podcasts(args.podcast)

    stats_by_podcast = {}
    jobs_per_podcast = []
    for podcast in podcasts:
        stats = {"episodes": 0, "vtt": 0, "whisper": 0, "skipped": 0, "failed": 0,
                 "missing": 0, "whisper_seconds": 0.0}
        stats_by_podcast[podcast["folder_name"]] = stats
        jobs = plan_podcast(podcast, args.force, stats)
        # Whisper jobs first when --limit chooses, so --limit 1 really tests your Whisper speed ...
        jobs.sort(key=lambda job: job["kind"] != "whisper")
        jobs_per_podcast.append(jobs)

    jobs = [job for podcast_jobs in apply_limit(jobs_per_podcast, args.limit) for job in podcast_jobs]
    # ... but VTTs first when running: they're done in seconds, so teammates get those transcripts
    # right away instead of after hours of Whisper. sort() is stable: podcast order is kept.
    jobs.sort(key=lambda job: job["kind"] != "vtt")
    print(f"{len(jobs)} transcripts to make "
          f"({sum(j['kind'] == 'vtt' for j in jobs)} from VTT, {sum(j['kind'] == 'whisper' for j in jobs)} with Whisper).\n")

    try:
        run_jobs(jobs, stats_by_podcast)
    except KeyboardInterrupt:
        # Transcripts are written only when complete, so the one in progress is simply redone.
        print("\nInterrupted. Rerun to continue where this stopped.")
    finally:
        print_summary(stats_by_podcast, time.monotonic() - started)


if __name__ == "__main__":
    main()
