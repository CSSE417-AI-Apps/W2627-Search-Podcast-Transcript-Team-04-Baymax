"""Stage 2: Audio/VTT Download.

For each episode in data/{folder_name}/episodes.json, download what stage 3 needs:
    raw_transcripts/{filename}.vtt   if the feed publishes a VTT transcript
    audio/{filename}.{ext}           otherwise (ext from audio_type: .mp3, .m4a, ...)

Run from the repo root:
    python phase_0_command_line_search/s2_download.py                  # every podcast
    python phase_0_command_line_search/s2_download.py practical-ai     # one podcast
    python phase_0_command_line_search/s2_download.py --limit 5        # 5 downloads, spread over podcasts
    python phase_0_command_line_search/s2_download.py --force          # download again anyway

Never redoes work: an episode is skipped if its transcript, VTT or audio already exists.
See README.md in this folder for more.
"""

import argparse
import json
import sys
import time
import urllib.request
from itertools import zip_longest

# Reuse stage 1's podcast list, paths and HTTP settings, so they live in one place.
from s1_discover import DATA_DIR, SSL_CONTEXT, USER_AGENT, load_podcasts

# audio_type (the <enclosure type="...">) to file extension. Unknown types fall back to .mp3.
AUDIO_EXTENSIONS = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
}
DEFAULT_EXTENSION = ".mp3"

CHUNK_BYTES = 1024 * 1024  # read downloads 1 MB at a time, so a big mp3 never sits in memory
TIMEOUT_SECONDS = 60       # give up if the server sends nothing for this long


# ---------------------------------------------------------------- choosing podcasts


def choose_podcasts(name):
    """Every podcast in podcasts.json, or just the one named. Exits on an unknown name."""
    podcasts = load_podcasts()
    if name is None:
        return podcasts
    chosen = [p for p in podcasts if p["folder_name"] == name]
    if not chosen:
        print(f"Unknown podcast {name!r}. Valid names (from podcasts.json):")
        for p in podcasts:
            print(f"  {p['folder_name']}")
        sys.exit(1)
    return chosen


# ---------------------------------------------------------------- planning the work


def already_downloaded(folder, filename):
    """True if this episode's transcript, VTT or audio is already on disk."""
    if (folder / "transcripts" / f"{filename}.json").exists():
        return True  # stage 3 already finished it: nothing to download
    if (folder / "raw_transcripts" / f"{filename}.vtt").exists():
        return True
    # Any extension counts (.mp3, .m4a, ...), but a .part file is an unfinished download.
    return any(p.suffix != ".part" for p in (folder / "audio").glob(f"{filename}.*"))


def plan_podcast(podcast, force, stats):
    """The downloads this podcast still needs, newest episode first.

    Each job is a dict: podcast, kind ("vtt" or "audio"), url, path, title.
    Fills in stats for episodes, skipped, and failed (episodes with no URL at all).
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
        if not force and already_downloaded(folder, filename):
            stats["skipped"] += 1
            continue

        # Prefer the VTT: seconds to convert in stage 3, instead of minutes of Whisper.
        if episode.get("vtt_url"):
            kind, url = "vtt", episode["vtt_url"]
            path = folder / "raw_transcripts" / f"{filename}.vtt"
        elif episode.get("audio_url"):
            kind, url = "audio", episode["audio_url"]
            ext = AUDIO_EXTENSIONS.get(episode.get("audio_type"), DEFAULT_EXTENSION)
            path = folder / "audio" / f"{filename}{ext}"
        else:
            print(f"  WARNING: {podcast['folder_name']}: no vtt_url or audio_url: {episode['title']!r}")
            stats["failed"] += 1
            continue

        jobs.append({"podcast": podcast["folder_name"], "kind": kind, "url": url,
                     "path": path, "title": episode["title"]})
    return jobs


def apply_limit(jobs_per_podcast, limit):
    """Keep at most `limit` jobs in total, taken round-robin: one from each podcast in turn.

    With --limit 5 and 3 podcasts that all need work, that's 2 + 2 + 1.
    A podcast with fewer jobs left just drops out of the rotation.
    """
    if limit is None:
        return jobs_per_podcast
    kept = [[] for _ in jobs_per_podcast]
    taken = 0
    # zip_longest walks "row by row": episode 1 of every podcast, then episode 2 of every podcast, ...
    for row in zip_longest(*jobs_per_podcast):
        for i, job in enumerate(row):
            if job is not None and taken < limit:
                kept[i].append(job)
                taken += 1
    return kept


# ---------------------------------------------------------------- downloading


def download(url, path):
    """Stream url to path.part, then rename it to path. Returns the number of bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    size = 0
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS, context=SSL_CONTEXT) as response:
        with open(part_path, "wb") as out:
            while chunk := response.read(CHUNK_BYTES):
                out.write(chunk)
                size += len(chunk)
    # Only a complete download gets the real name, so a crash never leaves a file that looks finished.
    part_path.replace(path)
    return size


def run_jobs(jobs, stats_by_podcast):
    """Download every job, printing [i/total] progress. Adds to each podcast's stats as it goes,
    so the counts are right even if Ctrl-C stops the run partway."""
    for i, job in enumerate(jobs, start=1):
        stats = stats_by_podcast[job["podcast"]]
        prefix = f"[{i}/{len(jobs)}] {job['podcast']} {job['kind']:<5} {job['title'][:60]!r}"
        start = time.monotonic()
        try:
            size = download(job["url"], job["path"])
        except Exception as error:  # one bad episode never stops the run; a rerun tries again
            print(f"{prefix} FAILED: {error}")
            stats["failed"] += 1
            continue
        stats["bytes"] += size
        stats["downloaded"] += 1
        shown = f"{size / 1_000_000:.1f} MB" if size >= 1_000_000 else f"{size / 1_000:.0f} KB"
        print(f"{prefix} {shown} in {time.monotonic() - start:.0f} s")


# ---------------------------------------------------------------- summary


def print_summary(stats_by_podcast, seconds):
    total_bytes = sum(stats["bytes"] for stats in stats_by_podcast.values())
    columns = ["episodes", "downloaded", "skipped", "failed"]
    width = max([len("podcast")] + [len(name) for name in stats_by_podcast])
    print()
    print(f"{'podcast':<{width}}  " + "  ".join(f"{c:>10}" for c in columns))
    for name, stats in stats_by_podcast.items():
        print(f"{name:<{width}}  " + "  ".join(f"{stats[c]:>10}" for c in columns))
    minutes, secs = divmod(int(seconds), 60)
    print(f"\nRun time: {minutes} min {secs} s.  Downloaded: {total_bytes / 1_000_000_000:.2f} GB.")


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description="Download each episode's VTT transcript, or its audio.")
    parser.add_argument("podcast", nargs="?",
                        help="folder_name of one podcast from podcasts.json (default: all of them)")
    parser.add_argument("--limit", type=int,
                        help="download at most N episodes in total, spread over the podcasts")
    parser.add_argument("--force", action="store_true",
                        help="download again even if the file or transcript already exists")
    args = parser.parse_args()

    started = time.monotonic()
    podcasts = choose_podcasts(args.podcast)

    stats_by_podcast = {}
    jobs_per_podcast = []
    for podcast in podcasts:
        stats = {"episodes": 0, "downloaded": 0, "skipped": 0, "failed": 0, "bytes": 0}
        stats_by_podcast[podcast["folder_name"]] = stats
        jobs_per_podcast.append(plan_podcast(podcast, args.force, stats))

    # Download podcast by podcast (easier to follow in the log), after the limit picked which ones.
    jobs = [job for podcast_jobs in apply_limit(jobs_per_podcast, args.limit) for job in podcast_jobs]
    print(f"{len(jobs)} downloads to do.\n")

    try:
        run_jobs(jobs, stats_by_podcast)
    except KeyboardInterrupt:
        # The file in progress stays as .part, so the next run downloads it again.
        print("\nInterrupted. Rerun to continue where this stopped.")
    finally:
        print_summary(stats_by_podcast, time.monotonic() - started)


if __name__ == "__main__":
    main()
