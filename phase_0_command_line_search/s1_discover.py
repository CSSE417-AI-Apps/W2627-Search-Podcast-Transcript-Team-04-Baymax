"""Stage 1: Discovery.

Reads data/podcasts.json, saves each podcast's RSS feed, then turns the feed into
show.json (the podcast) and episodes.json (one dict per episode).

Run from the repo root:
    python phase_0_command_line_search/s1_discover.py             # fetch, then parse
    python phase_0_command_line_search/s1_discover.py --no-fetch  # only re-parse saved feeds

Writes, for each podcast, in data/{folder_name}/:
    feed.xml       the server's exact bytes
    show.json      title, author, link, image, description from the <channel>
                   (an optional "link" in podcasts.json replaces the feed's link)
    episodes.json  one dict per <item>, keeping only what later stages need
"""

import argparse
import hashlib
import html
import json
import re
import ssl
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

# data/ sits next to this script's folder, so the script works from any working directory.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PODCASTS_FILE = DATA_DIR / "podcasts.json"
FEED_FILENAME = "feed.xml"  # saved in each podcast's folder by fetch_feeds, read by parse_feeds

# XML namespaces used by podcast feeds. ElementTree needs the full URI, not the prefix.
NS = {
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
    "podcast": "https://podcastindex.org/namespace/1.0",
}

# Some hosts reject Python's default "Python-urllib" user agent.
USER_AGENT = "Mozilla/5.0 (compatible; podcast-search-student-project)"


def make_ssl_context():
    """Prefer certifi's up-to-date certificates when it's installed.

    On some Windows machines Python's default (the Windows store) has an expired
    root certificate, and HTTPS fails with CERTIFICATE_VERIFY_FAILED.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL_CONTEXT = make_ssl_context()


def load_podcasts():
    """The podcasts listed in podcasts.json, minus any with "enabled": false."""
    podcasts = json.loads(PODCASTS_FILE.read_text(encoding="utf-8"))
    return [p for p in podcasts if p.get("enabled", True)]


# ---------------------------------------------------------------- step 1: fetch


def fetch_feeds():
    """Download each feed to data/{folder_name}/feed.xml. Needs the network."""
    for podcast in load_podcasts():
        folder = DATA_DIR / podcast["folder_name"]
        folder.mkdir(parents=True, exist_ok=True)
        feed_path = folder / FEED_FILENAME
        part_path = folder / (FEED_FILENAME + ".part")

        print(f"Fetching {podcast['title']} ... ", end="", flush=True)
        try:
            request = urllib.request.Request(podcast["feed_url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                data = response.read()
            # Write to .part first, then rename: a crash never leaves a half feed.xml.
            part_path.write_bytes(data)
            part_path.replace(feed_path)
            print(f"{len(data) / 1_000_000:.1f} MB")
        except Exception as error:  # one bad feed shouldn't stop the others
            print(f"FAILED: {error}")


# ---------------------------------------------------------------- step 2: parse


def text_of(element, path):
    """Stripped text of the first match for path, or None."""
    found = element.find(path, NS)
    if found is None or found.text is None:
        return None
    return found.text.strip() or None


def clean_description(raw):
    """Show notes are often HTML. Keep plain text: drop tags, decode &amp; etc."""
    if not raw:
        return None
    no_tags = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(no_tags)).strip() or None


def parse_duration(raw):
    """itunes:duration is "3665", "61:05" or "1:01:05". Returns seconds, or None."""
    if not raw:
        return None
    try:
        seconds = 0
        for part in raw.strip().split(":"):
            seconds = seconds * 60 + float(part)
        return int(seconds)
    except ValueError:
        return None


def parse_date(raw):
    """RSS pubDate (RFC 822, "Thu, 18 Jun 2026 03:00:00 -0400") to ISO 8601."""
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw).isoformat()
    except (TypeError, ValueError):
        return None


def filename_for(guid):
    """A 16-character name for every file about this episode, the same on every run.

    Never use Python's hash(): it changes every time Python starts.
    """
    return hashlib.blake2b(guid.encode("utf-8"), digest_size=8).hexdigest()


def parse_show(channel):
    image = channel.find("itunes:image", NS)
    image_url = image.get("href") if image is not None else text_of(channel, "image/url")
    return {
        "title": text_of(channel, "title"),
        "author": text_of(channel, "itunes:author"),
        "link": text_of(channel, "link"),
        "image": image_url,
        "description": clean_description(text_of(channel, "description")),
    }


def parse_episode(item):
    guid = text_of(item, "guid")
    enclosure = item.find("enclosure")

    # Podcasting 2.0: <podcast:transcript url="..." type="text/vtt"/>. We only use VTT.
    vtt_url = None
    for transcript in item.findall("podcast:transcript", NS):
        if transcript.get("type") == "text/vtt":
            vtt_url = transcript.get("url")
            break

    return {
        "guid": guid,
        "filename": filename_for(guid) if guid else None,
        "title": text_of(item, "title"),
        "date": parse_date(text_of(item, "pubDate")),
        "description": clean_description(text_of(item, "description")),
        "audio_url": enclosure.get("url") if enclosure is not None else None,
        "audio_type": enclosure.get("type") if enclosure is not None else None,
        "duration_seconds": parse_duration(text_of(item, "itunes:duration")),
        "vtt_url": vtt_url,
    }


def parse_feeds():
    """Turn each saved feed.xml into show.json and episodes.json. No network."""
    for podcast in load_podcasts():
        folder = DATA_DIR / podcast["folder_name"]
        feed_path = folder / FEED_FILENAME
        if not feed_path.exists():
            print(f"{podcast['title']}: no feed.xml, skipping (did fetch_feeds fail?)")
            continue

        try:
            channel = ET.parse(feed_path).getroot().find("channel")
        except ET.ParseError as error:  # one bad feed shouldn't stop the others
            print(f"{podcast['title']}: FAILED to parse feed.xml: {error}")
            continue

        show = parse_show(channel)
        # Optional "link" in podcasts.json overrides a feed's broken or private <link>.
        if podcast.get("link"):
            show["link"] = podcast["link"]

        episodes = []
        seen_guids = set()
        for item in channel.findall("item"):
            episode = parse_episode(item)
            if not episode["guid"]:
                print(f"  WARNING: skipping episode with no guid: {episode['title']!r}")
                continue
            if episode["guid"] in seen_guids:
                print(f"  WARNING: skipping duplicate guid {episode['guid']!r}: {episode['title']!r}")
                continue
            seen_guids.add(episode["guid"])
            episodes.append(episode)

        # Cheap to redo, so always rewrite.
        write_json(folder / "show.json", show)
        write_json(folder / "episodes.json", episodes)

        with_vtt = sum(1 for e in episodes if e["vtt_url"])
        hours = sum(e["duration_seconds"] or 0 for e in episodes) / 3600
        print(f"{podcast['title']}: {len(episodes)} episodes, {hours:.0f} h, {with_vtt} with VTT")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Fetch each podcast's RSS feed and parse it.")
    parser.add_argument("--no-fetch", action="store_true",
                        help="skip downloading; only re-parse the saved feed.xml files")
    args = parser.parse_args()

    if not args.no_fetch:
        fetch_feeds()  # step 1: needs the network
    parse_feeds()      # step 2: no network


if __name__ == "__main__":
    main()
