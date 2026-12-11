# Phase 0: Command Line Search

Run every script from the repo root. Each stage reads the previous stage's files in
`data/{folder_name}/` and writes its own.

| Script | Reads | Writes |
|---|---|---|
| `s1_discover.py` | `data/podcasts.json`, each RSS feed | `feed.xml`, `show.json`, `episodes.json` |
| `s2_download.py` | `episodes.json` | `raw_transcripts/{filename}.vtt` or `audio/{filename}.mp3` |

## s1_discover.py

```bash
python phase_0_command_line_search/s1_discover.py             # download every feed, then parse
python phase_0_command_line_search/s1_discover.py --no-fetch  # only re-parse the saved feed.xml files
```

## s2_download.py

For each episode in `episodes.json`, downloads **one** file:

- the feed's VTT transcript to `raw_transcripts/{filename}.vtt`, if the episode has a `vtt_url`;
- otherwise its audio to `audio/{filename}.mp3` (or `.m4a` etc., from `audio_type`).

`{filename}` is the episode's 16-character `filename` from `episodes.json`.

### Usage

```bash
python phase_0_command_line_search/s2_download.py [podcast] [--limit N] [--force]
```

| Argument | Meaning |
|---|---|
| `podcast` | Optional. The `folder_name` of one podcast in `podcasts.json`. Leave it out to do every podcast. An unknown name prints the valid ones. |
| `--limit N` | Download at most N episodes in total, taken round-robin: one from each podcast in turn. Episodes that are skipped don't count. |
| `--force` | Download again even if the file or the transcript already exists. |

### Examples

```bash
# Try it first: 3 downloads, spread over the podcasts
python phase_0_command_line_search/s2_download.py --limit 3

# Everything one podcast still needs
python phase_0_command_line_search/s2_download.py practical-ai

# Everything every podcast still needs (can be many GB of audio)
python phase_0_command_line_search/s2_download.py

# See what's already done, without downloading anything
python phase_0_command_line_search/s2_download.py --limit 0
```

### It never redoes work

Before downloading an episode, it skips it if any of these exist:

1. `transcripts/{filename}.json` (stage 3 already finished it)
2. `raw_transcripts/{filename}.vtt` or `audio/{filename}.*`

So you can stop it (Ctrl-C) or let it crash, and just rerun it. Downloads are written to
`{filename}.mp3.part` and renamed only when complete, so a half download is never mistaken
for a finished one.

One bad episode never stops the run: a failed download, or an episode with no URL, is
printed and counted, and the next rerun tries it again.

### Output

A line per file as it goes, then a summary:

```
[1/4] the-official-podcast audio 'The Battle Of The Obscure Streamers | The Off' 157.3 MB in 17 s
[2/4] service95-book-club audio 'Bread Of Angels: Patti Smith On Love, Loss & Gr' 82.6 MB in 8 s
[3/4] podnews-daily vtt   'Rupert Grint is the voice of Treasure Island' 7 KB in 0 s
[4/4] practical-ai vtt   'Building Safer AI Agents: Zero Trust & Risk Management' 50 KB in 0 s

podcast                 episodes  downloaded     skipped      failed
the-official-podcast         515           1           0           0
...
Run time: 0 min 26 s.  Downloaded: 0.24 GB.
```

`audio/` and `raw_transcripts/` are gitignored: audio is about 60 MB per hour, far too big for GitHub.
