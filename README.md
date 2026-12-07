# news-clips

A command-line tool that finds a short, verified video clip of a named person saying a given
quote, or a few seconds of silent b-roll for a headline, from an allowlist of news channels on
YouTube. It was built to put "the person actually saying it" into
[morning-brief](https://github.com/BogdanStamenovic/morning-brief), and it prints one JSON
document per run.

**Clips are for a private brief only.** They go to Bogdan's own Discord and a tailnet-only
page, and they are not republished. That is why each clip is short (a quote is at most 20 s
including 0.5 s padding on each side, b-roll at most 8 s) and why every result carries its
source attribution: `source_url`, `channel`, `upload_date` and `title`. Show the attribution
next to the clip wherever it is played.

## How it works

`quote`:

1. Searches YouTube through yt-dlp: the speaker plus the first 8 words of the quote, sorted
   by relevance; the speaker plus `--org`, newest first; and, with `--topic`, the speaker plus
   the headline's content words. Relevance searches are limited to the narrowest YouTube
   upload-date window (week, month, year) that covers `--after`; without that, a search for
   "Donald Trump ..." returned mostly 2016-2019 uploads.
2. Keeps only hits whose **channel id** (from full metadata, not the display name, because
   names are not unique) is on the allowlist (`src/news_clips/channels.toml`) or was passed
   with `--official-channel`. It drops uploads before `--after`, live streams, videos over
   `--max-video-min`, and videos whose title and description never name the speaker.
3. Downloads only the audio of up to `--max-candidates` videos, then transcribes it with
   faster-whisper and word timestamps.
4. Aligns the quote against the transcript: an F1 over normalised words (lowercase, no
   punctuation, Cyrillic folded to Latin, diacritics stripped, fillers dropped), where two
   words count as equal if identical or at least 4 letters long with a similarity of 0.8 or
   more. **Only a score of 0.85 or higher counts.**
5. Rejects matches that look like someone else reading the quote: an attribution word in the
   5 words before ("said", "wrote", "warning", ...), or an attribution word or the speaker's
   own surname in the 10 words after. Then, if the `claude` CLI is present, a model reads
   the 60 words on each side and answers `speaker`, `reported` or `unclear`. Only `speaker`
   passes.
6. Downloads just that time range of video (`yt-dlp --download-sections` with forced
   keyframes at the cuts), encodes it to H.264/AAC mp4 at source resolution capped at 1080p.
7. **Transcribes the finished clip and aligns again.** A clip that fails this second check is
   deleted. No clip is returned unless its own audio contains the words.

`broll`:

1. Searches with the headline's content words (newest first), the full headline, and the
   first 4 content words (both by relevance within the `--after` window).
2. Scores relevance as 0.8 x title token overlap + 0.2 x description token overlap. It must
   reach 0.5, and the cheap second check must pass: at least 2 shared title words, including
   one of the headline's proper nouns when it has any (Title Case headlines have no usable
   proper nouns, so that part is skipped for them).
3. Rejects portrait videos (Shorts) unless `--allow-portrait` is given.
4. Cuts `--max-s` seconds starting 10 s in (past most anchor intros), with no audio. If
   ffmpeg's freezedetect or blackdetect says more than half the cut is frozen or black, it
   tries 25 s in, then 40 % of the way through.

### The GPU

Whisper uses CUDA (`large-v3-turbo`, int8_float16, about 1.6 GB of weights) only while it
holds an exclusive `flock` on `/tmp/morning-brief-gpu.lock`, the lock the morning brief's
other GPU jobs share. If the lock stays busy for more than 60 s, or there is no NVIDIA GPU,
or the CUDA worker does not start, it falls back to CPU with `small` (or `small.en` with
`--lang en`). The daily brief needs the GPU 06:45-07:30 CET.

If the caller already holds the lock, set `NEWS_CLIPS_GPU_LOCK=''`. flock is per open file,
so news-clips would otherwise wait on its own caller and drop to CPU after 60 s.

Measured on this box (RTX 4060, Ryzen 5 5600), on a 479 s news video:

| Device | Model | Load | Transcribe | Speed |
|---|---|---|---|---|
| CUDA | large-v3-turbo | 3-4 s (warm) | 11.3 s | 42x real time |
| CPU | small | 1-12 s | 44 s | 11x real time |
| CPU | base | 5 s | 15.5 s | 31x, but misheard "Cloudflare" as "CloudFly" |

## Install

```bash
ownbox install news-clips
```

`ownbox.sh setup` (run by ownbox) creates the stdlib front-end venv in the checkout, a separate
whisper worker venv under `NEWS_CLIPS_HOME` (faster-whisper 1.2.1, `av<16`, the CUDA 12
cuBLAS and cuDNN 9 wheels, no torch; about 2.5 GB), downloads `large-v3-turbo`, `small` and
`small.en` (about 2.5 GB), and installs yt-dlp as a uv tool if it is missing. `update` reruns
the same steps; it keeps the weights and never touches your clips. `remove` deletes the
front-end venv and asks before deleting the worker venv and weights.

`NEWS_CLIPS_HOME` is `/mnt/offload/news-clips` when `/mnt/offload` is mounted, otherwise
`~/.local/share/news-clips`; setup records the choice in `~/.config/news-clips/home`.

It needs ffmpeg with libx264 (a system package, not installed by setup), and it uses the
`claude` CLI for the speaker check when present.

Manual:

```bash
git clone https://github.com/BogdanStamenovic/news-clips && cd news-clips && ./ownbox.sh setup
```

## Usage

```bash
news-clips quote --speaker NAME --text QUOTE [--after YYYY-MM-DD] --out DIR
news-clips broll --query HEADLINE [--after YYYY-MM-DD] [--max-s 8] --out DIR
news-clips doctor
```

| Option | Applies to | Meaning |
|---|---|---|
| `--speaker` | quote | Who says it. Their surname must appear in the video's title or description. |
| `--text` | quote | The verbatim quote. Pass an excerpt if the whole quote takes over 19 s to say. |
| `--org` | quote | The speaker's organisation, added to the by-date search. |
| `--topic` | quote | The story's headline. Adds a speaker + topic search; use it when the quote's own words are generic. |
| `--official-channel` | quote | Also accept this channel (`UC...` id or `@handle`), e.g. the speaker's or company's own. Repeatable. |
| `--lang` | quote | Whisper language code; default is auto-detect. |
| `--device` | quote | `auto` (default), `cuda` or `cpu`. |
| `--no-judge` | quote | Skip the `claude -p` speaker check; text heuristics only. |
| `--max-candidates` | both | Videos to transcribe (quote, default 4) or to vet (b-roll, default 3). |
| `--max-video-min` | quote | Skip videos longer than this (default 45). |
| `--query` | broll | The headline. |
| `--max-s` | broll | Clip length, 1 to 8 s (default 8). |
| `--allow-portrait` | broll | Accept vertical videos. |
| `--after` | both | Only uploads on or after this date. |
| `--out` | both | Output directory. A `.json` sidecar with the result is written next to each clip. |
| `--dry-run` | both | Print the searches, allowlist size and whisper plan. No network. |
| `-v` / `-q` | both | More / no progress on stderr. `-v` also keeps "channel not allowlisted" entries in `tried`. |

Output on success (exit 0):

```json
{
  "found": true, "kind": "quote",
  "path": "/abs/quote-passing-the-baton-...-sBtB4YtmNig-1262.mp4",
  "start_s": 1262.34, "end_s": 1267.82, "duration_s": 5.48,
  "source_url": "https://www.youtube.com/watch?v=sBtB4YtmNig",
  "channel": "C-SPAN", "upload_date": "20261206",
  "title": "Sen. Chuck Schumer (D-NY) Announces Retirement",
  "match_score": 1.0,
  "transcript": "Passing the baton doesn't mean tossing it over to my colleague and saying, here, you go do it.",
  "speaker_check": "judge", "speaker_check_reason": "...",
  "context_before": "...", "context_after": "...",
  "outlet": "C-SPAN", "whisper": "large-v3-turbo/cuda", "elapsed_s": 90.3, "tried": [...]
}
```

`transcript` is what whisper heard in the finished clip; `match_score` is the alignment score
of the finished clip. For b-roll, `match_score` is the relevance, `transcript` is null and
`relevance_detail` lists the shared title words.

Nothing verified (exit 1): `{"found": false, "tried": [{"url", "channel", "title", "reason",
...}], "elapsed_s"}`. When YouTube blocks automated access, the object also has `"blocked":
"<yt-dlp's error>"`.

Exit codes: `0` found (or doctor healthy), `1` nothing verified, blocked, or doctor found a
problem, `2` usage error. stdout carries only the JSON; progress goes to stderr.

### Examples

```bash
news-clips quote --speaker "Chuck Schumer" --text "This is where I pass the baton." \
  --after 2026-12-05 --out ~/clips
news-clips quote --speaker "Matthew Prince" --text "Do not ignore this. Do not underestimate it." \
  --org Cloudflare --official-channel @cloudflare --after 2026-12-01 --out ~/clips
news-clips broll --query "Fighter jet downed near Hormuz was 'friendly fire' incident" \
  --after 2026-12-04 --out ~/clips
```

### The allowlist

`src/news_clips/channels.toml`: BBC News, Reuters, AP, CNBC (three channels), Bloomberg
(two), Guardian News, Sky News, DW News, France 24 English, Al Jazeera English, PBS NewsHour,
CNN, NBC News, CBS News, ABC News (US and Australia), C-SPAN, the White House, N1, RTS (RTS
Sajt and RTS Oko), Nova S and Insajder. Ids were resolved with yt-dlp on 2026-12-07.

Add or remove channels in `~/.config/news-clips/channels.toml`:

```toml
disabled = ["UCupvZG-5ko_eiXAupbDfxWw"]   # drop a default entry by id

[[channel]]
outlet = "CNA"
id = "UC83jt4dlz1Gjl58fzQrrKZg"
names = ["CNA"]
```

## Blocks

If YouTube serves a bot check, a sign-in wall, a cookie or PO-token demand, or HTTP 429,
news-clips retries once, plainly, 8 s later, and then stops with exit 1 and `"blocked"` in
the JSON. It does not spoof headers, rotate user agents, use proxies or read browser cookies,
and it should not be changed to. An age-restricted or private video is skipped as a
per-video problem, not treated as a block.

## Limitations

- **Speaker identity is inferred, not verified.** There is no voice identification. The
  safeguards are the allowlist, the speaker's name in the title or description, the
  attribution heuristics and the `claude -p` judge. In the first live test, before the
  heuristics and judge existed, a CNN anchor reading Matthew Prince's X post verbatim scored
  1.0 and was returned as a clip. The heuristics now reject that video ("preceded by
  'warning'"). A reporter who reads a quote with no cue words nearby, and whom the judge
  misreads, would still get through.
- **Without the claude CLI** (or with `--no-judge`, or when the judge errors) only the text
  heuristics run, and the result says `"speaker_check": "heuristic"`.
- **Translated quotes do not match.** If the person spoke Hebrew and the article quotes them
  in English, the words in the audio are not the words of the quote. Pass the original
  language text and `--lang`.
- **Numbers are not normalised.** "26" in the quote and "twenty-six" in the transcript are
  different words, so a quote dense with numbers may score below 0.85.
- **Only YouTube.** News-site video players and X videos are not searched. A quote posted
  only as text (Matthew Prince's was) is honestly "not found" unless a broadcaster plays a
  recording of the person saying it.
- **YouTube search is not stable**: the same query returns different hits minutes apart, so
  results vary between runs.
- **B-roll is not checked for talking heads or lower thirds**; it only skips the first 10 s
  and frozen or black cuts. The relevance score is word overlap with the title, so a video
  on the same topic from before the event (e.g. a pre-election piece for an election result)
  can be picked.
- **Long videos cost time**: every candidate is transcribed in full. A 30-minute C-SPAN
  briefing takes about 33 s on the GPU and about 3 minutes on CPU.
- **yt-dlp must be recent.** YouTube changes break old versions; `doctor` warns when yours is
  over 60 days old.
- The judge call runs while the GPU lock is held, adding about 10-20 s to the lock time per
  matched candidate.
