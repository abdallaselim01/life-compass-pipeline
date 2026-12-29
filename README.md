# Life Compass Pipeline

[![tests](https://github.com/abdallaselim01/life-compass-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/abdallaselim01/life-compass-pipeline/actions/workflows/tests.yml)

Turns the YouTube videos of a speaker into **principles**: verbatim passages in which the speaker states an idea, a directive, advice or a warning. The principles are stored in a local database and delivered to you on Telegram in two separate ways:

1. **Immediately**: right after a video is processed, one message with all the principles extracted from it, under its title.
2. **Randomly, all day long**: single principles drawn from the whole accumulated archive at unpredictable times, so the ideas keep surrounding you instead of becoming a scheduled event you wait for.

It is a **template you adapt**. Out of the box it handles Arabic speech (the prompts, the verbatim guard and the test data deal with Arabic text on purpose); everything else is in English. To point it at your own speaker, language or schedule, start with [docs/CUSTOMIZE.md](docs/CUSTOMIZE.md).

## Highlights

- **One click**: a bookmarklet sends a video to a local listener, and its principles arrive on Telegram.
- **Verbatim by construction**: a passage is kept only if code finds it in the transcript.
- **Ideas that come back**: single principles from the whole archive arrive at unpredictable times.
- **Survives failures**: busy models, quota limits and timeouts go to a retry queue; several API keys rotate.
- **Looks after itself**: libraries are updated only after they pass checks, and a live status page shows what is happening.

## How it works

```mermaid
flowchart LR
    V["YouTube video<br/>bookmarklet"] --> L["Local listener<br/>port 8935"]
    L --> A["audio.py<br/>one whole audio file"]
    A --> T["transcriber.py (listen)<br/>a model writes what was said"]
    T --> E["principle_extractor.py (extract)<br/>a model picks the principles"]
    E --> G{"Verbatim guard<br/>(code)"}
    G -- "passage found in transcript" --> S[("store.py<br/>SQLite")]
    G -- "rejected" --> X["dropped and logged"]
    S --> N["enrichment.py<br/>match and caption images"]
    N --> P["publisher.py"]
    S --> P
    P --> TG(["Telegram"])
    S --> R["resurface.py<br/>hourly task, random old principles"]
    R --> P
    T -. "failure: 503, quota, timeout" .-> Q[("retry queue")]
    E -. "failure" .-> Q
    Q -. "retry_pending.py every 5 min" .-> T
    F["stage fingerprints<br/>prompt + API settings"] -. "a change redoes the stage and every later one" .-> T
```

Design rule: whatever an AI model is more competent at stays with the model (what an idea is, where it starts and ends); whatever code is more competent at stays with code (downloading, storing, checking that a passage really is verbatim, fingerprints, time limits, retries). Code never judges meaning.

More detail: [docs/architecture.md](docs/architecture.md).

## Status page and maintenance

![Status page with made-up sample data](docs/screenshots/status.png)

- The listener serves a live status page at `/status` (JSON at `/status.json`): the video in progress, the reason for any retry, quota per Gemini key, background tasks and recent results.
- Several Gemini keys can be set (`GEMINI_API_KEY`, `GEMINI_API_KEY_BACKUP`, `GEMINI_API_KEY_3` and up); when one runs out of quota the next is used.
- `domain_review.py` reviews the domain names the model created and merges or renames a limited number at a time.
- The health check also reports a scheduled task whose last run failed.

## Project layout

```
life-compass-pipeline/
├── .env                      # your real secrets: copy .env.example (not tracked by git)
├── config.toml               # every tunable number, with safe defaults (no model names in it except the chain family)
├── data/                     # the database, audio, model health and cache files (not tracked)
├── logs/                     # a detailed log of every run (not tracked)
├── backups/                  # backups taken before changes and before reprocessing (not tracked)
├── docs/                     # architecture, setup and configuration
├── prompts/                  # the prompts and the request texts (all part of the stage fingerprints)
├── src/lifecompass/          # the code
├── scripts/                  # entry points: scheduled tasks, maintenance, diagnostics
├── tests/                    # tests that need no network
├── windows_config/           # saved Task Scheduler tasks and notes
├── vendor/                   # the yt-dlp copy the system keeps up to date by itself (not tracked)
├── start_listener.bat        # start the listener in a visible window (debugging)
└── start_listener_silent.vbs # the real, silent start (what the watchdog runs)
```

## Self-maintenance and safety

- Libraries update themselves safely: a new set is built in `vendor_deps/`, tried with offline and small live checks, and switched on only if it passes (`deps_update.py`, `deps_smoke.py`); yt-dlp updates itself in `vendor/`.
- Files are moved to the Recycle Bin or to `backups/`, not deleted.
- The listener binds to `127.0.0.1` and rejects cross-site requests; keys live only in `.env`.

## Quick start

1. Python 3.11+ and `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and fill in the Gemini key and the Telegram bot token and chat id.
3. Start the listener (`start_listener.bat`) and register the scheduled tasks (`python scripts\install_tasks.py`).
4. Save the bookmarklet from [docs/setup.md](docs/setup.md) and press it on a video page.

Full instructions: [docs/setup.md](docs/setup.md). Configuration, models, self-maintenance and diagnostics: [docs/configuration.md](docs/configuration.md).

## Tests

```
python -m pytest tests -q -p no:cacheprovider
```

The tests need no network and no ffmpeg. Read-only checks of a live database: `python scripts/verify_principles_literal.py` and `python scripts/audit_db.py`.

## Security and privacy

- Secrets (Gemini keys, the Telegram token and chat id) live only in `.env`, which git ignores.
- The listener binds to this machine only and refuses a foreign Host, Origin or Referer (`listener.py`).
- The database, logs and backups stay in the project folder and are not tracked. Audio and images are sent to Google's Gemini API to be processed, and the results are sent to your Telegram chat.
- `.venv` is pinned to one Python patch release and moves only after the tests and live calls pass on the newer one.

## Known limits

- It must run on your own machine (a residential IP): YouTube blocks scraping from datacenter addresses.
- A video that was already processed (recorded in `processed_videos`) is skipped at once, with no yt-dlp or Gemini call.
- The availability of free Gemini models changes over time. The model chain is discovered by asking Google (see the configuration document); `scripts/list_models.py --probe` tries each model with one real call (it spends real quota).
- The free Gemini tier allows roughly 20 requests per day per model. One video costs about: listen (1) + extract (1) + match (1 if there are images) + one caption per unmatched image.

## License

MIT, see [LICENSE](LICENSE).
