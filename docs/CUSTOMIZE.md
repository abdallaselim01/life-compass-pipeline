# Make it yours

This pipeline is a template: the structure (download, listen, extract with a verbatim guard, store, deliver) stays, and
you adapt what it listens for and how it delivers.

| What | Where |
|---|---|
| Who is speaking, the language or dialect, what counts as a principle | `prompts/transcribe_prompt.txt`, `prompts/extract_prompt.txt` |
| Captions for stand-alone images | `prompts/standalone_image_caption_prompt.txt` and the other files in `prompts/` |
| Quiet hours, how often principles resurface, time limits, retries | `config.toml` |
| Model family and fallbacks | `config.toml` (`[models]`) |
| Delivery target and keys | `.env` (copy `.env.example`) |
| Scheduled task times | `windows_config/` and `python scripts/install_tasks.py` |

Out of the box the speech is Arabic: the prompts and the test data assume it. For another language, rewrite the prompts;
no code change is required. The prompts tell the model to write `[غير واضح]` ("unclear") for speech it cannot make out;
to use your own marker (for example `[unclear]`), write it in the prompts and set the same text in `config.toml`
`[language] unclear_marker`, because the code looks for it. The spelling folding in `src/lifecompass/arabic.py` only affects Arabic letters; add rules there if your
language needs its own, and test with one real video.

Changing a prompt or a model setting changes that stage's fingerprint, so affected videos are processed again by design.
