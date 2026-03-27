# GeminiTools

Collection of tools for working with Google's Gemini API — multimodal prompting and AI-powered photo curation.

## Tools

### `gemini_tool.py` — Interactive multimodal CLI

Send text, images, video, or audio to Gemini from the terminal. Supports:

- Drag & drop files (images, video, audio)
- Folder input with auto-batching (resizes images, estimates tokens)
- Automatic filename sanitization to avoid content filter blocks
- Audio extraction fallback when video uploads get blocked
- Safety filter toggle

```bash
python gemini_tool.py                          # default: gemini-2.5-flash
python gemini_tool.py --model gemini-2.5-pro   # use pro model
python gemini_tool.py --safe                   # keep safety filters on
```

### `pick_best.py` — AI photo curation pipeline

Two-stage pipeline that selects the best photos from a shoot:

1. **Stage 1** — Gemini Flash groups photos into scenes using tiny thumbnails
2. **Stage 2** — Both Flash and Pro independently score each scene's photos on 9 criteria (exposure, composition, focus, emotion, etc.)
3. **Compare** — outputs agreement between Flash and Pro picks

```bash
python pick_best.py ~/Photos/wedding
python pick_best.py ~/Photos/wedding --output ~/results
```

Outputs `scenes.json`, `picks_flash.json`, `picks_pro.json`, and `comparison.json`.

### `run_pro.py` — Re-run Pro picks from existing scenes

Runs just the Pro model selection stage using a previously generated `scenes.json`. Useful when Stage 1 is already done and you only want to re-run the Pro evaluation.

```bash
python run_pro.py Photos
```

## Setup

```bash
pip install -r requirements.txt
```

Set your API key via environment variable:

```bash
export GOOGLE_API_KEY="your-key-here"
```

## Requirements

- Python 3.10+
- `google-genai`
- `python-dotenv`
- `Pillow` (for image resizing)
- `ffmpeg` (optional, for video audio extraction)
