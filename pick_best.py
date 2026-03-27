"""
Multi-stage photo selection pipeline.
Stage 1: Tiny thumbnails → group into scenes (flash)
Stage 2: Higher-res per scene → pick best (flash + pro)
"""

import os
import sys
import json
import time
import uuid
import argparse
import tempfile
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff'}

SAFETY_OFF = [
    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
]

PICK_PROMPT = """These photos are all from one scene: "%s"
They are labeled with their original filenames.

You are an expert photography curator. Evaluate EVERY photo across all of these criteria:

1. EXPOSURE & DYNAMIC RANGE
   - Are highlights preserved (not blown out)? Are shadows readable (not crushed)?
   - Is the tonal balance appropriate for the mood?

2. COLOR
   - Color palette harmony and cohesion
   - White balance accuracy (no unwanted color casts)
   - Saturation — natural or stylistically intentional?
   - Does the color grading enhance the mood?

3. COMPOSITION & FRAMING
   - Rule of thirds, leading lines, symmetry, diagonals
   - Use of negative space and visual breathing room
   - Layering and depth (foreground/midground/background)
   - Is the subject clearly defined? Is anything awkwardly cropped?

4. FOCUS & SHARPNESS
   - Is the intended subject tack-sharp?
   - Depth of field choice — does it serve the image?
   - Any unintentional motion blur or camera shake?

5. LIGHTING
   - Quality of light: hard, soft, diffused, directional?
   - Catchlights in eyes (for portraits)?
   - Light-shadow interplay and contrast
   - Golden hour / blue hour / dramatic lighting?

6. EMOTION & STORYTELLING
   - Facial expressions, body language, gestures
   - Does the image capture a decisive moment?
   - Mood and narrative — does the photo tell a story or evoke feeling?

7. AESTHETICS & STYLE
   - Visual coherence and artistic intent
   - Uniqueness — does this photo stand out from similar shots?
   - Does it feel polished or accidental?

8. TECHNICAL QUALITY
   - Noise level (especially in shadows)
   - Lens distortion, chromatic aberration, vignetting
   - Overall image clarity and detail

9. BACKGROUND & CONTEXT
   - Is the background clean or distracting?
   - Bokeh quality (for shallow DOF shots)
   - Does the environment add to or detract from the subject?

Be very selective — only keep photos that are genuinely strong across multiple criteria.
For each pick, give a score from 1-10 and mention which criteria stood out.

Return ONLY valid JSON (no markdown, no backticks):
{
  "scene": "%s",
  "picks": [
    {"file": "IMG_001.JPG", "score": 9, "reason": "brief reason highlighting strongest aspects"}
  ],
  "rejected_count": 5
}"""


def load_api_key():
    if os.getenv("GOOGLE_API_KEY"):
        return os.getenv("GOOGLE_API_KEY")
    env_path = Path.home() / "Desktop" / "4diac" / "exploration" / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        return os.getenv("GOOGLE_API_KEY")
    return None


def make_thumbnail(src, tmp_dir, size):
    img = Image.open(src)
    img.thumbnail((size, size), Image.LANCZOS)
    out = Path(tmp_dir) / f"{uuid.uuid4().hex[:12]}.jpg"
    img.convert("RGB").save(out, "JPEG", quality=80)
    return out


def send(client, model, parts):
    config = types.GenerateContentConfig(safety_settings=SAFETY_OFF)
    return client.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=parts)],
        config=config,
    )


def parse_json_response(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


SCENE_BATCH_PROMPT = """Look at all these photos. They are labeled with their filenames.
Group them into scenes/clusters based on location, setting, subject, lighting, and time.
For each scene give it a short descriptive name.

Return ONLY valid JSON (no markdown, no backticks) in this exact format:
{
  "scenes": [
    {
      "name": "Scene description",
      "files": ["IMG_001.JPG", "IMG_002.JPG"]
    }
  ]
}

Every single photo must appear in exactly one scene. Do not skip any photos."""

SCENE_MERGE_PROMPT = """Below are scene groupings from multiple batches of photos from the same shoot.
Many scenes across batches are actually the same scene — merge them by matching similar scene names/descriptions.

%s

Merge scenes that clearly belong together. Keep distinct scenes separate.
Return ONLY valid JSON (no markdown, no backticks):
{
  "scenes": [
    {
      "name": "Merged scene description",
      "files": ["IMG_001.JPG", "IMG_002.JPG"]
    }
  ]
}"""


def stage1_scenes(client, model, image_paths, tmp_dir):
    """Send photos in batches, get scene groupings, then merge."""
    BATCH_SIZE = 100

    print(f"\n{'='*60}")
    print(f"STAGE 1: Grouping {len(image_paths)} photos into scenes")
    print(f"Model: {model} | Thumbnail: 128px | Batch: {BATCH_SIZE}")
    print(f"{'='*60}\n")

    total = len(image_paths)
    num_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    batch_results = []

    for batch_idx in range(num_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)
        batch = image_paths[start:end]

        print(f"  Batch {batch_idx + 1}/{num_batches}: photos {start + 1}-{end}")

        parts = []
        for fp in batch:
            thumb = make_thumbnail(fp, tmp_dir, 128)
            data = thumb.read_bytes()
            parts.append(types.Part.from_text(text=f"[{fp.name}]"))
            parts.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))

        parts.append(types.Part.from_text(text=SCENE_BATCH_PROMPT))

        print(f"  Sending {len(batch)} photos to {model}...")
        t0 = time.time()
        response = send(client, model, parts)
        elapsed = time.time() - t0
        print(f"  Response in {elapsed:.1f}s")

        if not response.text:
            print(f"  ERROR: No response for batch {batch_idx + 1}")
            if response.candidates:
                c = response.candidates[0]
                print(f"  Finish reason: {getattr(c, 'finish_reason', None)}")
            else:
                print(f"  Feedback: {getattr(response, 'prompt_feedback', None)}")
            continue

        batch_scenes = parse_json_response(response.text)
        print(f"  Found {len(batch_scenes['scenes'])} scenes in batch")
        for s in batch_scenes['scenes']:
            print(f"    - {s['name']}: {len(s['files'])} photos")
        batch_results.append(batch_scenes)

        if batch_idx < num_batches - 1:
            time.sleep(2)

    if not batch_results:
        print("  ERROR: No batches returned results")
        return None

    # If only 1 batch, no merge needed
    if len(batch_results) == 1:
        scenes = batch_results[0]
    else:
        # Merge scenes across batches
        print(f"\n  Merging scenes from {len(batch_results)} batches...")
        batch_summaries = []
        for i, br in enumerate(batch_results):
            lines = [f"Batch {i + 1}:"]
            for s in br['scenes']:
                lines.append(f"  - \"{s['name']}\": {', '.join(s['files'])}")
            batch_summaries.append("\n".join(lines))

        merge_text = "\n\n".join(batch_summaries)
        merge_prompt = SCENE_MERGE_PROMPT % merge_text

        parts = [types.Part.from_text(text=merge_prompt)]
        t0 = time.time()
        response = send(client, model, parts)
        elapsed = time.time() - t0
        print(f"  Merge response in {elapsed:.1f}s")

        if not response.text:
            print("  ERROR: Merge failed, using unmerged scenes")
            # Fallback: concat all batch scenes
            scenes = {"scenes": []}
            for br in batch_results:
                scenes["scenes"].extend(br["scenes"])
        else:
            scenes = parse_json_response(response.text)

    print(f"\n  Final: {len(scenes['scenes'])} scenes:")
    for s in scenes['scenes']:
        print(f"    - {s['name']}: {len(s['files'])} photos")

    # Verify all photos accounted for
    all_files = set(fp.name for fp in image_paths)
    scene_files = set()
    for s in scenes['scenes']:
        scene_files.update(s['files'])
    missing = all_files - scene_files
    if missing:
        print(f"\n  Warning: {len(missing)} photos not assigned to any scene")

    return scenes


def stage2_pick_best(client, model, scenes, image_paths, tmp_dir, thumb_size=768):
    """For each scene, send higher-res images and pick best."""
    print(f"\n{'='*60}")
    print(f"STAGE 2: Selecting best photos per scene")
    print(f"Model: {model} | Thumbnail: {thumb_size}px")
    print(f"{'='*60}")

    # Build lookup: filename -> path
    path_map = {fp.name: fp for fp in image_paths}

    all_picks = []

    for scene in scenes['scenes']:
        scene_name = scene['name']
        scene_files = scene['files']
        # Resolve paths, skip missing
        scene_paths = [path_map[f] for f in scene_files if f in path_map]

        if not scene_paths:
            print(f"\n  Skipping '{scene_name}' — no valid files")
            continue

        print(f"\n  Scene: {scene_name} ({len(scene_paths)} photos)")

        parts = []
        for fp in scene_paths:
            thumb = make_thumbnail(fp, tmp_dir, thumb_size)
            data = thumb.read_bytes()
            parts.append(types.Part.from_text(text=f"[{fp.name}]"))
            parts.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))

        prompt = PICK_PROMPT % (scene_name, scene_name)
        parts.append(types.Part.from_text(text=prompt))

        estimated = len(scene_paths) * TOKENS_PER_SCENE_IMAGE(thumb_size)
        print(f"  ~{estimated:,} tokens | Sending to {model}...")

        t0 = time.time()
        response = send(client, model, parts)
        elapsed = time.time() - t0
        print(f"  Response in {elapsed:.1f}s")

        if not response.text:
            print(f"  ERROR: No response for this scene")
            continue

        result = parse_json_response(response.text)
        picks = result.get('picks', [])
        picks.sort(key=lambda p: p.get('score', 0), reverse=True)
        rejected = result.get('rejected_count', len(scene_paths) - len(picks))

        print(f"  Picked {len(picks)}/{len(scene_paths)} (rejected {rejected})")
        for p in picks:
            score = p.get('score', '?')
            print(f"    [{score}/10] {p['file']}: {p['reason']}")

        all_picks.append({
            "scene": scene_name,
            "total": len(scene_paths),
            "picks": picks,
        })

        # small delay between scenes to avoid rate limits
        time.sleep(2)

    return all_picks


def TOKENS_PER_SCENE_IMAGE(size):
    return 258 if size <= 768 else 1290


def run_pipeline(folder, output_dir):
    api_key = load_api_key()
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not found")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    folder = Path(folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        f for f in folder.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"Found {len(image_paths)} images in {folder}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Stage 1: Scene grouping with flash
        scenes = stage1_scenes(client, "gemini-2.5-flash", image_paths, tmp_dir)
        if not scenes:
            print("Failed to get scenes. Exiting.")
            return

        scenes_file = output_dir / "scenes.json"
        with open(scenes_file, "w") as f:
            json.dump(scenes, f, indent=2, ensure_ascii=False)
        print(f"\n  Scenes saved to {scenes_file}")

        # Stage 2: Pick best with flash
        print(f"\n{'#'*60}")
        print(f"# FLASH MODEL SELECTION")
        print(f"{'#'*60}")
        flash_picks = stage2_pick_best(client, "gemini-2.5-flash", scenes, image_paths, tmp_dir)

        flash_file = output_dir / "picks_flash.json"
        with open(flash_file, "w") as f:
            json.dump(flash_picks, f, indent=2, ensure_ascii=False)
        print(f"\n  Flash picks saved to {flash_file}")

        # Stage 2: Pick best with pro
        print(f"\n{'#'*60}")
        print(f"# PRO MODEL SELECTION")
        print(f"{'#'*60}")
        pro_picks = stage2_pick_best(client, "gemini-2.5-pro", scenes, image_paths, tmp_dir)

        pro_file = output_dir / "picks_pro.json"
        with open(pro_file, "w") as f:
            json.dump(pro_picks, f, indent=2, ensure_ascii=False)
        print(f"\n  Pro picks saved to {pro_file}")

    # Compare results
    print(f"\n{'='*60}")
    print(f"COMPARISON: Flash vs Pro")
    print(f"{'='*60}\n")

    flash_all = set()
    pro_all = set()
    for sp in flash_picks:
        for p in sp['picks']:
            flash_all.add(p['file'])
    for sp in pro_picks:
        for p in sp['picks']:
            pro_all.add(p['file'])

    both = flash_all & pro_all
    flash_only = flash_all - pro_all
    pro_only = pro_all - flash_all

    print(f"  Flash picked: {len(flash_all)} photos")
    print(f"  Pro picked:   {len(pro_all)} photos")
    print(f"  Both agree:   {len(both)} photos")
    print(f"  Flash only:   {len(flash_only)}")
    print(f"  Pro only:     {len(pro_only)}")

    if both:
        print(f"\n  Agreed picks ({len(both)}):")
        for f in sorted(both):
            print(f"    {f}")

    if flash_only:
        print(f"\n  Flash only ({len(flash_only)}):")
        for f in sorted(flash_only):
            print(f"    {f}")

    if pro_only:
        print(f"\n  Pro only ({len(pro_only)}):")
        for f in sorted(pro_only):
            print(f"    {f}")

    comparison = {
        "flash_total": len(flash_all),
        "pro_total": len(pro_all),
        "agreement": len(both),
        "agreement_pct": round(len(both) / max(len(flash_all | pro_all), 1) * 100, 1),
        "both": sorted(both),
        "flash_only": sorted(flash_only),
        "pro_only": sorted(pro_only),
    }
    comp_file = output_dir / "comparison.json"
    with open(comp_file, "w") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"\n  Comparison saved to {comp_file}")
    print(f"\n  All results in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-stage photo selection pipeline")
    parser.add_argument("folder", help="Folder with photos")
    parser.add_argument("--output", "-o", default=None, help="Output directory (default: <folder>/results)")
    args = parser.parse_args()

    output = args.output or str(Path(args.folder) / "results")
    run_pipeline(args.folder, output)
