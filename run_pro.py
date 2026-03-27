"""
Stage 2 Pro — run picks with gemini-2.5-pro using existing scenes.json.
Then compare with flash picks.

Usage:
    python run_pro.py Photos
"""

import json, time, uuid, tempfile, os, sys, shutil
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

BLOCKED = {'7U1A6117.JPG', '7U1A7097.JPG', '7U1A6673.JPG', '7U1A6717.JPG'}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff'}
MODEL = 'gemini-2.5-pro'

SAFETY_OFF = [
    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
]

# Load PICK_PROMPT from pick_best.py
_src = open(Path(__file__).parent / 'pick_best.py').read()
_i1 = _src.index('PICK_PROMPT = """') + len('PICK_PROMPT = """')
_i2 = _src.index('"""', _i1)
PICK_PROMPT = _src[_i1:_i2]


def bar(current, total, width=30, label=""):
    pct = current / max(total, 1)
    filled = int(width * pct)
    b = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"\r  [{b}] {current}/{total} {pct*100:.0f}% {label}")
    sys.stdout.flush()
    if current == total:
        print()


def load_api_key():
    if os.getenv("GOOGLE_API_KEY"):
        return os.getenv("GOOGLE_API_KEY")
    env_path = Path.home() / "Desktop" / "4diac" / "exploration" / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        return os.getenv("GOOGLE_API_KEY")
    return None


def make_thumb(src, tmp_dir):
    img = Image.open(src)
    img.thumbnail((768, 768), Image.LANCZOS)
    out = Path(tmp_dir) / f"{uuid.uuid4().hex[:12]}.jpg"
    img.convert("RGB").save(out, "JPEG", quality=80)
    return out


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Photos")
    results_dir = folder / "results"

    scenes_file = results_dir / "scenes.json"
    if not scenes_file.exists():
        print(f"ERROR: {scenes_file} not found. Run Stage 1 first.")
        sys.exit(1)

    api_key = load_api_key()
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not found")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    with open(scenes_file) as f:
        scenes = json.load(f)

    path_map = {fp.name: fp for fp in folder.iterdir() if fp.suffix.lower() in IMAGE_EXT}

    # Count total work units (sub-batches of 50)
    work_units = []
    for scene in scenes['scenes']:
        if 'Blocked' in scene['name']:
            continue
        files = [f for f in scene['files'] if f not in BLOCKED and f in path_map]
        if not files:
            continue
        for i in range(0, len(files), 50):
            batch = files[i:i+50]
            work_units.append((scene['name'], batch))

    total_units = len(work_units)
    total_photos = sum(len(b) for _, b in work_units)
    print(f"\n  Pro Picks — {MODEL}")
    print(f"  {total_photos} photos across {len(scenes['scenes'])} scenes ({total_units} batches)\n")

    all_picks = {}
    done = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for scene_name, batch_files in work_units:
            batch_paths = [path_map[f] for f in batch_files]

            bar(done, total_units, label=f"{scene_name[:40]}...")

            parts = []
            for fp in batch_paths:
                thumb = make_thumb(fp, tmp_dir)
                parts.append(types.Part.from_text(text=f"[{fp.name}]"))
                parts.append(types.Part.from_bytes(data=thumb.read_bytes(), mime_type="image/jpeg"))

            prompt = PICK_PROMPT % (scene_name, scene_name)
            parts.append(types.Part.from_text(text=prompt))

            config = types.GenerateContentConfig(safety_settings=SAFETY_OFF)
            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=[types.Content(role="user", parts=parts)],
                    config=config,
                )

                if resp.text:
                    text = resp.text.strip()
                    if text.startswith("```"):
                        lines = text.split("\n")
                        lines = [l for l in lines if not l.strip().startswith("```")]
                        text = "\n".join(lines)
                    result = json.loads(text)
                    picks = result.get('picks', [])

                    if scene_name not in all_picks:
                        all_picks[scene_name] = {"scene": scene_name, "total": 0, "picks": []}
                    all_picks[scene_name]["total"] += len(batch_files)
                    all_picks[scene_name]["picks"].extend(picks)
            except Exception as e:
                print(f"\n  Error on {scene_name}: {e}")

            done += 1
            time.sleep(3)

    bar(total_units, total_units, label="Done!")

    # Sort picks and save
    pro_picks = list(all_picks.values())
    for s in pro_picks:
        s['picks'].sort(key=lambda p: p.get('score', 0), reverse=True)

    pro_file = results_dir / "picks_pro.json"
    with open(pro_file, "w") as f:
        json.dump(pro_picks, f, indent=2, ensure_ascii=False)

    total_picked = sum(len(s['picks']) for s in pro_picks)
    total_all = sum(s['total'] for s in pro_picks)

    print(f"\n  Pro: {total_picked}/{total_all} picked")
    for s in pro_picks:
        print(f"    {s['scene']}: {len(s['picks'])}/{s['total']}")
    print(f"\n  Saved to {pro_file}")

    # Compare with flash
    flash_file = results_dir / "picks_flash.json"
    if flash_file.exists():
        with open(flash_file) as f:
            flash_picks = json.load(f)

        flash_set = {p['file'] for s in flash_picks for p in s['picks']}
        pro_set = {p['file'] for s in pro_picks for p in s['picks']}

        both = flash_set & pro_set
        flash_only = flash_set - pro_set
        pro_only = pro_set - flash_set

        print(f"\n  {'='*50}")
        print(f"  COMPARISON: Flash vs Pro")
        print(f"  {'='*50}")
        print(f"  Flash:  {len(flash_set)} picks")
        print(f"  Pro:    {len(pro_set)} picks")
        print(f"  Agree:  {len(both)} ({round(len(both)/max(len(flash_set|pro_set),1)*100)}%)")
        print(f"  Flash only: {len(flash_only)}")
        print(f"  Pro only:   {len(pro_only)}")

        comparison = {
            "flash_total": len(flash_set),
            "pro_total": len(pro_set),
            "agreement": len(both),
            "agreement_pct": round(len(both) / max(len(flash_set | pro_set), 1) * 100, 1),
            "both": sorted(both),
            "flash_only": sorted(flash_only),
            "pro_only": sorted(pro_only),
        }
        comp_file = results_dir / "comparison.json"
        with open(comp_file, "w") as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)
        print(f"\n  Saved comparison to {comp_file}")

    print()


if __name__ == "__main__":
    main()
