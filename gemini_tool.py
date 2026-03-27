"""
Interactive multimodal Gemini tool.
Send text, images, video, or audio to Gemini with a custom prompt.
Automatically sanitizes filenames to avoid PROHIBITED_CONTENT blocks.
Extracts audio from video files as fallback if video upload gets blocked.
Supports folder input — auto-resizes images for batch processing.
"""

import os
import sys
import time
import shlex
import shutil
import uuid
import mimetypes
import subprocess
import tempfile
import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

UPLOAD_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.mov', '.avi',
                     '.mp3', '.wav', '.m4a', '.ogg', '.flac', '.aac'}
VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.mov', '.avi'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff'}

TOKENS_PER_IMAGE_SMALL = 258      # ≤768px on one side
TOKENS_PER_IMAGE_LARGE = 1290     # >768px, tiled
THUMBNAIL_SIZE = 768              # resize long side to this
MAX_TOKENS_PER_REQUEST = 900_000  # leave room for prompt + response

SAFETY_OFF = [
    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
]


def load_api_key():
    if os.getenv("GOOGLE_API_KEY"):
        return os.getenv("GOOGLE_API_KEY")
    env_path = Path.home() / "Desktop" / "4diac" / "exploration" / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        return os.getenv("GOOGLE_API_KEY")
    return None


def sanitize_file(file_path, tmp_dir):
    """Copy file with a neutral UUID-based name to avoid content filter triggers."""
    ext = file_path.suffix.lower()
    safe_name = f"{uuid.uuid4().hex[:12]}{ext}"
    safe_path = Path(tmp_dir) / safe_name
    shutil.copy2(file_path, safe_path)
    return safe_path


def resize_image(src_path, tmp_dir, max_size=THUMBNAIL_SIZE):
    """Resize image so the long side is max_size. Returns path to resized jpg."""
    from PIL import Image
    img = Image.open(src_path)
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    out_name = f"{uuid.uuid4().hex[:12]}.jpg"
    out_path = Path(tmp_dir) / out_name
    img = img.convert("RGB")
    img.save(out_path, "JPEG", quality=85)
    return out_path


def extract_audio(video_path, tmp_dir):
    """Extract audio from video using ffmpeg, returns path to mp3."""
    out = Path(tmp_dir) / f"{uuid.uuid4().hex[:12]}.mp3"
    result = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(out), "-y"],
        capture_output=True, timeout=120
    )
    if result.returncode != 0 or not out.exists():
        return None
    return out


def upload_and_wait(client, file_path):
    print(f"  Uploading {file_path.name}...")
    uploaded = client.files.upload(file=str(file_path))
    while uploaded.state.name == "PROCESSING":
        time.sleep(3)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name == "FAILED":
        raise RuntimeError(f"Processing failed for {file_path.name}")
    print(f"  Ready.")
    return uploaded


def send_request(client, model, parts, safety_settings):
    config = types.GenerateContentConfig(safety_settings=safety_settings) if safety_settings else None
    return client.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=parts)],
        config=config,
    )


def is_blocked(response):
    if response.text:
        return False
    if not response.candidates:
        fb = getattr(response, 'prompt_feedback', None)
        if fb and "PROHIBITED" in str(fb):
            return True
    if response.candidates:
        c = response.candidates[0]
        reason = getattr(c, 'finish_reason', None)
        if reason and "PROHIBITED" in str(reason):
            return True
    return False


def print_response(response):
    if response.text:
        print(response.text)
        return True
    if response.candidates:
        c = response.candidates[0]
        reason = getattr(c, 'finish_reason', None)
        print(f"  No text returned. Finish reason: {reason}")
        sr = getattr(c, 'safety_ratings', None)
        if sr:
            for r in sr:
                print(f"    {r.category}: {r.probability}")
    else:
        feedback = getattr(response, 'prompt_feedback', None)
        print(f"  No candidates returned. Prompt feedback: {feedback}")
    return False


def expand_paths(file_paths):
    """If any path is a directory, expand it to image files inside."""
    expanded = []
    for fp in file_paths:
        if fp.is_dir():
            imgs = sorted(
                f for f in fp.iterdir()
                if f.suffix.lower() in IMAGE_EXTENSIONS
            )
            print(f"  Folder: {fp.name} — {len(imgs)} images found")
            expanded.extend(imgs)
        else:
            expanded.append(fp)
    return expanded


def batch_folder_images(client, model, image_paths, prompt, safety_settings, tmp_dir):
    """Process a large set of images in batches, collect results across batches."""
    batch_size = MAX_TOKENS_PER_REQUEST // TOKENS_PER_IMAGE_SMALL  # ~3488 images per batch at 258 tok
    # but practical limit is also about API payload size, so cap at 200 images per batch
    batch_size = min(batch_size, 200)

    total = len(image_paths)
    all_results = []

    # Build filename mapping: index -> original name
    name_map = {i: fp.name for i, fp in enumerate(image_paths)}

    for batch_start in range(0, total, batch_size):
        batch = image_paths[batch_start:batch_start + batch_size]
        batch_end = batch_start + len(batch)
        print(f"\n  Batch {batch_start + 1}-{batch_end} of {total}")
        print(f"  Resizing {len(batch)} images to {THUMBNAIL_SIZE}px...")

        parts = []
        for i, fp in enumerate(batch):
            idx = batch_start + i
            resized = resize_image(fp, tmp_dir)
            data = resized.read_bytes()
            # label each image with its original filename
            parts.append(types.Part.from_text(text=f"[Image {idx}: {fp.name}]"))
            parts.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))

        batch_prompt = prompt
        if total > batch_size:
            batch_prompt += f"\n\nThis is batch {batch_start // batch_size + 1} of {(total + batch_size - 1) // batch_size}. Images are labeled with their original filenames. Always reference images by their EXACT original filename."

        parts.append(types.Part.from_text(text=batch_prompt))

        print(f"  Sending {len(batch)} images to {model}...")
        response = send_request(client, model, parts, safety_settings)

        print(f"\n--- Batch {batch_start + 1}-{batch_end} Response ---")
        if print_response(response):
            all_results.append(response.text)
        print()

    # If multiple batches, do a final aggregation
    if len(all_results) > 1:
        print("  Aggregating results across batches...")
        agg_parts = [
            types.Part.from_text(text=(
                f"Here are the results from {len(all_results)} batches of photo evaluation. "
                f"Combine them into a single final selection. Keep the original filenames.\n\n"
                + "\n\n---\n\n".join(f"Batch {i+1}:\n{r}" for i, r in enumerate(all_results))
                + f"\n\nOriginal request: {prompt}"
            ))
        ]
        response = send_request(client, model, agg_parts, safety_settings)
        print(f"\n--- Final Aggregated Response ---")
        print_response(response)
        print()


def build_and_send(client, model, file_paths, prompt, safety_settings, tmp_dir):
    """Build parts, send request. If blocked, retry with audio extraction for videos."""
    parts = []
    uploaded_files = []
    original_video_paths = []

    for fp in file_paths:
        ext = fp.suffix.lower()
        safe_fp = sanitize_file(fp, tmp_dir)
        mime = mimetypes.guess_type(str(safe_fp))[0] or "application/octet-stream"

        if ext in UPLOAD_EXTENSIONS:
            uploaded = upload_and_wait(client, safe_fp)
            uploaded_files.append(uploaded)
            parts.append(types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type))
            if ext in VIDEO_EXTENSIONS:
                original_video_paths.append((len(parts) - 1, fp))
        else:
            data = safe_fp.read_bytes()
            parts.append(types.Part.from_bytes(data=data, mime_type=mime))

    parts.append(types.Part.from_text(text=prompt))

    print(f"  Sending to {model}...")
    response = send_request(client, model, parts, safety_settings)

    if is_blocked(response) and original_video_paths:
        print("  Blocked. Retrying with extracted audio...")
        for f in uploaded_files:
            try: client.files.delete(name=f.name)
            except: pass

        parts = []
        uploaded_files = []
        for fp in file_paths:
            ext = fp.suffix.lower()
            if ext in VIDEO_EXTENSIONS:
                audio_path = extract_audio(fp, tmp_dir)
                if audio_path:
                    uploaded = upload_and_wait(client, audio_path)
                    uploaded_files.append(uploaded)
                    parts.append(types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type))
                else:
                    print(f"  Warning: couldn't extract audio from {fp.name}")
            elif ext in UPLOAD_EXTENSIONS:
                safe_fp = sanitize_file(fp, tmp_dir)
                uploaded = upload_and_wait(client, safe_fp)
                uploaded_files.append(uploaded)
                parts.append(types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type))
            else:
                safe_fp = sanitize_file(fp, tmp_dir)
                data = safe_fp.read_bytes()
                mime = mimetypes.guess_type(str(safe_fp))[0] or "application/octet-stream"
                parts.append(types.Part.from_bytes(data=data, mime_type=mime))

        parts.append(types.Part.from_text(text=prompt))
        print(f"  Sending to {model} (audio fallback)...")
        response = send_request(client, model, parts, safety_settings)

    return response, uploaded_files


def parse_file_input(raw):
    raw = raw.strip()
    if not raw:
        return []
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    paths = []
    for t in tokens:
        p = Path(t.strip()).expanduser()
        if p.exists():
            paths.append(p)
        else:
            print(f"  Warning: '{t}' not found, skipping.")
    return paths


def main():
    parser = argparse.ArgumentParser(description="Interactive Gemini multimodal tool")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model to use")
    parser.add_argument("--safe", action="store_true", help="Keep default safety filters (by default filters are off)")
    args = parser.parse_args()

    api_key = load_api_key()
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not found. Set it in env or in ~/Desktop/4diac/exploration/.env")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    model = args.model
    safety_settings = None if args.safe else SAFETY_OFF

    safe_label = "ON" if args.safe else "OFF"
    print(f"\n  Gemini Tool ({model}) [safety filters: {safe_label}]")
    print(f"  Type 'quit' to exit.\n")

    while True:
        try:
            files_input = input("Files (drag & drop paths/folders, empty to skip): ")
            if files_input.strip().lower() in ("quit", "exit"):
                break

            prompt = input("Prompt: ")
            if prompt.strip().lower() in ("quit", "exit"):
                break
            if not prompt.strip():
                print("  No prompt given, skipping.\n")
                continue

            raw_paths = parse_file_input(files_input)
            file_paths = expand_paths(raw_paths)

            # Check if this is a large image batch (folder mode)
            image_count = sum(1 for fp in file_paths if fp.suffix.lower() in IMAGE_EXTENSIONS)
            is_folder_batch = image_count > 10 and all(fp.suffix.lower() in IMAGE_EXTENSIONS for fp in file_paths)

            with tempfile.TemporaryDirectory() as tmp_dir:
                if is_folder_batch:
                    print(f"\n  Folder mode: {image_count} images")
                    print(f"  ~{image_count * TOKENS_PER_IMAGE_SMALL:,} tokens estimated")
                    batch_folder_images(client, model, file_paths, prompt, safety_settings, tmp_dir)
                else:
                    response, uploaded_files = build_and_send(
                        client, model, file_paths, prompt, safety_settings, tmp_dir
                    )
                    print(f"\n--- Response ---")
                    print_response(response)
                    print()
                    for f in uploaded_files:
                        try: client.files.delete(name=f.name)
                        except: pass

        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"\n  Error: {e}\n")


if __name__ == "__main__":
    main()
