"""
download_models.py — One-shot downloader for optional ML model assets.

Currently fetches:
  - inswapper_128.onnx  (~530 MB) — PRIMARY face-swap model
  - GFPGANv1.4.onnx     (~333 MB) — HD face restoration after face swap
  - codeformer.onnx     (~320 MB) — preferred face restorer
  - simswap_256.onnx    (~150 MB) — swap fallback
  - crossface_simswap.onnx (~50 MB) — ArcFace embedding for SimSwap
  - blendswap_256.onnx  (~470 MB) — last-resort swap model

Every download is written to a `.part` file and only moved into place once
the full body has been received AND the file is a plausible ONNX graph, so an
interrupted transfer can never be mistaken for a valid model by a later run.

Usage:
    python download_models.py
"""

import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "backend", "dsp_models")

# Mirrors tried in order — first successful one wins.
GFPGAN_URLS = [
    "https://huggingface.co/Meeperomi/GFPGANv1.4-onnx/resolve/main/GFPGANv1.4.onnx",
    "https://huggingface.co/neurobytemind/GFPGANv1.4.onnx/resolve/main/GFPGANv1.4.onnx",
]
GFPGAN_DEST = os.path.join(MODELS_DIR, "GFPGANv1.4.onnx")
GFPGAN_MIN_BYTES = 50 * 1024 * 1024

# blendswap_256 — 256×256 face-swap model (replaces inswapper_128)
BLENDSWAP_URLS = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/blendswap_256.onnx",
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/blendswap_256.onnx",
]
BLENDSWAP_DEST = os.path.join(MODELS_DIR, "blendswap_256.onnx")
BLENDSWAP_MIN_BYTES = 50 * 1024 * 1024

# CodeFormer — face restorer (replaces GFPGANv1.4 for better identity fidelity)
CODEFORMER_URLS = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx",
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
]
CODEFORMER_DEST = os.path.join(MODELS_DIR, "codeformer.onnx")
CODEFORMER_MIN_BYTES = 50 * 1024 * 1024

# SimSwap — 256×256 hard identity replacement (primary swap model)
SIMSWAP_URLS = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/simswap_256.onnx",
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/simswap_256.onnx",
]
SIMSWAP_DEST = os.path.join(MODELS_DIR, "simswap_256.onnx")
SIMSWAP_MIN_BYTES = 10 * 1024 * 1024

# Crossface — converts a face crop to a 512-dim ArcFace embedding for SimSwap
CROSSFACE_URLS = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.4.0/crossface_simswap.onnx",
    "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_simswap.onnx",
]
CROSSFACE_DEST = os.path.join(MODELS_DIR, "crossface_simswap.onnx")
CROSSFACE_MIN_BYTES = 2 * 1024 * 1024

# inswapper_128 — PRIMARY swap model used by face_swap.FaceSwapper. It was
# documented in the README and looked up at runtime but never downloaded,
# which silently pushed every install onto the weaker SimSwap fallback.
INSWAPPER_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx",
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx",
]
INSWAPPER_DEST = os.path.join(MODELS_DIR, "inswapper_128.onnx")
INSWAPPER_MIN_BYTES = 50 * 1024 * 1024


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, 100 * downloaded / total_size)
        sys.stdout.write(
            f"\r  {pct:5.1f}%  {_human(downloaded)} / {_human(total_size)}"
        )
        sys.stdout.flush()


def _looks_like_onnx(path: str, min_bytes: int) -> bool:
    """
    Cheap integrity check before the .part file is promoted to its final name:
      - at least `min_bytes` (catches truncated transfers / HTML error pages)
      - starts with the protobuf field tag for field 1 (0x08), as every
        serialised onnx.ModelProto does
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    if size < min_bytes:
        print(f"\n[warn] File is only {_human(size)} — expected >= {_human(min_bytes)}.")
        return False
    with open(path, "rb") as f:
        head = f.read(4)
    if not head or head[0] != 0x08:
        print("\n[warn] File does not look like a serialised ONNX ModelProto.")
        return False
    return True


def _is_valid_existing(path: str, min_bytes: int) -> bool:
    """A file already on disk is reused only when it passes the same check."""
    if not os.path.isfile(path):
        return False
    return _looks_like_onnx(path, min_bytes)


def download(urls, dest, min_bytes):
    if _is_valid_existing(dest, min_bytes):
        print(f"[skip] Already present: {dest}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for url in urls:
        print(f"[download] {url}")
        print(f"        -> {dest}")
        try:
            urllib.request.urlretrieve(url, part, _progress)
            print()
            if not _looks_like_onnx(part, min_bytes):
                raise ValueError("downloaded file failed integrity check")
            # Atomic-ish promotion: only a fully validated file becomes `dest`.
            os.replace(part, dest)
            size = os.path.getsize(dest)
            print(f"[done] {_human(size)} written.")
            return
        except Exception as e:
            print(f"\n[warn] Mirror failed: {e}")
            if os.path.isfile(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
            continue
    print("[error] All mirrors exhausted.")
    sys.exit(1)


if __name__ == "__main__":
    print("=" * 60)
    print(" Deepfake Interaction System — Model Downloader")
    print("=" * 60)
    download(INSWAPPER_URLS,   INSWAPPER_DEST,   INSWAPPER_MIN_BYTES)
    print()
    download(GFPGAN_URLS,      GFPGAN_DEST,      GFPGAN_MIN_BYTES)
    print()
    download(BLENDSWAP_URLS,   BLENDSWAP_DEST,   BLENDSWAP_MIN_BYTES)
    print()
    download(CODEFORMER_URLS,  CODEFORMER_DEST,  CODEFORMER_MIN_BYTES)
    print()
    download(SIMSWAP_URLS,     SIMSWAP_DEST,     SIMSWAP_MIN_BYTES)
    print()
    download(CROSSFACE_URLS,   CROSSFACE_DEST,   CROSSFACE_MIN_BYTES)
    print("\nAll done. Restart the server to pick up the new models.")
