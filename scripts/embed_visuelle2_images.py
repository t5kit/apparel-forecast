"""Embed VISUELLE 2.0 product images with DINOv2, reading straight from the zip.

    pip install -e ".[image]"
    python scripts/embed_visuelle2_images.py --zip data/raw/visuelle2.zip \
        --out data/visuelle2/image_emb_dinov2_small.npz

Images are not extracted to disk. The output (an embedding per product,
keyed by external_code) is derived from the dataset, so it stays in data/.
"""
import argparse
import re
import time
import zipfile
from io import BytesIO

from PIL import Image

from apparel_forecast.features.image import DEFAULT_MODEL, embed_images, save_embeddings

IMAGE_RE = re.compile(r"(?:^|/)images/[^/]+/(\d+)\.(?:png|jpe?g)$", re.IGNORECASE)


def iter_zip_images(path, limit=None, skipped=None):
    """Yield (product id, image). Unreadable files are skipped and their ids collected."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if IMAGE_RE.search(n)]
        for n in names[:limit]:
            pid = str(int(IMAGE_RE.search(n).group(1)))
            try:
                with zf.open(n) as f:
                    img = Image.open(BytesIO(f.read()))
                    img.load()
            except (OSError, SyntaxError, ValueError):
                if skipped is not None:
                    skipped.append(pid)
                continue
            yield pid, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/raw/visuelle2.zip")
    ap.add_argument("--out", default="data/visuelle2/image_emb_dinov2_small.npz")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N images (smoke test)")
    args = ap.parse_args()

    t0 = time.time()
    skipped = []
    emb = embed_images(iter_zip_images(args.zip, args.limit, skipped), args.model, args.batch_size)
    if emb.index.duplicated().any():
        raise ValueError("duplicate product ids among images")
    save_embeddings(emb, args.out)
    print(f"embedded {len(emb)} images, dim {emb.shape[1]}, {time.time() - t0:.0f}s -> {args.out}")
    if skipped:
        print(f"skipped {len(skipped)} unreadable images (product ids: {', '.join(skipped[:20])})")


if __name__ == "__main__":
    main()
