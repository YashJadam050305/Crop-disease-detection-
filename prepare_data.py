"""Prepare the 5-class PlantVillage subset used by this project.

Source of the images
--------------------
Hugging Face ``mohanty/PlantVillage`` only lists file paths (its ``text``
column is e.g. ``raw/color/Tomato___healthy/<file>.JPG``) -- it does not
contain image bytes. The images themselves are the same PlantVillage
release, mirrored in two places:

1. Hugging Face ``leoho36/plant_village_dataset`` -- individual image
   files under ``color/<class>/`` (used first: only the 5 classes we
   need are downloaded, ~150 MB instead of the full ~2 GB archive).
2. Fallback: the original GitHub mirror
   https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip

Layout produced (under ``data/`` by default, gitignored)::

    data/train/<class>/*.jpg      80% of the images
    data/val/<class>/*.jpg        20% of the images
    samples/<class>/*.jpg         4 images per class, for the app demo

At most ``--per-class`` images are taken per class (default 300;
``Potato___healthy`` only has ~152 images in PlantVillage, so all of
them are taken). Images are resized to 224x224 and saved as JPEG.
The split is stratified with seed 42.

Usage:
    python prepare_data.py [--data-dir data] [--per-class 300]
                           [--samples-dir samples] [--zip PATH]
"""
import argparse
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

CLASSES = [
    "Potato___Early_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]

ARCHIVE_URL = (
    "https://github.com/spMohanty/PlantVillage-Dataset/"
    "archive/refs/heads/master.zip"
)
# Inside the zip, colour images live under this prefix.
ZIP_PREFIX = "PlantVillage-Dataset-master/raw/color/"
IMG_SIZE = (224, 224)


def download_from_hf(raw_dir: Path, classes=CLASSES) -> dict[str, list[Path]]:
    """Download only the wanted class folders from Hugging Face.

    Uses ``leoho36/plant_village_dataset`` (per-file images under
    ``color/<class>/``). Returns {class_name: [image paths]}.
    """
    from huggingface_hub import snapshot_download
    from PIL import Image

    patterns = [f"color/{c}/*" for c in classes]
    local_dir = raw_dir.parent / "hf_plantvillage"
    print("Downloading 5 classes from Hugging Face "
          "(leoho36/plant_village_dataset) ...")
    snapshot_download(repo_id="leoho36/plant_village_dataset",
                      repo_type="dataset", allow_patterns=patterns,
                      local_dir=str(local_dir))
    counts: dict[str, list[Path]] = {c: [] for c in classes}
    for cls in classes:
        for src in sorted((local_dir / "color" / cls).glob("*")):
            if src.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            dest = raw_dir / cls / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(src, dest)
            try:
                with Image.open(dest) as im:
                    im.verify()
            except Exception:
                dest.unlink(missing_ok=True)
                continue
            counts[cls].append(dest)
    return counts


def download_archive(zip_path: Path) -> Path:
    """Download the PlantVillage archive (only if not already present)."""
    if zip_path.exists() and zip_path.stat().st_size > 100_000_000:
        print(f"Archive already present: {zip_path}")
        return zip_path
    print(f"Downloading {ARCHIVE_URL} ... (about 2 GB, may take a while)")
    urllib.request.urlretrieve(ARCHIVE_URL, zip_path)
    print(f"Saved {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")
    return zip_path


def extract_classes(zip_path: Path, raw_dir: Path,
                    classes=CLASSES) -> dict[str, list[Path]]:
    """Extract only the wanted class folders from the archive.

    Returns {class_name: [paths to extracted images]}. Images are
    verified to open with PIL; unreadable files are skipped.
    """
    from PIL import Image

    wanted = {f"{ZIP_PREFIX}{c}/" for c in classes}
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, list[Path]] = {c: [] for c in classes}
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist()
                   if any(m.startswith(p) for p in wanted)
                   and m.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"{len(members)} image files in the archive for the 5 classes")
        for i, member in enumerate(members):
            cls = member[len(ZIP_PREFIX):].split("/")[0]
            dest = raw_dir / cls / Path(member).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with zf.open(member) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
            # Verify the image opens; drop it if corrupt.
            try:
                with Image.open(dest) as im:
                    im.verify()
            except Exception:
                dest.unlink(missing_ok=True)
                continue
            counts[cls].append(dest)
            if (i + 1) % 1000 == 0:
                print(f"  extracted/verified {i + 1}/{len(members)} ...")
    return counts


def build_subset(raw_dir: Path, data_dir: Path, samples_dir: Path,
                 per_class: int = 300, seed: int = 42,
                 val_frac: float = 0.2) -> dict[str, dict[str, int]]:
    """Copy at most ``per_class`` images/class into train/val + samples."""
    from PIL import Image

    rng = random.Random(seed)
    report: dict[str, dict[str, int]] = {}
    for cls in CLASSES:
        files = sorted((raw_dir / cls).glob("*"))
        files = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        rng.shuffle(files)
        files = files[:per_class]
        # Hold out 4 images per class for the app demo / smoke tests.
        sample_files, rest = files[:4], files[4:]
        n_val = max(1, round(len(rest) * val_frac))
        val_files, train_files = rest[:n_val], rest[n_val:]

        for split, split_files in (("train", train_files), ("val", val_files)):
            out_dir = data_dir / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                dest = out_dir / (src.stem + ".jpg")
                if dest.exists():
                    continue
                with Image.open(src) as im:
                    im.convert("RGB").resize(IMG_SIZE).save(dest, "JPEG", quality=92)
        s_dir = samples_dir / cls
        s_dir.mkdir(parents=True, exist_ok=True)
        for src in sample_files:
            dest = s_dir / (src.stem + ".jpg")
            if dest.exists():
                continue
            with Image.open(src) as im:
                im.convert("RGB").resize(IMG_SIZE).save(dest, "JPEG", quality=92)
        report[cls] = {"train": len(train_files), "val": len(val_files),
                       "samples": len(sample_files),
                       "total": len(files)}
        print(f"{cls}: train={len(train_files)} val={len(val_files)} "
              f"samples={len(sample_files)} total={len(files)}")
    return report


def ensure_dataset(data_dir: Path, samples_dir: Path, per_class: int = 300,
                   zip_path: Path | None = None) -> dict[str, dict[str, int]]:
    """Make sure ``data/train`` + ``data/val`` exist; download if needed."""
    if (data_dir / "train").exists() and any((data_dir / "train").iterdir()):
        print(f"Dataset already present under {data_dir}, skipping download.")
        return {}
    repo_root = Path(__file__).resolve().parent
    zip_path = zip_path or repo_root.parent / "PlantVillage-Dataset.zip"
    raw_dir = repo_root / "data_raw"
    try:
        try:
            counts = download_from_hf(raw_dir)
            print({c: len(v) for c, v in counts.items()})
        except Exception as exc:  # fall back to the GitHub archive
            print(f"Hugging Face download failed ({exc}); "
                  "falling back to the GitHub archive.")
            download_archive(zip_path)
            extract_classes(zip_path, raw_dir)
        report = build_subset(raw_dir, data_dir, samples_dir, per_class)
    finally:
        # Raw full-size images are only an intermediate; drop them to
        # save disk (the resized copies in data/ are what training uses).
        shutil.rmtree(raw_dir, ignore_errors=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Download + prepare PlantVillage subset")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--samples-dir", default="samples")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--zip", default=None,
                    help="Path to the PlantVillage master.zip (downloaded if missing)")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parent
    data_dir = (repo_root / args.data_dir).resolve()
    samples_dir = (repo_root / args.samples_dir).resolve()
    zip_path = Path(args.zip).expanduser() if args.zip else None
    report = ensure_dataset(data_dir, samples_dir, args.per_class, zip_path)
    total = sum(v["total"] for v in report.values()) if report else 0
    print(f"Done. {total} images prepared.")


if __name__ == "__main__":
    main()
