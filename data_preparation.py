"""
Waste Classification - Data Preparation & Augmentation
=======================================================
Pools ALL images from TRAINING/ and testing/ folders,
re-splits them 70% train / 15% val / 15% test, then
generates 2 augmented copies of every training image
so the final train set is 3x the original size.

Val and test sets are NEVER augmented — clean originals only.

Output (written to OUTPUT_DIR):
    process_data/
    ├── train/        ← 70% originals + 2 augmented copies each = 3x
    ├── val/          ← 15% originals only
    ├── test/         ← 15% originals only
    └── metadata.json
"""

import hashlib
import shutil
import json
import random
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split


# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_DIR      = "./TRAINING"
TEST_DIR       = "./testing"
OUTPUT_DIR     = "./process_data"

TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
TEST_RATIO     = 0.15
SEED           = 42
AUGMENT_COPIES = 2      # fallback (used only if TARGET_PER_CLASS is None)
TARGET_PER_CLASS = 1500  # each class will be augmented UP TO this number
                          # classes already above this are not augmented further
                          # set to None to use fixed AUGMENT_COPIES instead

WASTE_CLASSES = [
    "plastic",
    "glass",
    "metal",
    "card board",
    "food wastage",
    "battery",
    "biological",
    "cloths",
    "egg waste",
    "paper",
    "office waste",
    "shoe",
    "styrofoam",
    "paper cups",
    "tea bags",
    "steel cans",
]

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff",
    ".tif", ".jfif", ".gif", ".ppm", ".pgm", ".ico",
    ".heic", ".heif", ".avif",
}
# ──────────────────────────────────────────────────────────────────────────────


# ─── AUGMENTATION PIPELINE ───────────────────────────────────────────────────
def augment_image(img: Image.Image, seed: int) -> Image.Image:
    """Apply a random combination of augmentations.
    Each seed produces a different result so every copy looks different.
    """
    random.seed(seed)
    img = img.convert("RGB")

    # 1. Random horizontal flip
    if random.random() > 0.5:
        img = ImageOps.mirror(img)

    # 2. Random vertical flip (less frequent)
    if random.random() > 0.8:
        img = ImageOps.flip(img)

    # 3. Random rotation -30 to +30 degrees
    angle = random.uniform(-30, 30)
    img = img.rotate(angle, expand=False, fillcolor=(128, 128, 128))

    # 4. Brightness jitter
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))

    # 5. Contrast jitter
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))

    # 6. Saturation jitter
    img = ImageEnhance.Color(img).enhance(random.uniform(0.6, 1.4))

    # 7. Sharpness jitter
    img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.5, 2.0))

    # 8. Random Gaussian blur (30% chance)
    if random.random() > 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    # 9. Random zoom crop (50% chance)
    if random.random() > 0.5:
        w, h     = img.size
        crop_pct = random.uniform(0.80, 0.95)
        new_w    = int(w * crop_pct)
        new_h    = int(h * crop_pct)
        left     = random.randint(0, w - new_w)
        top      = random.randint(0, h - new_h)
        img      = img.crop((left, top, left + new_w, top + new_h))
        img      = img.resize((w, h), Image.BILINEAR)

    # 10. Random grayscale (5% chance)
    if random.random() > 0.95:
        img = ImageOps.grayscale(img).convert("RGB")

    return img


# ─── SCAN ─────────────────────────────────────────────────────────────────────
def scan_folder(folder: str, label: str) -> dict:
    folder = Path(folder)
    class_images = defaultdict(list)

    print(f"\n📂 Scanning {label}: {folder.resolve()}")
    print("─" * 52)

    for cls in WASTE_CLASSES:
        cls_dir = folder / cls
        if not cls_dir.exists():
            print(f"  ⚠️  Missing: {cls}/")
            continue
        images = [p for p in cls_dir.rglob("*")
                  if p.suffix.lower() in VALID_EXTENSIONS and p.is_file()]
        class_images[cls] = images
        if len(images) == 0:
            all_files  = [p for p in cls_dir.rglob("*") if p.is_file()]
            found_exts = set(p.suffix.lower() for p in all_files)
            if all_files:
                print(f"  ❌ {cls:<22} → 0 valid images (found exts: {found_exts})")
            else:
                print(f"  ❌ {cls:<22} → folder is completely empty!")
        else:
            print(f"  ✅ {cls:<22} → {len(images):>5} images")

    print(f"  {'─'*38}")
    print(f"  Subtotal: {sum(len(v) for v in class_images.values())} images")
    return class_images


# ─── POOL ─────────────────────────────────────────────────────────────────────
def pool_images(train_images: dict, test_images: dict) -> dict:
    pooled = defaultdict(list)
    print("\n🔀 Pooling TRAINING + testing images...")
    print("─" * 52)
    for cls in WASTE_CLASSES:
        combined = train_images.get(cls, []) + test_images.get(cls, [])
        pooled[cls] = combined
        tr = len(train_images.get(cls, []))
        te = len(test_images.get(cls, []))
        print(f"  {cls:<22}  {tr:>4} + {te:>4} = {len(combined):>5} total")
    print(f"  {'─'*38}")
    print(f"  Grand total: {sum(len(v) for v in pooled.values())} images")
    return pooled


# ─── VALIDATE ─────────────────────────────────────────────────────────────────
def validate_images(class_images: dict) -> dict:
    print("\n🔍 Validating images...")
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass

    clean        = defaultdict(list)
    removed      = 0
    skipped_exts = {}

    for cls, paths in class_images.items():
        for p in paths:
            try:
                with Image.open(p) as img:
                    img.verify()
                clean[cls].append(p)
            except Exception:
                removed += 1
                ext = p.suffix.lower()
                skipped_exts[ext] = skipped_exts.get(ext, 0) + 1

    if removed:
        print(f"  ⚠️  Removed {removed} unreadable image(s). Extensions: {skipped_exts}")
        if ".heic" in skipped_exts or ".heif" in skipped_exts:
            print("  💡 Fix HEIC: pip install pillow-heif  then re-run")
    else:
        print("  ✅ All images valid.")
    return clean


# ─── IMBALANCE CHECK ──────────────────────────────────────────────────────────
def check_imbalance(pooled: dict):
    counts = {k: len(v) for k, v in pooled.items() if v}
    if not counts:
        return
    max_c = max(counts.values())
    min_c = min(counts.values())
    ratio = max_c / max(min_c, 1)
    if ratio > 3:
        print(f"\n⚠️  Class imbalance detected (ratio {ratio:.1f}x).")
        print("   Consider --use_weighted_sampler in train.py")
        for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            bar = "█" * int(cnt / max_c * 28)
            print(f"   {cls:<22} {cnt:>5}  {bar}")


# ─── COPY ORIGINALS ───────────────────────────────────────────────────────────
def copy_files(paths, dest_dir: Path):
    """Copy with unique hash-based filenames — no overwrites possible."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        cls_name    = dest_dir.name.replace(" ", "_")
        src_hash    = hashlib.md5(str(src.resolve()).encode()).hexdigest()[:10]
        unique_name = f"{cls_name}_{src_hash}{src.suffix.lower()}"
        shutil.copy2(src, dest_dir / unique_name)


# ─── AUGMENT TRAIN ONLY ───────────────────────────────────────────────────────
def augment_train(train_paths, dest_dir: Path, num_copies: int = AUGMENT_COPIES):
    """Generate num_copies augmented versions of each training image.
    Val and test splits are never augmented.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    cls_name  = dest_dir.name.replace(" ", "_")
    aug_count = 0

    for src in train_paths:
        try:
            with Image.open(src) as img:
                img.load()          # fully load before closing
                img = img.convert("RGB")
                for copy_idx in range(num_copies):
                    seed     = hash(str(src.resolve()) + str(copy_idx)) & 0xFFFFFFFF
                    aug_img  = augment_image(img.copy(), seed)
                    src_hash = hashlib.md5(str(src.resolve()).encode()).hexdigest()[:10]
                    aug_name = f"{cls_name}_aug{copy_idx}_{src_hash}.jpg"
                    aug_img.save(dest_dir / aug_name, "JPEG", quality=92)
                    aug_count += 1
        except Exception as e:
            print(f"    ⚠️  Could not augment {src.name}: {e}")

    return aug_count


# ─── SPLIT + COPY + AUGMENT ───────────────────────────────────────────────────
def split_and_copy(pooled: dict) -> dict:
    counts = defaultdict(lambda: defaultdict(int))

    print(f"\n✂️  Splitting → train {int(TRAIN_RATIO*100)}% "
          f"/ val {int(VAL_RATIO*100)}% / test {int(TEST_RATIO*100)}%")
    if TARGET_PER_CLASS:
        print(f"🎯  Smart augmentation: each class trained up to {TARGET_PER_CLASS} images\n")
    else:
        print(f"🔁  Fixed augmentation: {AUGMENT_COPIES} extra copies per train image\n")

    for cls, paths in pooled.items():
        if not paths:
            print(f"  ⚠️  {cls}: 0 images — skipping.")
            continue

        if len(paths) < 3:
            print(f"  ⚠️  {cls}: only {len(paths)} images — all going to train.")
            copy_files(paths, Path(OUTPUT_DIR) / "train" / cls)
            counts["train"][cls] = len(paths)
            continue

        # ── Split ──
        temp_paths, test_paths = train_test_split(
            paths, test_size=TEST_RATIO, random_state=SEED, shuffle=True
        )
        val_ratio_adj = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        train_paths, val_paths = train_test_split(
            temp_paths, test_size=val_ratio_adj, random_state=SEED, shuffle=True
        )

        train_dir = Path(OUTPUT_DIR) / "train" / cls
        val_dir   = Path(OUTPUT_DIR) / "val"   / cls
        test_dir  = Path(OUTPUT_DIR) / "test"  / cls

        # ── Copy originals ──
        copy_files(train_paths, train_dir)
        copy_files(val_paths,   val_dir)
        copy_files(test_paths,  test_dir)

        # ── Augment train only (smart per-class targeting) ──
        orig = len(train_paths)
        if TARGET_PER_CLASS is not None:
            # How many extra images do we need to reach the target?
            needed     = max(0, TARGET_PER_CLASS - orig)
            num_copies = round(needed / orig) if orig > 0 else AUGMENT_COPIES
            num_copies = max(1, min(num_copies, 9))  # clamp between 1 and 9
        else:
            num_copies = AUGMENT_COPIES

        aug_count = augment_train(train_paths, train_dir, num_copies)

        orig  = len(train_paths)
        total_train = orig + aug_count
        print(f"  ✅ {cls:<22}  "
              f"train: {orig}+{aug_count}aug={total_train} (×{num_copies+1})  "
              f"val: {len(val_paths)}  "
              f"test: {len(test_paths)}")

        counts["train"][cls] = total_train
        counts["val"][cls]   = len(val_paths)
        counts["test"][cls]  = len(test_paths)

    return counts


# ─── SUMMARY ──────────────────────────────────────────────────────────────────
def print_summary(counts: dict):
    print("\n📊 Final Dataset Summary")
    print("─" * 72)
    print(f"  {'Class':<22} {'Train (3x)':>12} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("─" * 72)

    g_tr = g_vl = g_te = 0
    for cls in WASTE_CLASSES:
        tr = counts["train"].get(cls, 0)
        vl = counts["val"].get(cls, 0)
        te = counts["test"].get(cls, 0)
        print(f"  {cls:<22} {tr:>12} {vl:>8} {te:>8} {tr+vl+te:>8}")
        g_tr += tr
        g_vl += vl
        g_te += te

    print("─" * 72)
    print(f"  {'TOTAL':<22} {g_tr:>12} {g_vl:>8} {g_te:>8} {g_tr+g_vl+g_te:>8}")
    orig_train = g_tr // (1 + AUGMENT_COPIES)
    print(f"\n  🔁 Train: {orig_train} originals × {1+AUGMENT_COPIES} = {g_tr} total images")
    print(f"  ✅ Val/Test: originals only (no augmentation)")


def save_metadata(pooled: dict, counts: dict):
    meta = {
        "classes":        WASTE_CLASSES,
        "num_classes":    len(WASTE_CLASSES),
        "class_to_idx":   {c: i for i, c in enumerate(WASTE_CLASSES)},
        "idx_to_class":   {i: c for i, c in enumerate(WASTE_CLASSES)},
        "img_size":       [224, 224],
        "split_ratios":   {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "augment_copies": AUGMENT_COPIES,
        "split_counts":   {s: dict(v) for s, v in counts.items()},
        "total_pooled":   sum(len(v) for v in pooled.values()),
        "source": {
            "train_dir": str(Path(TRAIN_DIR).resolve()),
            "test_dir":  str(Path(TEST_DIR).resolve()),
            "strategy":  "pool_then_split_then_augment_train_only",
        }
    }
    path = Path(OUTPUT_DIR) / "metadata.json"
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n💾 Metadata saved → {path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🗑️  Waste Classification — Data Prep + 3x Augmentation")
    print(f"      {len(WASTE_CLASSES)} Classes  |  Split 70/15/15  |  Train ×3")
    print("=" * 60)

    for folder, name in [(TRAIN_DIR, "TRAIN_DIR"), (TEST_DIR, "TEST_DIR")]:
        if not Path(folder).exists():
            print(f"\n❌ Folder not found: {Path(folder).resolve()}")
            print(f"   Update {name} at the top of this script.")
            return

    train_images = scan_folder(TRAIN_DIR, "TRAINING")
    test_images  = scan_folder(TEST_DIR,  "testing")
    pooled       = pool_images(train_images, test_images)
    pooled       = validate_images(pooled)

    check_imbalance(pooled)

    out = Path(OUTPUT_DIR)
    if out.exists():
        shutil.rmtree(out)
        print(f"\n🗑️  Cleared old {OUTPUT_DIR}/")

    counts = split_and_copy(pooled)
    print_summary(counts)
    save_metadata(pooled, counts)

    print("\n✅ Data preparation + augmentation complete!")
    print(f"   Output → ./{OUTPUT_DIR}/")
    print("   Next step → python train.py\n")


if __name__ == "__main__":
    main()
