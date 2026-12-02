import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageFile

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "Flicker8k_Dataset"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CAPTION_FILE_PATTERNS = ["*.token.txt", "captions.txt", "captions.csv", "*captions*.txt", "*captions*.csv"]


def find_caption_file(search_root):
    for pattern in CAPTION_FILE_PATTERNS:
        matches = sorted(p for p in search_root.rglob(pattern) if p.is_file())
        if matches:
            return matches[0]
    return None


def parse_captions(caption_path):
    captions = {}
    with open(caption_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        first_line = f.readline()
        f.seek(0)
        if "\t" in first_line:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip() or "\t" not in line:
                    continue
                key, text = line.split("\t", 1)
                image_name = key.split("#")[0].strip()
                if text.strip():
                    captions.setdefault(image_name, []).append(text.strip())
        else:
            reader = csv.reader(f)
            header = next(reader, None)
            has_header = header is not None and header[0].strip().lower() in {"image", "image_name", "filename", "file_name"}
            if header is not None and not has_header and len(header) >= 2:
                if header[1].strip():
                    captions.setdefault(header[0].strip(), []).append(",".join(header[1:]).strip())
            for row in reader:
                if len(row) < 2:
                    continue
                image_name = row[0].strip()
                text = ",".join(row[1:]).strip()
                if image_name and text:
                    captions.setdefault(image_name, []).append(text)
    return captions


def collect_files(images_dir):
    images, others = [], []
    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)
        else:
            others.append(p)
    return sorted(images), sorted(others)


def check_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            return True, img.size, img.mode, img.format, None
    except Exception as exc:
        return False, None, None, None, f"{type(exc).__name__}: {exc}"


def fmt(n):
    return f"{n:,}"


def build_report(images_dir, caption_path):
    image_files, other_files = collect_files(images_dir)
    captions = parse_captions(caption_path) if caption_path else {}

    ext_counter = Counter(p.suffix.lower() for p in image_files)
    valid, corrupted = [], []
    widths, heights = [], []
    size_counter = Counter()
    mode_counter = Counter()
    format_counter = Counter()

    for path in tqdm(image_files, desc="Checking images", unit="img"):
        ok, size, mode, fmt_name, error = check_image(path)
        if ok:
            valid.append(path.name)
            widths.append(size[0])
            heights.append(size[1])
            size_counter[size] += 1
            mode_counter[mode] += 1
            format_counter[fmt_name] += 1
        else:
            corrupted.append({"file": path.name, "error": error})

    disk_names = {p.name for p in image_files}
    caption_names = set(captions.keys())
    missing_images = sorted(caption_names - disk_names)
    images_without_captions = sorted(disk_names - caption_names)

    per_image_counts = {name: len(caps) for name, caps in captions.items()}
    count_distribution = Counter(per_image_counts.values())
    total_captions = sum(per_image_counts.values())

    dimension_stats = {}
    if widths:
        dimension_stats = {
            "width_min": min(widths),
            "width_max": max(widths),
            "width_mean": round(statistics.mean(widths), 1),
            "width_median": statistics.median(widths),
            "height_min": min(heights),
            "height_max": max(heights),
            "height_mean": round(statistics.mean(heights), 1),
            "height_median": statistics.median(heights),
            "most_common_sizes": [
                {"size": f"{w}x{h}", "count": c} for (w, h), c in size_counter.most_common(5)
            ],
        }

    caption_lengths = [len(c.split()) for caps in captions.values() for c in caps]
    caption_length_stats = {}
    if caption_lengths:
        caption_length_stats = {
            "min_words": min(caption_lengths),
            "max_words": max(caption_lengths),
            "mean_words": round(statistics.mean(caption_lengths), 2),
        }

    return {
        "images_dir": str(images_dir),
        "caption_file": str(caption_path) if caption_path else None,
        "total_images": len(image_files),
        "total_captions": total_captions,
        "images_with_captions": len(caption_names),
        "valid_images": len(valid),
        "corrupted_images": len(corrupted),
        "corrupted_details": corrupted,
        "missing_images": len(missing_images),
        "missing_images_list": missing_images,
        "images_without_captions": len(images_without_captions),
        "images_without_captions_list": images_without_captions,
        "unique_extensions": sorted(ext_counter.keys()),
        "extension_counts": dict(ext_counter),
        "color_modes": dict(mode_counter),
        "image_formats": dict(format_counter),
        "non_image_files": [p.name for p in other_files],
        "dimension_stats": dimension_stats,
        "captions_per_image_distribution": {str(k): v for k, v in sorted(count_distribution.items())},
        "captions_per_image_min": min(per_image_counts.values()) if per_image_counts else 0,
        "captions_per_image_max": max(per_image_counts.values()) if per_image_counts else 0,
        "captions_per_image_mean": round(total_captions / len(per_image_counts), 2) if per_image_counts else 0,
        "caption_length_stats": caption_length_stats,
    }


def print_report(r, preview):
    line = "-" * 40
    print()
    print("DATASET INSPECTION REPORT")
    print(line)
    print(f"Images directory:      {r['images_dir']}")
    print(f"Caption file:          {r['caption_file'] or 'NOT FOUND'}")
    print(line)
    print(f"Total images:          {fmt(r['total_images'])}")
    print(f"Total captions:        {fmt(r['total_captions'])}")
    print(f"Images with captions:  {fmt(r['images_with_captions'])}")
    print(f"Valid images:          {fmt(r['valid_images'])}")
    print(f"Corrupted images:      {fmt(r['corrupted_images'])}")
    print(f"Missing images:        {fmt(r['missing_images'])}  (listed in captions, absent on disk)")
    print(f"Images w/o captions:   {fmt(r['images_without_captions'])}  (on disk, no caption)")
    print(f"Unique extensions:     {', '.join(r['unique_extensions']) or 'none'}")
    for ext, count in sorted(r["extension_counts"].items()):
        print(f"    {ext:<8} {fmt(count)}")
    if r["color_modes"]:
        print(f"Color modes:           {r['color_modes']}")
    print(line)

    d = r["dimension_stats"]
    if d:
        print("Image dimensions (valid images)")
        print(f"    Width   min/median/mean/max: {d['width_min']} / {d['width_median']} / {d['width_mean']} / {d['width_max']}")
        print(f"    Height  min/median/mean/max: {d['height_min']} / {d['height_median']} / {d['height_mean']} / {d['height_max']}")
        print("    Most common sizes:")
        for item in d["most_common_sizes"]:
            print(f"        {item['size']:<10} {fmt(item['count'])}")
        print(line)

    print("Captions per image")
    print(f"    min/mean/max: {r['captions_per_image_min']} / {r['captions_per_image_mean']} / {r['captions_per_image_max']}")
    for k, v in r["captions_per_image_distribution"].items():
        print(f"    {k} captions: {fmt(v)} images")
    if r["caption_length_stats"]:
        c = r["caption_length_stats"]
        print(f"Caption length (words): min {c['min_words']} / mean {c['mean_words']} / max {c['max_words']}")
    print(line)

    if r["non_image_files"]:
        print(f"Non-image files in folder: {len(r['non_image_files'])}")
        for name in r["non_image_files"][:preview]:
            print(f"    {name}")
    if r["corrupted_details"]:
        print("Corrupted images (preview):")
        for item in r["corrupted_details"][:preview]:
            print(f"    {item['file']}  ->  {item['error']}")
    if r["missing_images_list"]:
        print("Missing images (preview):")
        for name in r["missing_images_list"][:preview]:
            print(f"    {name}")
    if r["images_without_captions_list"]:
        print("Images without captions (preview):")
        for name in r["images_without_captions_list"][:preview]:
            print(f"    {name}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Inspect the Flickr8k dataset")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--captions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "dataset_inspection.json")
    parser.add_argument("--preview", type=int, default=10)
    args = parser.parse_args()

    if not args.images_dir.is_dir():
        print(f"Images directory not found: {args.images_dir}")
        sys.exit(1)

    caption_path = args.captions
    if caption_path is None:
        caption_path = find_caption_file(RAW_DIR) if RAW_DIR.is_dir() else None
    if caption_path is None or not caption_path.is_file():
        print("Caption file not found. Pass it with --captions <path>.")
        caption_path = None

    report = build_report(args.images_dir, caption_path)
    print_report(report, args.preview)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Full report saved to: {args.output}")


if __name__ == "__main__":
    main()