import sys; print(sys.executable)
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import imagehash
except ImportError:
    print("Missing dependency. Run: pip install imagehash")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "Flicker8k_Dataset"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def list_images(images_dir):
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def file_hashes(path, chunk_size=1 << 20):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def compute_phash(path, hash_size):
    with Image.open(path) as img:
        img = img.convert("RGB")
        h = imagehash.phash(img, hash_size=hash_size)
    return np.packbits(h.hash.flatten())


def hamming(a, b):
    return int(POPCOUNT[np.bitwise_xor(a, b)].sum())


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def find_similar_pairs(hash_matrix, threshold):
    n = hash_matrix.shape[0]
    pairs = []
    for i in tqdm(range(n - 1), desc="Comparing pHashes", unit="img"):
        xor = np.bitwise_xor(hash_matrix[i + 1:], hash_matrix[i])
        dist = POPCOUNT[xor].sum(axis=1)
        for k in np.nonzero(dist <= threshold)[0]:
            pairs.append((i, i + 1 + int(k), int(dist[k])))
    return pairs


def build_groups(n, pairs):
    uf = UnionFind(n)
    for i, j, _ in pairs:
        uf.union(i, j)
    clusters = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)
    return [sorted(members) for members in clusters.values() if len(members) > 1]


def save_preview(group_files, images_dir, out_path, thumb=220, max_items=6):
    files = group_files[:max_items]
    sheet = Image.new("RGB", (thumb * len(files), thumb), (255, 255, 255))
    for k, name in enumerate(files):
        with Image.open(images_dir / name) as img:
            img = img.convert("RGB")
            img.thumbnail((thumb, thumb))
            sheet.paste(img, (k * thumb, 0))
    sheet.save(out_path, quality=90)


def main():
    parser = argparse.ArgumentParser(description="Detect exact and near-duplicate images")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--hash-size", type=int, default=8)
    parser.add_argument("--threshold", type=int, default=4)
    parser.add_argument("--previews", type=int, default=30)
    args = parser.parse_args()

    if not args.images_dir.is_dir():
        print(f"Images directory not found: {args.images_dir}")
        sys.exit(1)

    image_paths = list_images(args.images_dir)
    names = [p.name for p in image_paths]
    print(f"Found {len(names):,} images")

    sha_map = defaultdict(list)
    md5_map = defaultdict(list)
    unreadable = []
    for path in tqdm(image_paths, desc="SHA256 / MD5", unit="img"):
        try:
            sha, md5 = file_hashes(path)
        except OSError as exc:
            unreadable.append({"file": path.name, "error": str(exc)})
            continue
        sha_map[sha].append(path.name)
        md5_map[md5].append(path.name)

    exact_groups = [sorted(v) for v in sha_map.values() if len(v) > 1]
    md5_groups = [sorted(v) for v in md5_map.values() if len(v) > 1]

    valid_names = []
    hash_rows = []
    for path in tqdm(image_paths, desc="Computing pHash", unit="img"):
        try:
            hash_rows.append(compute_phash(path, args.hash_size))
            valid_names.append(path.name)
        except Exception as exc:
            unreadable.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})

    hash_matrix = np.vstack(hash_rows)
    pairs = find_similar_pairs(hash_matrix, args.threshold)
    group_indices = build_groups(len(valid_names), pairs)

    pair_distance_counts = Counter(d for _, _, d in pairs)
    index_of = {name: i for i, name in enumerate(valid_names)}

    perceptual_groups = []
    for gid, members in enumerate(group_indices, start=1):
        files = [valid_names[i] for i in members]
        keep = files[0]
        keep_hash = hash_matrix[index_of[keep]]
        distances = {f: hamming(hash_matrix[index_of[f]], keep_hash) for f in files}
        perceptual_groups.append({
            "group_id": gid,
            "keep": keep,
            "remove": files[1:],
            "files": files,
            "max_distance_to_keep": max(distances.values()),
            "distances_to_keep": distances,
        })

    exact_redundant = sum(len(g) - 1 for g in exact_groups)
    perceptual_redundant = sum(len(g["files"]) - 1 for g in perceptual_groups)
    remove_set = sorted({f for g in perceptual_groups for f in g["remove"]})

    args.report_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "images_dir": str(args.images_dir),
        "total_images": len(names),
        "hash_size": args.hash_size,
        "phash_threshold": args.threshold,
        "unreadable_files": unreadable,
        "exact_duplicates": {
            "sha256_groups": len(exact_groups),
            "md5_groups": len(md5_groups),
            "redundant_files": exact_redundant,
            "groups": exact_groups,
        },
        "perceptual_duplicates": {
            "groups": len(perceptual_groups),
            "redundant_files": perceptual_redundant,
            "pairs_by_distance": {str(k): v for k, v in sorted(pair_distance_counts.items())},
            "details": perceptual_groups,
        },
        "unique_images_after_dedup": len(valid_names) - len(remove_set),
    }
    with open(args.report_dir / "duplicates_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(args.report_dir / "duplicates_groups.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", "file", "action", "hamming_distance_to_keep"])
        for g in perceptual_groups:
            for fname in g["files"]:
                action = "keep" if fname == g["keep"] else "remove"
                writer.writerow([g["group_id"], fname, action, g["distances_to_keep"][fname]])

    with open(args.report_dir / "duplicates_to_remove.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(remove_set))

    if args.previews > 0 and perceptual_groups:
        preview_dir = args.report_dir / "duplicate_previews"
        preview_dir.mkdir(exist_ok=True)
        ranked = sorted(perceptual_groups, key=lambda g: g["max_distance_to_keep"], reverse=True)
        for g in ranked[:args.previews]:
            save_preview(g["files"], args.images_dir, preview_dir / f"group_{g['group_id']:04d}.jpg")

    line = "-" * 40
    print()
    print("DUPLICATE DETECTION REPORT")
    print(line)
    print(f"Total images:                 {len(names):,}")
    print(f"Unreadable files:             {len(unreadable):,}")
    print(line)
    print("Exact duplicates (SHA256)")
    print(f"    Groups:                   {len(exact_groups):,}")
    print(f"    Redundant files:          {exact_redundant:,}")
    print(f"    MD5 groups (cross-check): {len(md5_groups):,}")
    print(line)
    print(f"Perceptual duplicates (pHash, size={args.hash_size}, distance <= {args.threshold})")
    print(f"    Groups:                   {len(perceptual_groups):,}")
    print(f"    Redundant files:          {perceptual_redundant:,}")
    for d in sorted(pair_distance_counts):
        print(f"    Pairs at distance {d:<2}:      {pair_distance_counts[d]:,}")
    print(line)
    print(f"Unique images after dedup:    {report['unique_images_after_dedup']:,}")
    print()
    print(f"Reports saved in: {args.report_dir}")
    print("No file was deleted. Review duplicates_groups.csv and the previews first.")


if __name__ == "__main__":
    main()