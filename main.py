"""Few-shot audio classifier entry point.

Usage:
    python main.py --refs "audio samples" --data "nomatch1" --out results.csv --threshold 0.4 \
        --excel urls.xlsx --download --cache-refs ref_embeddings.pt

Features:
- Optionally download files listed in an Excel file (single column `url`).
- Cache reference embeddings for faster reruns.
- Show progress bars while building embeddings and classifying.
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import torchaudio
from tqdm import tqdm

# Ensure the local src package is importable
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classify import build_reference_embeddings, classify_audio, is_audio_file, parse_language_from_filename

# Force torchaudio to use soundfile backend when available
try:
    if hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend("soundfile")
except Exception:
    pass


def download_urls_from_excel(excel_path: Path, out_dir: Path, url_col: str = "url", sample_size: int | None = None, seed: int | None = None):
    import pandas as pd
    import requests
    import random

    df = pd.read_excel(excel_path)
    if url_col not in df.columns:
        raise ValueError(f"Excel must contain a '{url_col}' column")

    all_urls = df[url_col].dropna().astype(str).tolist()
    total = len(all_urls)

    # Sample a subset if requested
    if sample_size is not None and sample_size > 0 and total > 0:
        rng = random.Random(seed)
        if sample_size < total:
            urls = rng.sample(all_urls, sample_size)
        else:
            urls = list(all_urls)
    else:
        urls = list(all_urls)

    print(f"Downloading {len(urls)} of {total} URLs (sample_size={sample_size}, seed={seed})")
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []

    for idx, url in enumerate(tqdm(urls, desc=f"Downloading ({len(urls)}/{total})", unit="file")):
        try:
            parsed = urlparse(url)
            name = Path(parsed.path).name
            if not name:
                name = f"file_{idx}.wav"
            if not Path(name).suffix:
                name = name + ".wav"

            dest = out_dir / name
            if dest.exists():
                continue

            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()

            with open(dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        fh.write(chunk)
        except Exception as exc:
            failed.append((url, str(exc)))
            print(f"Failed to download {url}: {exc}")

    return failed


def find_audio_files(data_dir: Path):   #Recursively scans folders Only picks valid audio
    for p in data_dir.rglob("*"):
        if p.is_file() and is_audio_file(p):
            yield p


def main(ref_dir: Path, data_dir: Path, out_csv: Path, threshold: float = 0.4, *, excel: Path | None = None, download: bool = False, cache_refs: Path | None = None, force_rebuild: bool = False, parse_lang: bool = False, sample_size: int | None = None, sample_seed: int | None = None):
    print(f"Reference dir: {ref_dir}")
    print(f"Data dir:      {data_dir}")
    print(f"Output CSV:    {out_csv}")
    print(f"Threshold:     {threshold}")

    if excel and download:
        print(f"\nDownloading files from Excel: {excel} to {data_dir} ...")
        failures = download_urls_from_excel(excel, data_dir, sample_size=sample_size, seed=sample_seed)
        print(f"Download finished; {len(failures)} failures.")

    start = time.time()

    print("\nBuilding reference embeddings...")
    cache_path = Path(cache_refs) if cache_refs else None
    refs = build_reference_embeddings(ref_dir, cache_path=cache_path, force_rebuild=force_rebuild)
    num_refs = sum(len(v) for v in refs.values())
    print(f"Loaded {len(refs)} classes and {num_refs} reference clips.")

    files = list(find_audio_files(data_dir))
    print(f"Found {len(files)} files to classify.\n")

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    header = ["filename", "predicted_label", "confidence_score"]
    if parse_lang:
        header.append("language")

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)

        for p in tqdm(files, desc="Classifying", unit="file"):
            try:
                pred, score = classify_audio(p, refs, threshold=threshold)
                name = p.name
                if parse_lang:
                    lang = parse_language_from_filename(name)
                    writer.writerow([name, pred, f"{score:.6f}", lang or ""])
                    print(f"{name} → {pred} | similarity = {score:.3f} | lang={lang}")
                else:
                    writer.writerow([name, pred, f"{score:.6f}"])
                    print(f"{name} → {pred} | similarity = {score:.3f}")
            except Exception as exc:
                name = p.name
                print(f"{name} → ERROR: {exc}")
                writer.writerow([name, "ERROR", "0.0"])

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s. Results saved to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refs", default=str(ROOT / "audio_samples"), help="Reference directory organized by class")
    parser.add_argument("--data", default=str(ROOT / "nomatch_initial"), help="Directory with unlabeled audio files")
    parser.add_argument("--out", default=str(ROOT / "results.csv"), help="Output CSV file")
    parser.add_argument("--threshold", type=float, default=0.4, help="Similarity threshold below which predictions are UNKNOWN")

    parser.add_argument("--excel", default=None, help="Excel (.xlsx) file with a single column 'url' listing audio URLs to download")
    parser.add_argument("--download", action="store_true", help="If set, download URLs from the Excel file into --data directory")
    parser.add_argument("--sample-size", type=int, default=None, help="If set, randomly sample this many URLs from the Excel file before downloading")
    parser.add_argument("--sample-seed", type=int, default=None, help="Random seed used when sampling URLs")
    parser.add_argument("--cache-refs", default=str(ROOT / "ref_embeddings.pt"), help="Path to cache file for reference embeddings")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuilding reference embeddings even if cache exists")
    parser.add_argument("--parse-lang", action="store_true", help="Try to parse language code from filenames and include in CSV")

    args = parser.parse_args()

    main(Path(args.refs), Path(args.data), Path(args.out), args.threshold, excel=Path(args.excel) if args.excel else None, download=args.download, cache_refs=Path(args.cache_refs) if args.cache_refs else None, force_rebuild=args.force_rebuild, parse_lang=args.parse_lang, sample_size=args.sample_size, sample_seed=args.sample_seed)