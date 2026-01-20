"""
Few-shot audio classifier entry point (EVENT-BASED).

Pipeline:
Audio file
 → segment_audio (silence-based)
 → classify_audio_events (segment-level events)
 → infer_final_class_from_events (FINAL_CLASSES)
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from tqdm import tqdm

# ------------------------------
# Ensure local src is importable
# ------------------------------
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ------------------------------
# Imports from src
# ------------------------------
from src.classify import (
    build_reference_embeddings,
    classify_audio_events,
    is_audio_file,
    parse_language_from_filename,
)

from src.bayesian_inference import infer_final_class_from_events

# ------------------------------
# Excel downloader
# ------------------------------
def download_urls_from_excel(
    excel_path: Path,
    out_dir: Path,
    url_col: str = "url",
    sample_size: int | None = None,
    seed: int | None = None,
):
    import pandas as pd
    import requests
    import random

    df = pd.read_excel(excel_path)
    if url_col not in df.columns:
        raise ValueError(f"Excel must contain a '{url_col}' column")

    urls_all = df[url_col].dropna().astype(str).tolist()
    total = len(urls_all)

    if sample_size and sample_size < total:
        rng = random.Random(seed)
        urls = rng.sample(urls_all, sample_size)
    else:
        urls = urls_all

    print(f"Downloading {len(urls)} of {total} URLs")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, url in enumerate(tqdm(urls, desc="Downloading", unit="file")):
        try:
            name = Path(urlparse(url).path).name or f"file_{i}.wav"
            if not Path(name).suffix:
                name += ".wav"

            dest = out_dir / name
            if dest.exists():
                continue

            r = requests.get(url, timeout=30, stream=True)
            r.raise_for_status()

            with open(dest, "wb") as f:
                for chunk in r.iter_content(8192):
                    if chunk:
                        f.write(chunk)
        except Exception as e:
            print(f"Failed: {url} ({e})")

# ------------------------------
# Helpers
# ------------------------------
def find_audio_files(data_dir: Path):
    for p in data_dir.rglob("*"):
        if p.is_file() and is_audio_file(p):
            yield p

# ------------------------------
# Main
# ------------------------------
def main(
    ref_dir: Path,
    data_dir: Path,
    out_csv: Path,
    *,
    excel: Path | None = None,
    download: bool = False,
    sample_size: int | None = None,
    sample_seed: int | None = None,
    cache_refs: Path | None = None,
    force_rebuild: bool = False,
    parse_lang: bool = False,
):

    print(f"Refs: {ref_dir}")
    print(f"Data: {data_dir}")
    print(f"Out:  {out_csv}")

    if excel and download:
        print("\nDownloading audio from Excel...")
        download_urls_from_excel(
            excel,
            data_dir,
            sample_size=sample_size,
            seed=sample_seed,
        )

    start = time.time()

    print("\nBuilding reference embeddings...")
    refs = build_reference_embeddings(
        ref_dir,
        cache_path=cache_refs,
        force_rebuild=force_rebuild,
    )

    files = list(find_audio_files(data_dir))
    print(f"Found {len(files)} audio files\n")

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    header = ["filename", "predicted_label", "confidence"]
    if parse_lang:
        header.append("language")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for p in tqdm(files, desc="Classifying", unit="file"):
            try:
                # ---------------------------------------------
                # NEW EVENT-BASED FLOW (THIS IS THE FIX)
                # ---------------------------------------------
                events = classify_audio_events(p, refs)

                label, confidence = infer_final_class_from_events(events)

                row = [p.name, label, f"{confidence:.4f}"]

                if parse_lang:
                    lang = parse_language_from_filename(p.name)
                    row.append(lang or "")

                writer.writerow(row)

            except Exception as e:
                print(f"{p.name} → ERROR ({e})")
                writer.writerow([p.name, "ERROR", "0.0"])

    print(f"\nDone in {time.time() - start:.1f}s")

# ------------------------------
# CLI
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--refs", default=str(ROOT / "audio_samples"))
    parser.add_argument("--data", default=str(ROOT / "nomatch_initial"))
    parser.add_argument("--out", default=str(ROOT / "results.csv"))

    parser.add_argument("--excel", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=None)

    parser.add_argument("--cache-refs", default=str(ROOT / "ref_embeddings.pt"))
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--parse-lang", action="store_true")

    args = parser.parse_args()

    main(
        Path(args.refs),
        Path(args.data),
        Path(args.out),
        excel=Path(args.excel) if args.excel else None,
        download=args.download,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        cache_refs=Path(args.cache_refs),
        force_rebuild=args.force_rebuild,
        parse_lang=args.parse_lang,
    )
