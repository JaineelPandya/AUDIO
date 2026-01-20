from pathlib import Path
from collections import defaultdict
import torch

from src.embedding_generator import EmbeddingGenerator
from src.matcher import AudioSubsetMatcher
from src.audio_utils import load_audio, segment_audio
from src.config import AUDIO_SR

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------
AUDIO_EXTS = {".wav", ".flac", ".mp3"}

FINAL_CLASSES = [
    "call picked",
    "BUSY",
    "SWITCHED OFF",
    "Incoming Unavailable",
    "Network Error",
    "Ringing",
    "call dropped off",
    "ERROR",
    "wrong",
]

# --------------------------------------------------
# UTILS
# --------------------------------------------------
def is_audio_file(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTS


def parse_language_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.rsplit('_', 1)
    if len(parts) == 2 and len(parts[1]) == 2:
        return parts[1].upper()
    return "EN"


# --------------------------------------------------
# REFERENCE EMBEDDINGS
# --------------------------------------------------
def save_reference_embeddings(refs: dict, cache_path: Path):
    torch.save(dict(refs), str(cache_path))


def load_reference_embeddings(cache_path: Path) -> dict:
    return torch.load(str(cache_path), weights_only=False)


def build_reference_embeddings(ref_dir: str | Path,
                               cache_path: str | Path = None,
                               force_rebuild=False):
    ref_dir = Path(ref_dir)

    if cache_path and Path(cache_path).exists() and not force_rebuild:
        return load_reference_embeddings(cache_path)

    embedder = EmbeddingGenerator()
    refs = defaultdict(list)

    for cls_dir in ref_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        for f in cls_dir.iterdir():
            if is_audio_file(f):
                refs[cls_dir.name].append(
                    embedder.get_embedding(str(f))
                )

    if cache_path:
        save_reference_embeddings(refs, cache_path)

    return refs


# --------------------------------------------------
# LOW-LEVEL SIMILARITY MATCH
# --------------------------------------------------
def classify_embedding(emb, ref_embeddings):
    if not ref_embeddings or emb is None or emb.numel() == 0:
        return None, 0.0

    matcher = AudioSubsetMatcher()
    best_score = -1.0
    best_cls = None

    for cls, refs in ref_embeddings.items():
        for ref in refs:
            if ref is None or ref.numel() == 0:
                continue
            score = matcher.sliding_cosine_similarity(emb, ref)
            if score > best_score:
                best_score = score
                best_cls = cls

    return best_cls, float(best_score) if best_cls else 0.0


# ==================================================
# ❌ OLD SINGLE-AUDIO CLASSIFIER (KEPT FOR COMPARISON)
# ==================================================
def classify_audio(path: str | Path, ref_embeddings: dict, threshold: float = 0.4):
    embedder = EmbeddingGenerator()
    path = Path(path)

    full_emb = embedder.get_embedding(str(path))
    full_label, full_score = classify_embedding(full_emb, ref_embeddings)

    if full_label in {
        "call picked",
        "BUSY",
        "SWITCHED OFF",
        "Incoming Unavailable",
        "Network Error",
    }:
        return full_label, full_score

    audio = load_audio(str(path))
    last_audio = audio[-5 * AUDIO_SR:] if audio.numel() > 5 * AUDIO_SR else audio

    if last_audio.dim() == 1:
        last_audio = last_audio.unsqueeze(0)

    mel = embedder.mel(last_audio)
    if mel.shape[-1] == 0:
        return "wrong", 0.0

    mel_db = embedder.db(mel)
    last_emb = torch.nn.functional.normalize(
        mel_db[0].transpose(0, 1), p=2, dim=1
    )

    last_label, last_score = classify_embedding(last_emb, ref_embeddings)

    if last_label in {"Ringing", "call dropped off"}:
        return last_label, last_score

    if full_label == "ERROR":
        return "ERROR", full_score

    return full_label or "wrong", max(full_score, last_score)


# ==================================================
# ✅ NEW EVENT-BASED CLASSIFIER (THIS IS USED NOW)
# ==================================================
def classify_audio_events(path: Path, ref_embeddings: dict):
    """
    Convert ONE audio file into a SEQUENCE of EVENTS.
    Example output:
    ["RINGING_TONE", "SPEECH", "BUSY_TONE"]
    """

    embedder = EmbeddingGenerator()
    events = []

    segments = segment_audio(path)
    if not segments:
        return events

    for _, _, segment in segments:
        if segment.numel() == 0:
            continue

        segment = segment.unsqueeze(0)
        mel = embedder.mel(segment)
        if mel.shape[-1] == 0:
            continue

        mel_db = embedder.db(mel)
        emb = torch.nn.functional.normalize(
            mel_db[0].transpose(0, 1), p=2, dim=1
        )

        label, score = classify_embedding(emb, ref_embeddings)

        # 🔑 Map reference labels → EVENTS
        # IMPORTANT: Don't map call dropped off to BUSY_TONE - keep it separate
        if label == "Ringing":
            events.append("RINGING_TONE")
        elif label == "BUSY":
            events.append("BUSY_TONE")
        elif label == "call picked":
            events.append("SPEECH")
        # call dropped off should be detected separately, not confused with BUSY
        elif label == "call dropped off":
            events.append("CALL_DROPPED_EVENT")

    return events
