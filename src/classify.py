import os
from collections import defaultdict
from pathlib import Path
import torch
from tqdm import tqdm

from src.embedding_generator import EmbeddingGenerator
from src.matcher import AudioSubsetMatcher
from src.audio_utils import load_audio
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

# Classification rules in strict priority order
CLASSIFICATION_RULES = [
    "call picked",
    "BUSY",
    "SWITCHED OFF",
    "Incoming Unavailable",
    "Network Error",
    "Ringing",
    "call dropped off",
    "ERROR",
]

# --------------------------------------------------
# UTILS
# --------------------------------------------------
def is_audio_file(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTS


def load_last_n_seconds(path, seconds=5):
    audio = load_audio(path)
    n_samples = seconds * AUDIO_SR
    if audio.numel() <= n_samples:
        return audio
    return audio[-n_samples:]


def parse_language_from_filename(filename: str) -> str:
    """
    Parse language code from filename.
    Expected format: filename_LANG.ext (e.g., call_EN.wav, audio_FR.mp3)
    
    Args:
        filename: Name of the audio file
    
    Returns:
        Language code (default: "EN" if not found)
    """
    stem = Path(filename).stem
    parts = stem.rsplit('_', 1)
    
    if len(parts) == 2:
        lang_code = parts[1].upper()
        if len(lang_code) == 2:  # Expecting 2-letter language codes
            return lang_code
    
    return "EN"  # Default fallback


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
    matcher = AudioSubsetMatcher()

    best_score = -1.0
    best_cls = None

    for cls, refs in ref_embeddings.items():
        for ref in refs:
            score = matcher.sliding_cosine_similarity(emb, ref)
            if score > best_score:
                best_score = score
                best_cls = cls

    return best_cls, float(best_score)


# --------------------------------------------------
# RULE-BASED CLASSIFIER (MAIN)
# --------------------------------------------------
def classify_audio(path: str | Path, ref_embeddings: dict, threshold: float = 0.4):
    """
    Classify call audio into one of FINAL_CLASSES using rule-based logic.
    
    Priority:
    1. Full audio analysis (call picked, BUSY, SWITCHED OFF, Incoming Unavailable, Network Error)
    2. Last 5 seconds analysis (Ringing, call dropped off)
    3. Full audio ERROR check
    4. Fallback to "wrong"
    
    Args:
        path: Path to audio file
        ref_embeddings: Reference embeddings dict {class_name: [embedding_tensors]}
        threshold: Similarity score threshold (default: 0.4, not used but kept for API compatibility)
    
    Returns:
        tuple: (predicted_label, confidence_score)
    """
    embedder = EmbeddingGenerator()
    path = Path(path)

    # ===============================
    # 1️⃣ FULL AUDIO ANALYSIS
    # ===============================
    full_emb = embedder.get_embedding(str(path))
    full_label, full_score = classify_embedding(full_emb, ref_embeddings)

    # Apply full-audio rules in priority order
    full_audio_rules = [
        "call picked",
        "BUSY",
        "SWITCHED OFF",
        "Incoming Unavailable",
        "Network Error",
    ]

    if full_label in full_audio_rules:
        return full_label, full_score

    # ===============================
    # 2️⃣ LAST 5 SECONDS ANALYSIS
    # ===============================
    audio = load_audio(str(path))
    n_samples = 5 * AUDIO_SR
    if audio.numel() > n_samples:
        last_audio = audio[-n_samples:]
    else:
        last_audio = audio
    
    # Generate embedding for last audio segment
    if last_audio.dim() == 1:
        last_audio = last_audio.unsqueeze(0)
    
    mel = embedder.mel(last_audio)
    mel_db = embedder.db(mel)
    last_emb = mel_db[0].transpose(0, 1)
    last_emb = torch.nn.functional.normalize(last_emb, p=2, dim=1)
    
    last_label, last_score = classify_embedding(last_emb, ref_embeddings)

    # Apply last-5-seconds rules
    last_seconds_rules = [
        "Ringing",
        "call dropped off",
    ]

    if last_label in last_seconds_rules:
        return last_label, last_score

    # ===============================
    # 3️⃣ ERROR CHECK (FULL AUDIO)
    # ===============================
    if full_label == "ERROR":
        return "ERROR", full_score

    # ===============================
    # 4️⃣ FALLBACK
    # ===============================
    # Return best match from either full or last 5 seconds
    return "wrong", max(full_score, last_score)