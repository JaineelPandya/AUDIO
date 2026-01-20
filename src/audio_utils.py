import os
import torch
import torchaudio
import librosa 
import numpy as np

# Prefer the soundfile backend when available; guard for older torchaudio versions
try:
    if hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend("soundfile")
except Exception:
    # If setting the backend fails, fall back to torchaudio's default
    pass

from src.config import AUDIO_SR

def load_audio(path):
    """Load audio as a 1-D float32 torch.Tensor (mono) at AUDIO_SR sample rate.

    Tries torchaudio.load first; if that fails (e.g., missing torchcodec), falls back to soundfile.read.
    """
    try:
        waveform, sr = torchaudio.load(path)
    except Exception as exc:
        # Fallback to soundfile (pysoundfile) which is installed via requirements
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            # data: (n_samples, n_channels)
            waveform = torch.from_numpy(data.T)
        except Exception:
            # Re-raise the original exception to preserve context
            raise exc

    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    waveform = waveform.squeeze(0)

    if sr != AUDIO_SR:
        waveform = torchaudio.functional.resample(
            waveform.unsqueeze(0), sr, AUDIO_SR
        ).squeeze(0)

    max_val = waveform.abs().max()
    if max_val > 0:
        waveform = waveform / max_val

    return waveform.float()

def segment_audio(path, top_db=30, min_duration=0.25):
    """
    Split audio into non-silent segments.
    Returns list of (start_sec, end_sec, waveform_tensor).
    """
    try:
        audio = load_audio(path).cpu().numpy()
        sr = AUDIO_SR

        if audio.size == 0:
            return []

        # Ensure audio is 1D
        if audio.ndim > 1:
            audio = audio.flatten()

        # Guard against too-short audio
        if len(audio) < sr // 4:  # Less than 0.25 seconds
            return []

        intervals = librosa.effects.split(audio, top_db=top_db)

        segments = []
        for start, end in intervals:
            dur = (end - start) / sr
            if dur < min_duration:
                continue
            seg = torch.from_numpy(audio[start:end]).float()
            segments.append((start / sr, end / sr, seg))

        return segments
    except Exception as e:
        # Return empty list on any segmentation error instead of crashing
        return []