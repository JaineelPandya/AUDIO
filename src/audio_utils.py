import os
import torch
import torchaudio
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
