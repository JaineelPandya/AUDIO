import torch
import torch.nn.functional as F
import torchaudio

from src.config import *
from src.audio_utils import load_audio

class EmbeddingGenerator:
    def __init__(self):
        self.device = torch.device("cpu")

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=AUDIO_SR,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            norm="slaney",
            power=2.0,
        )

        self.db = torchaudio.transforms.AmplitudeToDB()

    def get_embedding(self, path):
        """Load audio from path and return a (T, n_mels) L2-normalized embedding.

        T = number of time-frames, each row is an L2-normalized mel vector.
        Returns (T, n_mels) tensor where T >= 1 (minimum 1 frame)
        """
        audio = load_audio(path)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # (1, n_samples)

        mel = self.mel(audio)  # (1, n_mels, T)
        
        # Ensure minimum length to avoid empty tensors
        if mel.shape[-1] == 0:
            # Return dummy embedding if audio is too short
            return torch.zeros((1, mel.shape[1]), dtype=torch.float32)
        
        mel_db = self.db(mel)  # (1, n_mels, T)
        emb = mel_db[0].transpose(0, 1)  # (T, n_mels)
        
        # Normalize each frame to unit length
        emb = F.normalize(emb, p=2, dim=1)
        return emb