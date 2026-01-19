import torch
import torch.nn.functional as F

class AudioSubsetMatcher:
    def sliding_cosine_similarity(self, big_emb, small_emb):
        """Compute the sliding average cosine similarity between two sequences of frame embeddings.

        big_emb: (T_big, D)
        small_emb: (T_small, D)

        Returns the maximum average cosine across all alignments (scalar between -1 and 1).
        """
        T_big, _ = big_emb.shape
        T_small, _ = small_emb.shape

        if T_small > T_big or T_small == 0 or T_big == 0:
            return 0.0

        # Prepare tensors for conv1d: input shape (N=1, C=D, L=T_big)
        big = big_emb.T.unsqueeze(0)
        # Kernel shape (out_channels=1, in_channels=D, kernel_size=T_small)
        weight = small_emb.T.unsqueeze(0) / float(T_small)

        with torch.no_grad():
            scores = F.conv1d(big, weight).squeeze()

        if scores.numel() == 0:
            return 0.0

        max_score = float(scores.max().item())
        # numerical safety: cosine averages should be in [-1, 1]
        return max(-1.0, min(1.0, max_score))