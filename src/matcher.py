import torch
import torch.nn.functional as F

class AudioSubsetMatcher:
    def sliding_cosine_similarity(self, big_emb, small_emb):
        """Compute the sliding average cosine similarity between two sequences of frame embeddings.

        big_emb: (T_big, D)
        small_emb: (T_small, D)

        Returns the maximum average cosine across all alignments scaled to [0, 1].
        """
        # Handle edge cases
        if big_emb is None or small_emb is None:
            return 0.0
        
        if big_emb.numel() == 0 or small_emb.numel() == 0:
            return 0.0

        T_big, D_big = big_emb.shape
        T_small, D_small = small_emb.shape

        # Dimension mismatch or invalid sequence length
        if D_big != D_small or T_small > T_big or T_small == 0 or T_big == 0:
            return 0.0

        # Prepare tensors for conv1d: input shape (N=1, C=D, L=T_big)
        big = big_emb.T.unsqueeze(0)  # (1, D, T_big)
        # Kernel shape (out_channels=1, in_channels=D, kernel_size=T_small)
        weight = small_emb.T.unsqueeze(0) / float(T_small)  # (1, D, T_small)

        with torch.no_grad():
            # Output shape: (1, 1, T_big - T_small + 1)
            scores = F.conv1d(big, weight)
            scores = scores.squeeze()  # Remove single dimensions
        
        # Handle case where conv1d output is 1D (scalar or single value)
        if scores.dim() == 0:
            raw_score = float(scores.item())
        elif scores.numel() > 0:
            raw_score = float(scores.max().item())
        else:
            return 0.0

        # Scale from [-1, 1] to [0, 1] range for better interpretability
        # raw_score in [-1, 1] -> scaled_score in [0, 1]
        scaled_score = (raw_score + 1.0) / 2.0
        
        # numerical safety: ensure we stay within bounds
        return max(0.0, min(1.0, scaled_score))