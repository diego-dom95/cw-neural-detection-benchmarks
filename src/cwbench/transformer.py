import torch
from torch import nn


class PatchEncoder(nn.Module):
    """Patch projection, encoder and head for the paper's six-channel ViT-BASE."""

    def __init__(self, time_bins: int, frequency_bins: int) -> None:
        super().__init__()
        self.time_bins = time_bins
        self.frequency_bins = frequency_bins
        tokens = (time_bins // 2) * ((frequency_bins - 4) // 2 + 1)
        self.unfold = nn.Unfold(kernel_size=(2, 4), stride=(2, 2))
        self.patch_embedding = nn.Linear(6 * 2 * 4, 512)
        self.position_embedding = nn.Parameter(torch.empty(1, tokens, 512))
        layer = nn.TransformerEncoderLayer(
            d_model=512, nhead=16, dim_feedforward=256, dropout=0.0,
            activation="gelu", layer_norm_eps=1e-6, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=4, norm=nn.LayerNorm(512, eps=1e-6), enable_nested_tensor=False,
        )
        self.output = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.patch_embedding.weight, std=0.02)
        nn.init.zeros_(self.patch_embedding.bias)
