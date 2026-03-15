"""
GATransformer  —  noise predictor ε^topo_θ for CE2EPlan.

Architecture (Section III-D):
  1. Linear projection of M(x_t), c, and t → 512-dim embeddings
  2. Element-wise sum → unified representation
  3. 4× Transformer encoders
     - Instance Norm (as stated in paper)
     - Multi-head self-attention
     - Feed-forward network + activation + dropout
  4. Fully-connected graph → GAT layer(s)
  5. 3 linear layers: 512 → 256 → 128 → room_features

We implement GAT from scratch (Veličković et al. 2018) to keep the
dependency list minimal. torch_geometric is also supported — see the
note at the bottom.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..config import CE2EPlanConfig


# ------------------------------------------------------------------ #
#  Sinusoidal time embedding (standard in DDPM / DiT)                #
# ------------------------------------------------------------------ #

class SinusoidalPosEmb(nn.Module):
    """Maps integer t → (B, hidden_dim) sinusoidal embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) integer time steps.
        Returns: (B, dim)
        """
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) *
            torch.arange(half, device=device).float() / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)   # (B, dim)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ------------------------------------------------------------------ #
#  Transformer Encoder (with Instance Normalisation per the paper)   #
# ------------------------------------------------------------------ #

class TransformerEncoderLayer(nn.Module):
    """
    One Transformer encoder layer.
    Instance Normalisation is applied instead of Layer Norm as stated
    in the paper ("instance normalization to stabilize the input features").
    """

    def __init__(self, d_model: int, nhead: int,
                 dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.InstanceNorm1d(d_model, affine=True)
        self.attn  = nn.MultiheadAttention(d_model, nhead,
                                           dropout=dropout,
                                           batch_first=True)
        self.norm2 = nn.InstanceNorm1d(d_model, affine=True)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def _inst_norm(self, x: torch.Tensor, norm: nn.InstanceNorm1d) -> torch.Tensor:
        # InstanceNorm1d expects (B, C, L) but our tokens are (B, L, C)
        return norm(x.permute(0, 2, 1)).permute(0, 2, 1)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm Transformer (more stable)
        normed = self._inst_norm(x, self.norm1)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + attn_out

        normed = self._inst_norm(x, self.norm2)
        x = x + self.ffn(normed)
        return x


# ------------------------------------------------------------------ #
#  Graph Attention Network (single layer, Veličković et al. 2018)    #
# ------------------------------------------------------------------ #

class GATLayer(nn.Module):
    """
    Multi-head graph attention layer on a FULLY CONNECTED graph.
    For CE2EPlan every room can attend to every other room, so the
    adjacency matrix is all-ones (minus self-loops handled by concat).

    Input/output: (B, N, in_features) → (B, N, out_features)
    where out_features = num_heads * head_dim.
    """

    def __init__(self, in_features: int, out_features: int,
                 num_heads: int = 8, dropout: float = 0.1,
                 concat: bool = True, negative_slope: float = 0.2):
        super().__init__()
        assert out_features % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = out_features // num_heads
        self.concat    = concat
        self.dropout   = nn.Dropout(dropout)
        self.leaky     = nn.LeakyReLU(negative_slope)

        # Linear transformation for node features
        self.W = nn.Linear(in_features, num_heads * self.head_dim, bias=False)

        # Attention coefficients: a^T [Whi || Whj]  per head
        self.a = nn.Parameter(torch.empty(num_heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, in_features)
        Returns: (B, N, out_features)
        """
        B, N, _ = x.shape
        H = self.num_heads
        D = self.head_dim

        # Project: (B, N, H*D) → (B, N, H, D)
        h = self.W(x).view(B, N, H, D)                          # (B, N, H, D)

        # Compute attention logits:
        # e_ij = LeakyReLU(a^T [h_i || h_j]) for all pairs
        hi = h.unsqueeze(2).expand(-1, -1, N, -1, -1)           # (B, N, N, H, D)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1, -1)           # (B, N, N, H, D)
        e  = torch.cat([hi, hj], dim=-1)                         # (B, N, N, H, 2D)

        # a: (H, 2D) → dot with e along last dim
        a_expand = self.a.view(1, 1, 1, H, 2 * D)
        e_score = self.leaky((e * a_expand).sum(-1))             # (B, N, N, H)

        # Softmax over neighbours (fully connected → all N nodes)
        alpha = torch.softmax(e_score, dim=2)                    # (B, N, N, H)
        alpha = self.dropout(alpha)

        # Aggregate: sum_j alpha_ij * h_j
        # alpha: (B, N, N, H), h: (B, N, H, D)
        h_agg = (alpha.unsqueeze(-1) *
                 hj.permute(0, 1, 2, 3, 4)
                 ).sum(dim=2)                                     # (B, N, H, D)

        if self.concat:
            return h_agg.reshape(B, N, H * D)                   # (B, N, H*D)
        else:
            return h_agg.mean(dim=2)                             # (B, N, D)


# ------------------------------------------------------------------ #
#  GATransformer  (the full noise predictor)                         #
# ------------------------------------------------------------------ #

class GATransformer(nn.Module):
    """
    Full noise predictor ε^topo_θ(M(x_t), t, c).

    Forward returns the predicted noise tensor of shape
    (B, max_rooms, room_features).
    """

    def __init__(self, cfg: CE2EPlanConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.hidden_dim
        R = cfg.max_rooms
        F = cfg.room_features

        # 1. Input projections
        self.proj_x  = nn.Linear(F, D)
        self.proj_c  = nn.Linear(cfg.condition_dim, D)
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        # 2. Transformer encoders
        self.transformer = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=D,
                nhead=cfg.num_attention_heads,
                dim_feedforward=cfg.ffn_dim,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_transformer_layers)
        ])

        # 3. GAT layer(s)
        self.gat_layers = nn.ModuleList()
        for _ in range(cfg.num_gat_layers):
            self.gat_layers.append(
                GATLayer(D, D,
                         num_heads=cfg.num_gat_heads,
                         dropout=cfg.gat_dropout)
            )
        self.gat_norm = nn.LayerNorm(D)

        # 4. Output MLP: 512 → 256 → 128 → room_features
        mlp_layers: list = []
        in_dim = D
        for hidden in cfg.mlp_hidden_dims:
            mlp_layers += [nn.Linear(in_dim, hidden), nn.ReLU()]
            in_dim = hidden
        mlp_layers.append(nn.Linear(in_dim, F))
        self.output_mlp = nn.Sequential(*mlp_layers)

    def forward(self,
                M_xt: torch.Tensor,
                t: torch.Tensor,
                c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            M_xt: (B, max_rooms, room_features)    masked noisy sample
            t:    (B,)                              time step indices
            c:    (B, max_rooms, condition_dim)     boundary + entrance

        Returns:
            eps_pred: (B, max_rooms, room_features)
        """
        # Project all inputs to D-dim
        x_emb = self.proj_x(M_xt)                          # (B, R, D)
        c_emb = self.proj_c(c)                              # (B, R, D)
        t_emb = self.time_emb(t)                            # (B, D)
        t_emb = t_emb.unsqueeze(1).expand(-1, M_xt.shape[1], -1)  # (B, R, D)

        # Element-wise sum (Sec. III-D)
        feat = x_emb + c_emb + t_emb                       # (B, R, D)

        # Transformer encoders
        for layer in self.transformer:
            feat = layer(feat)                              # (B, R, D)

        # GAT on fully connected graph
        gat_out = feat
        for gat in self.gat_layers:
            gat_out = gat(gat_out)                          # (B, R, D)
        gat_out = self.gat_norm(gat_out + feat)             # residual + norm

        # Output projection
        eps_pred = self.output_mlp(gat_out)                 # (B, R, F)
        return eps_pred