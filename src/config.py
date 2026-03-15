"""
CE2EPlan Configuration
Paper: "Directly from Alpha to Omega: Controllable End-to-End Vector Floor Plan Generation"
Wang & Pajarola, IEEE TVCG 2026
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional
import json
import yaml


@dataclass
class CE2EPlanConfig:
    # ------------------------------------------------------------------ #
    #  Data representation (Section III-A)                                #
    # ------------------------------------------------------------------ #
    max_rooms: int = 8              # Maximum rooms per floor plan (RPLAN)
    room_features: int = 6          # [is_room, type, x, y, w, h]
    max_boundary_corners: int = 40  # Max corners per boundary polygon
    entrance_corners: int = 4       # Entrance always has 4 corners
    num_room_types: int = 6         # 1=living, 2=bedroom, 3=kitchen,
                                    # 4=bathroom, 5=balcony, 6=storage

    # Derived: boundary dim per room replica = 40*2=80, entrance=4*2=8
    boundary_input_dim: int = 80    # 40 corners × 2 coords
    entrance_input_dim: int = 8     # 4 corners × 2 coords
    condition_dim: int = 88         # boundary_input_dim + entrance_input_dim

    # ------------------------------------------------------------------ #
    #  GATransformer (Section III-D)                                      #
    # ------------------------------------------------------------------ #
    hidden_dim: int = 512
    num_transformer_layers: int = 4
    num_attention_heads: int = 8
    ffn_dim: int = 2048             # Feed-forward hidden dim
    dropout: float = 0.1

    # Graph Attention Network
    num_gat_layers: int = 1
    num_gat_heads: int = 8
    gat_dropout: float = 0.1

    # Output projection layers: 512 → 256 → 128 → room_features
    mlp_hidden_dims: Tuple[int, ...] = (256, 128)

    # ------------------------------------------------------------------ #
    #  Diffusion (Section III-B)                                          #
    # ------------------------------------------------------------------ #
    num_diffusion_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = "linear"   # "linear" or "cosine"

    # ------------------------------------------------------------------ #
    #  Multi-condition masking (Section III-C)                            #
    # ------------------------------------------------------------------ #
    # Probability of sampling each mode per training batch
    mode_probs: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
    # Modepart: uniform random partial-fill fraction range
    partial_fill_min: float = 0.1
    partial_fill_max: float = 0.9

    # ------------------------------------------------------------------ #
    #  Geometry-enhanced losses (Section III-E)                           #
    # ------------------------------------------------------------------ #
    lambda1: float = 1.0   # weight for L_alignGT
    lambda2: float = 0.5   # weight for L_alignbound
    lambda3: float = 0.5   # weight for L_alignneigh
    gap_threshold: float = 0.05  # distance threshold d for Gap(·)

    # ------------------------------------------------------------------ #
    #  Diversity noise injection (Section IV-E-1)                         #
    # ------------------------------------------------------------------ #
    diversity_noise_alpha: float = 0.1  # α in Eq. (11)

    # ------------------------------------------------------------------ #
    #  Training                                                           #
    # ------------------------------------------------------------------ #
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 300
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    ema_decay: float = 0.9999       # Exponential moving average of weights
    seed: int = 42
    num_workers: int = 4

    # ------------------------------------------------------------------ #
    #  HuggingFace Hub                                                    #
    # ------------------------------------------------------------------ #
    hf_repo_id: str = "ce2eplan/ce2eplan-rplan"
    hf_model_card_tags: Tuple[str, ...] = (
        "floor-plan-generation",
        "diffusion",
        "architecture",
        "graph-neural-network",
        "pytorch",
    )
    # Push checkpoints / inference artifacts to HF after training (requires HF_TOKEN)
    hf_push_checkpoints: bool = False
    # If True, only push inference-ready model (pytorch_model.bin + config); else also push checkpoint_*.pt
    hf_push_best_only: bool = True

    # ------------------------------------------------------------------ #
    #  Inference                                                          #
    # ------------------------------------------------------------------ #
    inference_steps: int = 1000     # Can be reduced with DDIM
    use_diversity_noise: bool = False

    def to_dict(self):
        return asdict(self)

    def save_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_yaml(self, path: str):
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    @classmethod
    def from_dict(cls, d: dict) -> "CE2EPlanConfig":
        # Convert list → tuple for tuple fields
        for k, v in d.items():
            if isinstance(v, list):
                d[k] = tuple(v)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_json(cls, path: str) -> "CE2EPlanConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_yaml(cls, path: str) -> "CE2EPlanConfig":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))