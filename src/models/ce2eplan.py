"""
CE2EPlan  —  top-level model combining GATransformer + DDPM.

This module is what you load/save, push to the HuggingFace Hub,
and call for both training and inference.
"""

import torch
import torch.nn as nn
from typing import Optional

from ..config import CE2EPlanConfig
from ..diffusion import DDPMScheduler
from ..masking import apply_mask, Mode, build_mask
from ..losses import combined_loss
from .gatransformer import GATransformer


class CE2EPlan(nn.Module):
    """
    Controllable End-to-End Vector Floor Plan Generation via diffusion.

    Usage (training):
        model = CE2EPlan(config)
        loss_dict = model.training_step(x0, boundary, entrance)

    Usage (inference):
        rooms = model.generate(boundary, entrance, mode=Mode.AUTO)
    """

    def __init__(self, config: CE2EPlanConfig):
        super().__init__()
        self.config = config
        self.noise_predictor = GATransformer(config)
        self.scheduler = DDPMScheduler(
            num_steps=config.num_diffusion_steps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
        )

    # ------------------------------------------------------------------ #
    #  Condition preparation                                              #
    # ------------------------------------------------------------------ #

    def build_condition(self, boundary: torch.Tensor,
                        entrance: torch.Tensor) -> torch.Tensor:
        """
        Concatenate boundary and entrance into the condition tensor c.

        boundary: (B, max_rooms, 80)   — normalised to [-1, 1]
        entrance: (B, max_rooms, 8)    — normalised to [-1, 1]
        Returns:  (B, max_rooms, 88)
        """
        return torch.cat([boundary, entrance], dim=-1)

    # ------------------------------------------------------------------ #
    #  Training step                                                      #
    # ------------------------------------------------------------------ #

    def training_step(self,
                      x0: torch.Tensor,
                      boundary: torch.Tensor,
                      entrance: torch.Tensor,
                      mask_cond: Optional[torch.Tensor] = None,
                      use_boundary: bool = True) -> dict:
        """
        One training step (Eqs. 1–4, 7–10).

        Args:
            x0:       (B, max_rooms, room_features)   clean floor plan data
            boundary: (B, max_rooms, 80)               boundary corners
            entrance: (B, max_rooms, 8)                entrance corners
            mask_cond:(B, max_rooms, room_features)    Maskcond; if None,
                      caller should use sample_random_mode() to get one.
            use_boundary: False for boundary-unconstrained training.

        Returns:
            dict with individual and total losses.
        """
        device = x0.device
        B = x0.shape[0]

        # Build condition
        c = self.build_condition(boundary, entrance)   # (B, R, 88)

        # If boundary-unconstrained, zero out the condition
        if not use_boundary:
            c = torch.zeros_like(c)

        # Sample random time steps
        t = torch.randint(0, self.config.num_diffusion_steps,
                          (B,), device=device)

        # Forward diffusion: add noise (Eq. 1)
        noise = torch.randn_like(x0)
        xt, _ = self.scheduler.add_noise(x0, t, noise=noise)

        # Default mask: all-ones (Modeauto) if not provided
        if mask_cond is None:
            mask_cond = torch.ones_like(x0)

        # Apply masking: M(x_t) = x_t · Mask + x_0 · (1−Mask)
        M_xt = apply_mask(xt, x0, mask_cond)

        # Predict noise (Eq. 4)
        eps_pred = self.noise_predictor(M_xt, t, c)

        # Diffusion loss: only on free dimensions
        diff_loss = (((eps_pred - noise) ** 2) * mask_cond).sum() / \
                    mask_cond.sum().clamp(min=1)

        # Predict x0 (Eq. 6) for geometry losses
        x0_pred = self.scheduler.predict_x0(M_xt, t, eps_pred)

        # Combined loss (Eq. 10)
        losses = combined_loss(
            diffusion_loss=diff_loss,
            x0_pred=x0_pred,
            x0_true=x0,
            mask_cond=mask_cond,
            boundary=c,
            lambda1=self.config.lambda1,
            lambda2=self.config.lambda2,
            lambda3=self.config.lambda3,
            gap_threshold=self.config.gap_threshold,
            use_boundary=use_boundary,
        )
        return losses

    # ------------------------------------------------------------------ #
    #  Inference / generation                                             #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate(self,
                 boundary: torch.Tensor,
                 entrance: torch.Tensor,
                 mode: Mode = Mode.AUTO,
                 x0_partial: Optional[torch.Tensor] = None,
                 mask_cond: Optional[torch.Tensor] = None,
                 use_boundary: bool = True,
                 use_diversity_noise: bool = False) -> torch.Tensor:
        """
        Generate floor plans.

        Args:
            boundary:   (B, max_rooms, 80)
            entrance:   (B, max_rooms, 8)
            mode:       one of Mode.{AUTO, TYPE, TYPE_LOC, PARTIAL}
            x0_partial: (B, max_rooms, room_features)
                        known/fixed entries for conditioned modes.
                        For Modeauto, pass zeros (will be masked out).
            mask_cond:  optional pre-built Maskcond; if None it is built
                        automatically from `mode` and `x0_partial`.
            use_boundary: False for boundary-unconstrained generation.
            use_diversity_noise: enables Eq. (11) diversity injection.

        Returns:
            rooms: (B, max_rooms, room_features)  normalised to [-1, 1]
        """
        device = boundary.device
        B = boundary.shape[0]
        R = self.config.max_rooms
        F = self.config.room_features

        c = self.build_condition(boundary, entrance)
        if not use_boundary:
            c = torch.zeros_like(c)

        if x0_partial is None:
            x0_partial = torch.zeros(B, R, F, device=device)

        if mask_cond is None:
            mask_cond = build_mask(
                mode=mode,
                batch_size=B,
                max_rooms=R,
                room_features=F,
                x0=x0_partial,
                device=device,
            )

        diversity_alpha = (self.config.diversity_noise_alpha
                           if use_diversity_noise else 0.0)

        # Wrap the noise predictor to match scheduler.sample() signature
        class _Wrapper:
            def __init__(self_, cfg):
                self_.config = cfg

            def __call__(self_, M_xt, t_tensor, c_tensor):
                return self.noise_predictor(M_xt, t_tensor, c_tensor)

        wrapper = _Wrapper(self.config)

        rooms = self.scheduler.sample(
            model=wrapper,
            condition=c,
            mask_cond=mask_cond,
            x0_known=x0_partial,
            device=device,
            diversity_alpha=diversity_alpha,
        )
        return rooms

    # ------------------------------------------------------------------ #
    #  HuggingFace Hub helpers                                           #
    # ------------------------------------------------------------------ #

    def save_pretrained(self, save_directory: str):
        """Save model weights + config to a local directory."""
        import os, json
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(),
                   os.path.join(save_directory, "pytorch_model.bin"))
        self.config.save_json(os.path.join(save_directory, "config.json"))
        print(f"Model saved to {save_directory}")

    @classmethod
    def from_pretrained(cls, model_path_or_repo: str,
                        device: Optional[torch.device] = None) -> "CE2EPlan":
        """
        Load from a local directory or HuggingFace Hub repo.

        model_path_or_repo: local path  OR  "username/repo-name"
        """
        import os
        from huggingface_hub import hf_hub_download

        if os.path.isdir(model_path_or_repo):
            config_path = os.path.join(model_path_or_repo, "config.json")
            weights_path = os.path.join(model_path_or_repo, "pytorch_model.bin")
        else:
            config_path  = hf_hub_download(model_path_or_repo, "config.json")
            weights_path = hf_hub_download(model_path_or_repo, "pytorch_model.bin")

        config = CE2EPlanConfig.from_json(config_path)
        model  = cls(config)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        return model

    def push_to_hub(self, repo_id: str, token: Optional[str] = None,
                    commit_message: str = "Upload CE2EPlan model"):
        """
        Push model + config to the HuggingFace Hub.

        Args:
            repo_id: "username/repo-name"
            token:   HF write token (or set HF_TOKEN env var)
        """
        import tempfile
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id, exist_ok=True, token=token)

        with tempfile.TemporaryDirectory() as tmpdir:
            self.save_pretrained(tmpdir)
            self._write_model_card(tmpdir, repo_id)
            api.upload_folder(
                folder_path=tmpdir,
                repo_id=repo_id,
                token=token,
                commit_message=commit_message,
            )
        print(f"Model pushed to https://huggingface.co/{repo_id}")

    @staticmethod
    def _write_model_card(directory: str, repo_id: str):
        card = f"""---
language: en
tags:
  - floor-plan-generation
  - diffusion
  - architecture
  - graph-neural-network
  - pytorch
license: mit
---

# CE2EPlan

**Controllable End-to-End Vector Floor Plan Generation**

> Wang & Pajarola, IEEE TVCG 2026

## Usage

```python
from ce2eplan import CE2EPlan
from ce2eplan.masking import Mode

model = CE2EPlan.from_pretrained("{repo_id}")
rooms = model.generate(boundary, entrance, mode=Mode.AUTO)
```

## Modes

| Mode | Description |
|------|-------------|
| `Mode.AUTO` | Fully automatic — boundary only |
| `Mode.TYPE` | Room types provided by user |
| `Mode.TYPE_LOC` | Room types + locations provided |
| `Mode.PARTIAL` | Partial layout — model completes it |
"""
        with open(f"{directory}/README.md", "w") as f:
            f.write(card)