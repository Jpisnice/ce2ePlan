"""
Diffusion (DDPM) scheduler for CE2EPlan.
Implements Eqs. (1)–(3) from the paper (Ho et al. 2020 backbone).
"""

import math
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def get_beta_schedule(schedule: str, num_steps: int,
                      beta_start: float, beta_end: float) -> torch.Tensor:
    """Return a 1-D tensor of noise variances β_1 … β_T."""
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64)
    elif schedule == "cosine":
        # Nichol & Dhariwal (2021) cosine schedule
        steps = num_steps + 1
        t = torch.linspace(0, num_steps, steps, dtype=torch.float64) / num_steps
        alpha_bar = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        return betas.clamp(0, 0.999)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule}")


class DDPMScheduler:
    """
    DDPM noise scheduler.

    Notation follows the paper:
      α_t = 1 - β_t
      ᾱ_t = ∏_{s=1}^t α_s   (cumulative data preservation)

    Forward process q(x_t | x_0):
      x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε    Eq. (1)

    Reverse step (mean only, σ_t z is added by the caller):
      x_{t-1} = 1/sqrt(α_t) * (x_t - (1-α_t)/sqrt(1-ᾱ_t) * ε_θ)  Eq. (2)
    """

    def __init__(self, num_steps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02, beta_schedule: str = "linear"):
        self.num_steps = num_steps

        betas = get_beta_schedule(beta_schedule, num_steps, beta_start, beta_end)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)

        # Register as buffers (will be moved with .to(device))
        self.register("betas", betas.float())
        self.register("alphas", alphas.float())
        self.register("alpha_bar", alpha_bar.float())
        self.register("alpha_bar_prev", alpha_bar_prev.float())
        self.register("sqrt_alpha_bar", alpha_bar.sqrt().float())
        self.register("sqrt_one_minus_alpha_bar", (1.0 - alpha_bar).sqrt().float())
        # σ_t = sqrt(β_t)  (simplified posterior variance)
        self.register("sigma", betas.sqrt().float())

    def register(self, name: str, val: torch.Tensor):
        setattr(self, name, val)

    def to(self, device):
        for attr in ["betas", "alphas", "alpha_bar", "alpha_bar_prev",
                     "sqrt_alpha_bar", "sqrt_one_minus_alpha_bar", "sigma"]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    # ------------------------------------------------------------------ #
    #  Forward process                                                    #
    # ------------------------------------------------------------------ #
    def add_noise(self, x0: torch.Tensor, t: torch.Tensor,
                  noise: Optional[torch.Tensor] = None
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample x_t ~ q(x_t | x_0) using Eq. (1):
            x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε

        Args:
            x0:    (B, max_rooms, room_features)  clean data
            t:     (B,)  integer time steps in [0, T-1]
            noise: optional pre-sampled ε

        Returns:
            xt, noise
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ab = self.sqrt_alpha_bar[t]            # (B,)
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t]  # (B,)

        # Broadcast to match x0 shape: (B, rooms, features)
        while sqrt_ab.dim() < x0.dim():
            sqrt_ab = sqrt_ab.unsqueeze(-1)
            sqrt_1mab = sqrt_1mab.unsqueeze(-1)

        xt = sqrt_ab * x0 + sqrt_1mab * noise
        return xt, noise

    # ------------------------------------------------------------------ #
    #  Reverse step                                                       #
    # ------------------------------------------------------------------ #
    def step(self, xt: torch.Tensor, t: torch.Tensor,
             eps_pred: torch.Tensor,
             add_noise: bool = True) -> torch.Tensor:
        """
        One reverse denoising step (Eq. 2):
            x_{t-1} = 1/√α_t * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_θ) + σ_t * z

        Args:
            xt:       (B, rooms, features)
            t:        (B,)  current time step
            eps_pred: (B, rooms, features)  predicted noise
            add_noise: whether to add σ_t*z (False at t=0)

        Returns:
            x_{t-1}  (B, rooms, features)
        """
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bar[t]
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t]
        sigma_t = self.sigma[t]

        # Broadcast
        def bc(v):
            while v.dim() < xt.dim():
                v = v.unsqueeze(-1)
            return v

        alpha_t = bc(alpha_t)
        sqrt_1mab = bc(sqrt_1mab)
        sigma_t = bc(sigma_t)

        coeff = (1.0 - alpha_t) / sqrt_1mab
        mean = (1.0 / alpha_t.sqrt()) * (xt - coeff * eps_pred)

        if add_noise:
            z = torch.randn_like(xt)
            return mean + sigma_t * z
        else:
            return mean

    # ------------------------------------------------------------------ #
    #  Predict x0 from (x_t, ε_θ)  — used in geometry losses            #
    # ------------------------------------------------------------------ #
    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor,
                   eps_pred: torch.Tensor) -> torch.Tensor:
        """
        Rewrite Eq. (1) to get x̃_0 = (x_t - √(1-ᾱ_t)*ε_θ) / √ᾱ_t
        Used in Eq. (6) of the paper.
        """
        sqrt_ab = self.sqrt_alpha_bar[t]
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t]

        def bc(v):
            while v.dim() < xt.dim():
                v = v.unsqueeze(-1)
            return v

        return (xt - bc(sqrt_1mab) * eps_pred) / bc(sqrt_ab)

    # ------------------------------------------------------------------ #
    #  Full reverse loop for inference                                    #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, model, condition: torch.Tensor,
               mask_cond: torch.Tensor, x0_known: torch.Tensor,
               device: torch.device,
               diversity_alpha: float = 0.0) -> torch.Tensor:
        """
        Full DDPM reverse chain: xT → x0.

        Args:
            model:       CE2EPlan noise predictor callable
                         signature: (M_xt, t, c) → eps_pred
            condition:   (B, max_rooms, condition_dim) boundary+entrance
            mask_cond:   (B, max_rooms, room_features)  Maskcond
            x0_known:    (B, max_rooms, room_features)  known entries (for partial)
            device:      torch device
            diversity_alpha: injects extra noise per Eq. (11)

        Returns:
            x0_pred:  (B, max_rooms, room_features)
        """
        B = condition.shape[0]
        R = model.config.max_rooms
        F_ = model.config.room_features

        xt = torch.randn(B, R, F_, device=device)

        for i in reversed(range(self.num_steps)):
            t_tensor = torch.full((B,), i, device=device, dtype=torch.long)

            # Apply masking: Eq. from Sec. III-C
            M_xt = xt * mask_cond + x0_known * (1.0 - mask_cond)

            eps_pred = model(M_xt, t_tensor, condition)
            add_noise = (i > 0)
            xt = self.step(xt, t_tensor, eps_pred, add_noise=add_noise)

            # Diversity injection (Eq. 11)
            if diversity_alpha > 0 and i > 0:
                xnoise = torch.randn_like(xt)
                xt = xt + diversity_alpha * (i / self.num_steps) * xnoise
                # Re-apply masking to keep user constraints
                xt = xt * mask_cond + x0_known * (1.0 - mask_cond)

        # Final clamp: data was normalised to [-1,1]
        return xt.clamp(-1.0, 1.0)