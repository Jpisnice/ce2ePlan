"""
Training loop for CE2EPlan (Section IV, training setup).

Features:
  - Exponential moving average (EMA) of weights
  - Mixed-precision (fp16) via torch.amp
  - Gradient clipping
  - Warmup + cosine LR schedule
  - HuggingFace Accelerate for multi-GPU
  - Logging every N steps; checkpoint saving
"""

import os
import copy
import math
import time
import json
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from typing import Optional
from tqdm import tqdm

from ..config import CE2EPlanConfig
from ..models.ce2eplan import CE2EPlan
from ..data.dataset import build_dataloader
from ..masking import sample_random_mode


# ------------------------------------------------------------------ #
#  EMA helper                                                         #
# ------------------------------------------------------------------ #

class EMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: CE2EPlan, decay: float = 0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model: CE2EPlan):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k] = (self.decay * self.shadow[k] +
                                  (1.0 - self.decay) * v)

    def apply(self, model: CE2EPlan):
        """Copy EMA weights into model (in-place, for inference)."""
        model.load_state_dict(self.shadow)


# ------------------------------------------------------------------ #
#  LR schedule                                                        #
# ------------------------------------------------------------------ #

def get_lr_scheduler(optimizer, warmup_steps: int,
                     total_steps: int, min_lr_ratio: float = 0.1):
    """Warmup + cosine decay schedule."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------------------------------------------------ #
#  Trainer                                                            #
# ------------------------------------------------------------------ #

class CE2EPlanTrainer:
    """
    Self-contained trainer for CE2EPlan.

    Basic usage:
        trainer = CE2EPlanTrainer(config, data_root="path/to/rplan")
        trainer.train()

    After training:
        trainer.model.push_to_hub("username/ce2eplan-rplan")
    """

    def __init__(self,
                 config: CE2EPlanConfig,
                 data_root: str,
                 output_dir: str = "outputs/",
                 use_boundary: bool = True,
                 resume_from: Optional[str] = None):

        self.config = config
        self.output_dir = output_dir
        self.use_boundary = use_boundary
        os.makedirs(output_dir, exist_ok=True)

        # Seed
        torch.manual_seed(config.seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on: {self.device}")

        # Model
        self.model = CE2EPlan(config).to(self.device)
        self.ema   = EMA(self.model, config.ema_decay)

        # Move scheduler buffers to device
        self.model.scheduler.to(self.device)

        # Data
        self.train_loader = build_dataloader(
            data_root, split="train",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )
        self.val_loader = build_dataloader(
            data_root, split="val",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        # Optimiser
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        total_steps = config.num_epochs * len(self.train_loader)
        self.scheduler_lr = get_lr_scheduler(
            self.optimizer, config.warmup_steps, total_steps
        )

        # Mixed precision
        self.scaler = GradScaler(
            device_type=self.device.type,
            enabled=(self.device.type == "cuda"),
        )

        # Resume
        self.global_step = 0
        self.start_epoch = 0
        if resume_from:
            self._load_checkpoint(resume_from)

    # ------------------------------------------------------------------ #
    #  Core training step                                                 #
    # ------------------------------------------------------------------ #

    def _step(self, batch: dict) -> dict:
        x0      = batch["rooms"].to(self.device)
        boundary = batch["boundary"].to(self.device)
        entrance = batch["entrance"].to(self.device)

        B = x0.shape[0]

        # Sample a random interaction mode for each sample in the batch
        mask_cond = sample_random_mode(
            batch_size=B,
            mode_probs=self.config.mode_probs,
            partial_fill_min=self.config.partial_fill_min,
            partial_fill_max=self.config.partial_fill_max,
            x0=x0,
            max_rooms=self.config.max_rooms,
            room_features=self.config.room_features,
            device=self.device,
        )

        with autocast(
            device_type=self.device.type,
            enabled=(self.device.type == "cuda"),
        ):
            losses = self.model.training_step(
                x0=x0,
                boundary=boundary,
                entrance=entrance,
                mask_cond=mask_cond,
                use_boundary=self.use_boundary,
            )

        return losses

    # ------------------------------------------------------------------ #
    #  Train epoch                                                        #
    # ------------------------------------------------------------------ #

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        pbar = tqdm(self.train_loader,
                    desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
                    leave=False)

        for batch in pbar:
            if batch is None:
                continue

            self.optimizer.zero_grad()
            losses = self._step(batch)
            loss   = losses["loss_total"]

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler_lr.step()
            self.ema.update(self.model)

            total_loss += loss.item()
            n_batches  += 1
            self.global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })

        return total_loss / max(1, n_batches)

    # ------------------------------------------------------------------ #
    #  Validation                                                         #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.val_loader:
            if batch is None:
                continue
            losses = self._step(batch)
            total_loss += losses["loss_total"].item()
            n_batches  += 1

        return total_loss / max(1, n_batches)

    # ------------------------------------------------------------------ #
    #  Main training loop                                                 #
    # ------------------------------------------------------------------ #

    def train(self):
        log = []
        best_val = float("inf")

        for epoch in range(self.start_epoch, self.config.num_epochs):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            val_loss   = self.validate()
            elapsed    = time.time() - t0

            entry = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "elapsed_s": elapsed,
            }
            log.append(entry)
            print(f"Epoch {epoch+1:3d} | "
                  f"train={train_loss:.4f}  val={val_loss:.4f}  "
                  f"time={elapsed:.0f}s")

            # Save checkpoint
            self._save_checkpoint(epoch, val_loss)

            if val_loss < best_val:
                best_val = val_loss
                self._save_checkpoint(epoch, val_loss, tag="best")

        # Save training log
        with open(os.path.join(self.output_dir, "train_log.json"), "w") as f:
            json.dump(log, f, indent=2)

        print(f"\nTraining complete. Best val loss: {best_val:.4f}")

        # Push to HuggingFace Hub if configured
        if self.config.hf_push_checkpoints:
            self._push_to_hub()

    # ------------------------------------------------------------------ #
    #  Checkpointing                                                      #
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, epoch: int, val_loss: float,
                         tag: Optional[str] = None):
        name = f"checkpoint_epoch{epoch+1}.pt" if tag is None else f"checkpoint_{tag}.pt"
        path = os.path.join(self.output_dir, name)
        torch.save({
            "epoch": epoch + 1,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "ema_shadow":  self.ema.shadow,
            "optimizer":   self.optimizer.state_dict(),
            "scaler":      self.scaler.state_dict(),
            "val_loss":    val_loss,
        }, path)

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.ema.shadow = ckpt["ema_shadow"]
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch  = ckpt["epoch"]
        self.global_step  = ckpt["global_step"]
        print(f"Resumed from epoch {self.start_epoch}, "
              f"step {self.global_step}.")

    def _push_to_hub(self, token: Optional[str] = None):
        """
        Push inference-ready model (EMA from best checkpoint) and optionally
        full checkpoints to the HuggingFace Hub. Uses config.hf_repo_id and
        config.hf_push_best_only. Requires HF_TOKEN env or token argument.
        """
        from huggingface_hub import HfApi

        best_path = os.path.join(self.output_dir, "checkpoint_best.pt")
        if not os.path.isfile(best_path):
            print("No checkpoint_best.pt found; skipping HF push.")
            return

        api = HfApi()
        repo_id = self.config.hf_repo_id
        api.create_repo(repo_id, exist_ok=True, token=token)

        # Build inference model from best checkpoint (EMA weights)
        ckpt = torch.load(best_path, map_location=self.device)
        self.model.load_state_dict(ckpt["ema_shadow"])
        self.model.scheduler.to(self.device)

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            self.model.save_pretrained(tmpdir)
            self.model._write_model_card(tmpdir, repo_id)
            api.upload_folder(
                folder_path=tmpdir,
                repo_id=repo_id,
                token=token,
                commit_message="Upload CE2EPlan inference model (EMA from best checkpoint)",
            )

        if not self.config.hf_push_best_only:
            # Upload full training checkpoints and log
            for name in ["checkpoint_best.pt", "train_log.json"]:
                path = os.path.join(self.output_dir, name)
                if os.path.isfile(path):
                    api.upload_file(
                        path_or_fileobj=path,
                        path_in_repo=name,
                        repo_id=repo_id,
                        token=token,
                        commit_message=f"Upload {name}",
                    )
            for f in os.listdir(self.output_dir):
                if f.startswith("checkpoint_epoch") and f.endswith(".pt"):
                    path = os.path.join(self.output_dir, f)
                    api.upload_file(
                        path_or_fileobj=path,
                        path_in_repo=f,
                        repo_id=repo_id,
                        token=token,
                        commit_message=f"Upload {f}",
                    )

        print(f"Pushed to https://huggingface.co/{repo_id}")