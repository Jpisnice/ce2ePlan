"""
Multi-condition masking mechanism (Section III-C).

Four interaction modes:
  Modeauto  – fully automatic: all output dims are free (mask = all-ones)
  Modet     – room types provided: type column is fixed
  Modet&l   – room types + locations fixed
  Modepart  – arbitrary subset of complete rooms fixed (iterative interaction)

Mask convention (following the paper):
  Maskcond  = 1  → dim is FREE    (will be denoised)
  Maskcond  = 0  → dim is KNOWN   (taken from x0)

  M(x_t) = x_t · Maskcond + x_0 · (1 − Maskcond)    (Sec. III-C, Eq. before (4))

Loss is only computed on free dims:
  L_{t-1} = ||ε_θ(M(x_t),t,c) − ε||² · Maskcond     (Eq. 4)
"""

import torch
from enum import IntEnum
from typing import Optional


class Mode(IntEnum):
    AUTO = 0     # no user input
    TYPE = 1     # room types given
    TYPE_LOC = 2 # room types + locations given
    PARTIAL = 3  # some complete rooms fixed


# Column indices within the 6-feature room tensor
#  [is_room(0), type(1), x(2), y(3), w(4), h(5)]
COL_IS_ROOM = 0
COL_TYPE    = 1
COL_X       = 2
COL_Y       = 3
COL_W       = 4
COL_H       = 5


def build_mask(mode: Mode,
               batch_size: int,
               max_rooms: int,
               room_features: int,
               x0: Optional[torch.Tensor] = None,
               partial_fraction: Optional[float] = None,
               partial_mask_rooms: Optional[torch.Tensor] = None,
               device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    Build Maskcond for a given mode.

    Returns:
        mask  shape (B, max_rooms, room_features)
              1 = free (will be denoised)
              0 = known (copied from x0)
    """
    mask = torch.ones(batch_size, max_rooms, room_features, device=device)

    if mode == Mode.AUTO:
        # Everything is free — pure generation from boundary only
        pass  # mask stays all-ones

    elif mode == Mode.TYPE:
        # Fix room types (column 1) and is_room flag (column 0)
        mask[:, :, COL_IS_ROOM] = 0.0
        mask[:, :, COL_TYPE]    = 0.0

    elif mode == Mode.TYPE_LOC:
        # Fix is_room, type, x, y  — model only predicts w, h
        mask[:, :, COL_IS_ROOM] = 0.0
        mask[:, :, COL_TYPE]    = 0.0
        mask[:, :, COL_X]       = 0.0
        mask[:, :, COL_Y]       = 0.0

    elif mode == Mode.PARTIAL:
        # Fix a subset of complete rooms.
        # partial_mask_rooms: (B, max_rooms) binary — 1 = this room is fixed.
        if partial_mask_rooms is not None:
            # Expand to feature dimension
            room_fixed = partial_mask_rooms.unsqueeze(-1)          # (B, R, 1)
            room_fixed = room_fixed.expand(-1, -1, room_features)  # (B, R, F)
            mask = mask * room_fixed.float().logical_not().float()
            # Equivalently: mask[room_fixed] = 0
        elif partial_fraction is not None and x0 is not None:
            # Randomly choose `fraction` of non-padding rooms to fix
            mask = _random_partial_mask(x0, partial_fraction,
                                        max_rooms, room_features, device)
        else:
            raise ValueError("PARTIAL mode requires partial_mask_rooms or "
                             "(x0, partial_fraction).")
    return mask


def _random_partial_mask(x0: torch.Tensor,
                         fraction: float,
                         max_rooms: int,
                         room_features: int,
                         device: torch.device) -> torch.Tensor:
    """
    For each sample in the batch, randomly freeze `fraction` of
    the non-padding rooms (is_room > 0 after normalisation).  Returns Maskcond.
    """
    B = x0.shape[0]
    mask = torch.ones(B, max_rooms, room_features, device=device)

    for b in range(B):
        # Identify valid (non-padding) rooms; is_room in [-1,1], room <=> > 0
        is_room = x0[b, :, COL_IS_ROOM] > 0.0   # (max_rooms,)
        room_indices = is_room.nonzero(as_tuple=False).squeeze(1)
        n_rooms = room_indices.shape[0]
        if n_rooms == 0:
            continue
        n_fix = max(1, int(n_rooms * fraction))
        perm = torch.randperm(n_rooms, device=device)[:n_fix]
        fixed_idx = room_indices[perm]
        mask[b, fixed_idx, :] = 0.0   # mark these rooms as known

    return mask


def apply_mask(xt: torch.Tensor, x0: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    """
    M(x_t) = x_t · Maskcond + x_0 · (1 − Maskcond)
    """
    return xt * mask + x0 * (1.0 - mask)


def sample_random_mode(batch_size: int,
                       mode_probs: tuple,
                       partial_fill_min: float,
                       partial_fill_max: float,
                       x0: torch.Tensor,
                       max_rooms: int,
                       room_features: int,
                       device: torch.device):
    """
    Sample a random mode (or mix) for a training batch.
    Returns mask  (B, max_rooms, room_features).
    """
    probs = torch.tensor(mode_probs, dtype=torch.float32)
    modes = torch.multinomial(probs.expand(batch_size, -1),
                              num_samples=1).squeeze(1)  # (B,)

    mask = torch.ones(batch_size, max_rooms, room_features, device=device)

    for b in range(batch_size):
        m = int(modes[b].item())
        frac = (torch.rand(1).item() *
                (partial_fill_max - partial_fill_min) + partial_fill_min)

        single = build_mask(
            mode=Mode(m),
            batch_size=1,
            max_rooms=max_rooms,
            room_features=room_features,
            x0=x0[b:b+1],
            partial_fraction=frac if m == Mode.PARTIAL else None,
            device=device,
        )
        mask[b] = single[0]

    return mask