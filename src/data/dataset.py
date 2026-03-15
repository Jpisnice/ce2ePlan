"""
RPLAN dataset loading and preprocessing (Section III-A).

Dataset: Wu et al. 2019 "Data-driven interior plan generation for
         residential buildings", ACM TOG.
         Download from: http://staff.ustc.edu.cn/~fuxm/projects/DeepLayout/

Preprocessing steps (paper Sec. III-A):
  1. Parse each floor plan image/JSON.
  2. Extract boundary polygon corners (≤40 corners).
     If fewer than 40, iteratively add midpoint of longest edge.
  3. Extract entrance 4 corners.
  4. Extract up to 8 rooms: [is_room, type, cx, cy, w, h].
  5. Replicate boundary and entrance 8 times (one replica per room slot).
  6. Normalise all coords to [-1, 1].
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional


# ------------------------------------------------------------------ #
#  Room type mapping (1-indexed, 0 = padding / no room)             #
# ------------------------------------------------------------------ #
ROOM_TYPE = {
    "living_room": 1,
    "master_room":  2,
    "kitchen":      3,
    "bathroom":     4,
    "balcony":      5,
    "storage":      6,
    # Aliases
    "bedroom":      2,
    "dining_room":  1,   # treat dining as living for the 6-class setup
    "front_room":   1,
    "laundry_room": 6,
    "second_room":  2,
    "third_room":   2,
}


# ------------------------------------------------------------------ #
#  Geometry helpers                                                   #
# ------------------------------------------------------------------ #

def _longest_edge_midpoint(corners: np.ndarray) -> int:
    """
    Returns the index of the first corner of the longest edge,
    so the midpoint can be inserted after it.
    """
    n = len(corners)
    max_len = -1
    max_idx = 0
    for i in range(n):
        j = (i + 1) % n
        d = np.linalg.norm(corners[j] - corners[i])
        if d > max_len:
            max_len = d
            max_idx = i
    return max_idx


def pad_corners_to_40(corners: np.ndarray,
                      max_corners: int = 40) -> np.ndarray:
    """
    Iteratively insert midpoints of the longest edge until
    len(corners) == max_corners.  (Paper Sec. III-A)
    """
    corners = list(corners)
    while len(corners) < max_corners:
        # Find longest edge
        max_len = -1
        max_idx = 0
        for i in range(len(corners)):
            j = (i + 1) % len(corners)
            d = np.linalg.norm(
                np.array(corners[j]) - np.array(corners[i]))
            if d > max_len:
                max_len = d
                max_idx = i
        mid = (np.array(corners[max_idx]) +
               np.array(corners[(max_idx + 1) % len(corners)])) / 2.0
        corners.insert(max_idx + 1, mid)
    return np.array(corners[:max_corners], dtype=np.float32)


# ------------------------------------------------------------------ #
#  Single-sample parser                                               #
# ------------------------------------------------------------------ #

def parse_rplan_sample(data: dict,
                       max_rooms: int = 8,
                       max_boundary_corners: int = 40,
                       entrance_corners: int = 4,
                       canvas_size: float = 256.0) -> Optional[dict]:
    """
    Parse one RPLAN JSON sample.

    RPLAN JSON format (typical):
    {
      "boundary": [[x, y], ...],     # polygon in pixel coords
      "entrance": [[x, y], ...],     # usually 4 corners
      "rooms": [
        {"type": "living_room", "bbox": [x, y, w, h]},
        ...
      ]
    }

    Returns a dict with normalised tensors, or None if parsing fails.
    """
    try:
        # ---- Boundary ----
        raw_boundary = np.array(data["boundary"], dtype=np.float32)
        if len(raw_boundary) < 3:
            return None
        boundary_corners = pad_corners_to_40(raw_boundary, max_boundary_corners)
        # boundary_corners: (40, 2)  in pixel space

        # ---- Entrance ----
        raw_entrance = np.array(data.get("entrance",
                                         [[0, 0], [0, 0], [0, 0], [0, 0]]),
                                dtype=np.float32)
        if len(raw_entrance) < entrance_corners:
            raw_entrance = np.tile(raw_entrance[0],
                                   (entrance_corners, 1)).astype(np.float32)
        entrance_arr = raw_entrance[:entrance_corners]  # (4, 2)

        # ---- Rooms ----
        rooms_raw = data.get("rooms", [])[:max_rooms]
        if len(rooms_raw) == 0:
            return None

        room_tensor = np.zeros((max_rooms, 6), dtype=np.float32)
        for i, r in enumerate(rooms_raw):
            rtype = ROOM_TYPE.get(r.get("type", "").lower(), 0)
            if rtype == 0:
                continue  # unknown type → skip
            bx, by, bw, bh = r["bbox"]
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
            room_tensor[i] = [1.0, float(rtype), cx, cy, bw, bh]

        if room_tensor[:, 0].sum() == 0:
            return None

        # ---- Normalise to [-1, 1] ----
        def norm_coords(arr):
            return arr / (canvas_size / 2.0) - 1.0

        boundary_norm = norm_coords(boundary_corners)   # (40, 2)
        entrance_norm = norm_coords(entrance_arr)        # (4, 2)

        # Normalise room coords (cx, cy, w, h)
        room_tensor_norm = room_tensor.copy()
        room_tensor_norm[:, 2:6] = norm_coords(room_tensor[:, 2:6])
        # Normalise is_room to [-1, 1]:  0 → -1, 1 → 1  (paper Sec. III-A)
        room_tensor_norm[:, 0] = room_tensor_norm[:, 0] * 2.0 - 1.0
        # Normalise room type to [-1, 1]:  type ∈ {1..6} → (type-1)/5 * 2 - 1
        mask = room_tensor[:, 0] > 0
        room_tensor_norm[mask, 1] = \
            (room_tensor[mask, 1] - 1.0) / 5.0 * 2.0 - 1.0

        # ---- Replicate boundary and entrance max_rooms times ----
        boundary_flat = boundary_norm.flatten()           # (80,)
        entrance_flat = entrance_norm.flatten()           # (8,)
        cond_flat = np.concatenate([boundary_flat, entrance_flat])  # (88,)

        # Replicate per room slot: (max_rooms, 88)
        boundary_rep = np.tile(cond_flat, (max_rooms, 1))

        return {
            "rooms": torch.from_numpy(room_tensor_norm).float(),      # (8, 6)
            "boundary": torch.from_numpy(
                np.tile(boundary_flat, (max_rooms, 1))).float(),       # (8, 80)
            "entrance": torch.from_numpy(
                np.tile(entrance_flat, (max_rooms, 1))).float(),       # (8, 8)
        }
    except Exception:
        return None


# ------------------------------------------------------------------ #
#  Dataset                                                            #
# ------------------------------------------------------------------ #

class RPLANDataset(Dataset):
    """
    RPLAN floor plan dataset.

    The RPLAN dataset contains ~80K real-world floor plans.
    Expected directory layout:
        data_root/
            00001.json
            00002.json
            ...

    Each JSON file follows the RPLAN format described in parse_rplan_sample().
    """

    def __init__(self, data_root: str,
                 max_rooms: int = 8,
                 max_boundary_corners: int = 40,
                 canvas_size: float = 256.0,
                 split: str = "train",
                 train_frac: float = 0.70,
                 val_frac: float = 0.15,
                 seed: int = 42):
        super().__init__()
        self.data_root = data_root
        self.max_rooms = max_rooms
        self.max_boundary_corners = max_boundary_corners
        self.canvas_size = canvas_size

        # Gather all JSON paths
        all_paths = sorted([
            os.path.join(data_root, f)
            for f in os.listdir(data_root)
            if f.endswith(".json")
        ])

        # Deterministic split (paper: 56K / 12K / 12K out of 80K)
        rng = random.Random(seed)
        rng.shuffle(all_paths)

        n = len(all_paths)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)

        splits = {
            "train": all_paths[:n_train],
            "val":   all_paths[n_train:n_train + n_val],
            "test":  all_paths[n_train + n_val:],
        }
        self.paths = splits[split]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> Optional[dict]:
        path = self.paths[idx]
        with open(path) as f:
            data = json.load(f)
        sample = parse_rplan_sample(
            data,
            max_rooms=self.max_rooms,
            max_boundary_corners=self.max_boundary_corners,
            canvas_size=self.canvas_size,
        )
        # If parse fails, return a zero-sample (rare edge case)
        if sample is None:
            sample = {
                "rooms":    torch.zeros(self.max_rooms, 6),
                "boundary": torch.zeros(self.max_rooms, 80),
                "entrance": torch.zeros(self.max_rooms, 8),
            }
            # is_room normalized: -1 = padding
            sample["rooms"][:, 0] = -1.0
        return sample


def collate_fn(batch):
    """Filter out None entries and stack tensors."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {
        "rooms":    torch.stack([b["rooms"]    for b in batch]),
        "boundary": torch.stack([b["boundary"] for b in batch]),
        "entrance": torch.stack([b["entrance"] for b in batch]),
    }


def build_dataloader(data_root: str, split: str,
                     batch_size: int = 64,
                     num_workers: int = 4,
                     **dataset_kwargs) -> DataLoader:
    dataset = RPLANDataset(data_root, split=split, **dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=(split == "train"),
    )


# ------------------------------------------------------------------ #
#  Decode helpers (for visualisation / post-processing)              #
# ------------------------------------------------------------------ #

def decode_rooms(rooms: torch.Tensor,
                 canvas_size: float = 256.0) -> list:
    """
    Convert a normalised (max_rooms, 6) tensor back to pixel-space dicts.
    """
    results = []
    for r in rooms:
        is_room = r[0].item()
        if is_room <= 0.0:
            continue
        # Inverse normalisation
        rtype_norm = r[1].item()
        rtype = round((rtype_norm + 1.0) / 2.0 * 5.0 + 1.0)
        rtype = max(1, min(6, rtype))

        def denorm(v):
            return (v + 1.0) * (canvas_size / 2.0)

        cx = denorm(r[2].item())
        cy = denorm(r[3].item())
        w  = max(0.0, denorm(r[4].item()))
        h  = max(0.0, denorm(r[5].item()))

        results.append({
            "type":  rtype,
            "bbox":  [cx - w / 2, cy - h / 2, w, h],
        })
    return results