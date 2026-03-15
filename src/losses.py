"""
Geometry-enhanced loss functions (Section III-E, Eqs. 7–10).

Three alignment losses applied to the predicted x̃_0:
  L_alignGT     – Eq. (7): MSE between x̃_0 and x_0
  L_alignbound  – Eq. (8): push boundary corners inside room boxes
  L_alignneigh  – Eq. (9): penalise IoU + gaps between room pairs
"""

import torch
import torch.nn.functional as F
from typing import Tuple


# ------------------------------------------------------------------ #
#  Helper: decode normalised room tensor → box coords                 #
# ------------------------------------------------------------------ #

def decode_boxes(rooms: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """
    rooms: (B, max_rooms, 6)  normalised to [-1, 1]
    Returns tensors in the same normalised space:
      is_room (B, R)
      cx, cy, w, h  each (B, R)
      x1, y1, x2, y2  each (B, R)   axis-aligned bounding box corners
    """
    is_room = rooms[..., 0]   # (B, R)
    cx = rooms[..., 2]
    cy = rooms[..., 3]
    w  = rooms[..., 4].abs()  # width/height always positive
    h  = rooms[..., 5].abs()

    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0

    return is_room, cx, cy, w, h, x1, y1, x2, y2


# ------------------------------------------------------------------ #
#  L_alignGT  (Eq. 7)                                                 #
# ------------------------------------------------------------------ #

def loss_align_gt(x0_pred: torch.Tensor,
                  x0_true: torch.Tensor,
                  mask_cond: torch.Tensor) -> torch.Tensor:
    """
    L_alignGT = ||x̃_0(M(x_t), ε^topo_θ) − x_0||² · Maskcond   (Eq. 7)

    Only the free (mask=1) dimensions contribute.
    """
    diff = (x0_pred - x0_true) ** 2
    loss = (diff * mask_cond).sum() / (mask_cond.sum().clamp(min=1))
    return loss


# ------------------------------------------------------------------ #
#  L_alignbound  (Eq. 8)                                             #
# ------------------------------------------------------------------ #

def loss_align_boundary(x0_pred: torch.Tensor,
                        boundary: torch.Tensor) -> torch.Tensor:
    """
    Encourage every boundary corner to lie within some room box.

    L_alignbound = E_{j∈m} D(b_j, r^n_{i=1})   (Eq. 8)

    D(b_j, r^n) = 0 if b_j is inside some room,
                  else distance from b_j to the nearest room-box edge.

    Args:
        x0_pred:  (B, max_rooms, 6)   predicted rooms (normalised)
        boundary: (B, max_rooms, condition_dim)
                  first 80 cols = 40 corner coords (x1y1 x2y2 ... x40y40)
                  per room replica — we use replica 0.
    Returns:
        scalar loss
    """
    B = x0_pred.shape[0]

    # Boundary corners for the first room-replica: (B, 40, 2)
    bc = boundary[:, 0, :80].reshape(B, 40, 2)   # (B, 40, 2)

    is_room, _, _, _, _, x1, y1, x2, y2 = decode_boxes(x0_pred)
    # x1/y1/x2/y2: (B, R)

    # Expand for broadcasting: (B, 40, R)
    bx = bc[..., 0].unsqueeze(-1)   # (B, 40, 1)
    by = bc[..., 1].unsqueeze(-1)

    x1_ = x1.unsqueeze(1)           # (B, 1, R)
    y1_ = y1.unsqueeze(1)
    x2_ = x2.unsqueeze(1)
    y2_ = y2.unsqueeze(1)
    ir  = is_room.unsqueeze(1)      # (B, 1, R)

    # Signed distances: negative means inside the box
    dx = torch.max(x1_ - bx, bx - x2_)   # (B, 40, R)
    dy = torch.max(y1_ - by, by - y2_)

    # Distance to nearest edge (0 inside, positive outside)
    dist = (dx.clamp(min=0) ** 2 + dy.clamp(min=0) ** 2).sqrt()   # (B, 40, R)

    # Mask padding rooms with inf so they are excluded from min over rooms
    padding_mask = (ir < 0.0).expand_as(dist)
    dist = dist.masked_fill(padding_mask, float("inf"))

    # For each boundary corner, take the minimum distance over all rooms
    min_dist, _ = dist.min(dim=-1)   # (B, 40)
    # Handle case where all rooms are padding (min_dist=inf)
    min_dist = min_dist.clamp(max=10.0)

    return min_dist.mean()


# ------------------------------------------------------------------ #
#  L_alignneigh  (Eq. 9)                                             #
# ------------------------------------------------------------------ #

def _box_iou(x1a, y1a, x2a, y2a,
             x1b, y1b, x2b, y2b) -> torch.Tensor:
    """Element-wise IoU between two sets of boxes."""
    inter_x1 = torch.max(x1a, x1b)
    inter_y1 = torch.max(y1a, y1b)
    inter_x2 = torch.min(x2a, x2b)
    inter_y2 = torch.min(y2a, y2b)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area_a = (x2a - x1a).clamp(min=0) * (y2a - y1a).clamp(min=0)
    area_b = (x2b - x1b).clamp(min=0) * (y2b - y1b).clamp(min=0)
    union  = area_a + area_b - inter_area

    return inter_area / union.clamp(min=1e-6)


def _gap(x1a, y1a, x2a, y2a,
         x1b, y1b, x2b, y2b,
         threshold: float) -> torch.Tensor:
    """
    Gap(r_i, r_j) = h_gap + v_gap; if either distance exceeds threshold d, return 0 (Eq. 9).
    """
    h_gap = (torch.max(x1a, x1b) - torch.min(x2a, x2b)).clamp(min=0)
    v_gap = (torch.max(y1a, y1b) - torch.min(y2a, y2b)).clamp(min=0)

    total_gap = h_gap + v_gap
    valid = (h_gap < threshold) & (v_gap < threshold)
    penalty = torch.where(valid, total_gap, torch.zeros_like(total_gap))
    return penalty


def loss_align_neighbors(x0_pred: torch.Tensor,
                         gap_threshold: float = 0.05) -> torch.Tensor:
    """
    L_alignneigh = E_{1≤i<j≤n} [IoU(r_i, r_j) + Gap(r_i, r_j)]   (Eq. 9)
    """
    is_room, _, _, _, _, x1, y1, x2, y2 = decode_boxes(x0_pred)

    B, R = is_room.shape
    total_loss = x0_pred.new_zeros(B)
    count = x0_pred.new_zeros(B)

    for i in range(R):
        for j in range(i + 1, R):
            # is_room in [-1, 1]; valid = both are rooms (> 0)
            valid = ((is_room[:, i] > 0) & (is_room[:, j] > 0)).float()  # (B,)
            if valid.sum() < 1:
                continue

            iou = _box_iou(x1[:, i], y1[:, i], x2[:, i], y2[:, i],
                           x1[:, j], y1[:, j], x2[:, j], y2[:, j])

            gap = _gap(x1[:, i], y1[:, i], x2[:, i], y2[:, i],
                       x1[:, j], y1[:, j], x2[:, j], y2[:, j],
                       threshold=gap_threshold)

            total_loss += (iou + gap) * valid
            count += valid

    return (total_loss / count.clamp(min=1)).mean()


# ------------------------------------------------------------------ #
#  Combined loss (Eq. 10)                                             #
# ------------------------------------------------------------------ #

def combined_loss(diffusion_loss: torch.Tensor,
                  x0_pred: torch.Tensor,
                  x0_true: torch.Tensor,
                  mask_cond: torch.Tensor,
                  boundary: torch.Tensor,
                  lambda1: float,
                  lambda2: float,
                  lambda3: float,
                  gap_threshold: float,
                  use_boundary: bool = True) -> dict:
    """
    L = L_{t-1} + λ_1 L_alignGT + λ_2 L_alignbound + λ_3 L_alignneigh  (Eq. 10)
    L_alignbound is excluded for boundary-unconstrained generation.

    Returns a dict with individual and total losses.
    """
    l_gt = loss_align_gt(x0_pred, x0_true, mask_cond)
    l_nb = loss_align_neighbors(x0_pred, gap_threshold)

    total = diffusion_loss + lambda1 * l_gt + lambda3 * l_nb

    result = {
        "loss_diffusion": diffusion_loss,
        "loss_align_gt": l_gt,
        "loss_align_neigh": l_nb,
    }

    if use_boundary:
        l_bd = loss_align_boundary(x0_pred, boundary)
        total = total + lambda2 * l_bd
        result["loss_align_bound"] = l_bd

    result["loss_total"] = total
    return result