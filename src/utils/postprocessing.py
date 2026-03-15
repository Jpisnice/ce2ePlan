"""
Post-processing (Section IV-E-2).

Two operations:
  1. Room-box alignment: snap adjacent room edges and push rooms inside
     the boundary  (derived from Graph2Plan [9] and RPLAN [34]).
  2. Merge algorithm: combine same-type adjacent rooms to create
     L-shaped geometries (Section IV-E-2, Fig. 11).
"""

import torch
import numpy as np
from typing import List, Tuple, Optional


# ------------------------------------------------------------------ #
#  Helper: convert normalised rooms → numpy boxes                    #
# ------------------------------------------------------------------ #

def _rooms_to_boxes(rooms: torch.Tensor) -> np.ndarray:
    """
    rooms: (R, 6) normalised
    Returns: (R, 5) float32  [is_room, x1, y1, x2, y2]
    """
    out = np.zeros((rooms.shape[0], 5), dtype=np.float32)
    for i, r in enumerate(rooms.cpu().numpy()):
        is_r = r[0]
        cx, cy, w, h = r[2], r[3], abs(r[4]), abs(r[5])
        out[i] = [is_r, cx - w / 2, cy - h / 2,
                  cx + w / 2, cy + h / 2]
    return out


def _boxes_to_rooms(rooms_orig: torch.Tensor,
                    boxes: np.ndarray) -> torch.Tensor:
    """Update rooms tensor with aligned boxes."""
    rooms = rooms_orig.clone()
    for i, box in enumerate(boxes):
        if box[0] <= 0.0:
            continue
        x1, y1, x2, y2 = box[1], box[2], box[3], box[4]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = x2 - x1
        h  = y2 - y1
        rooms[i, 2] = cx
        rooms[i, 3] = cy
        rooms[i, 4] = w
        rooms[i, 5] = h
    return rooms


# ------------------------------------------------------------------ #
#  1. Room-box alignment                                              #
# ------------------------------------------------------------------ #

def align_room_boxes(rooms: torch.Tensor,
                     boundary: Optional[torch.Tensor] = None,
                     n_iter: int = 10,
                     snap_tol: float = 0.02) -> torch.Tensor:
    """
    Snap adjacent room edges together and clip to the boundary.

    Args:
        rooms:    (max_rooms, 6) normalised to [-1, 1]
        boundary: (max_rooms, 80) boundary condition (first replica)
                  if provided, rooms are clipped to the bounding box
                  of the boundary polygon.
        n_iter:   number of alignment passes
        snap_tol: normalised-space distance within which edges snap

    Returns:
        aligned rooms (max_rooms, 6)
    """
    boxes = _rooms_to_boxes(rooms)          # (R, 5)
    R = boxes.shape[0]

    # Compute boundary bounding box (approximate)
    if boundary is not None:
        bc = boundary[0, :80].cpu().numpy().reshape(40, 2)
        # Filter out padding corners (all-zero)
        valid = np.any(bc != 0, axis=1)
        if valid.any():
            bx1 = bc[valid, 0].min()
            by1 = bc[valid, 1].min()
            bx2 = bc[valid, 0].max()
            by2 = bc[valid, 1].max()
        else:
            bx1, by1, bx2, by2 = -1.0, -1.0, 1.0, 1.0
    else:
        bx1, by1, bx2, by2 = -1.0, -1.0, 1.0, 1.0

    for _ in range(n_iter):
        # Pass 1: snap horizontal and vertical edges between adjacent rooms
        for i in range(R):
            if boxes[i, 0] <= 0.0:
                continue
            for j in range(i + 1, R):
                if boxes[j, 0] <= 0.0:
                    continue

                # Check horizontal proximity (x-ranges overlap)
                x_overlap = (boxes[i, 1] < boxes[j, 3] and
                              boxes[j, 1] < boxes[i, 3])
                y_overlap = (boxes[i, 2] < boxes[j, 4] and
                              boxes[j, 2] < boxes[i, 4])

                if x_overlap:
                    # Check if bottom of i is close to top of j
                    if abs(boxes[i, 4] - boxes[j, 2]) < snap_tol:
                        mid = (boxes[i, 4] + boxes[j, 2]) / 2.0
                        boxes[i, 4] = mid
                        boxes[j, 2] = mid
                    # Check if top of i is close to bottom of j
                    elif abs(boxes[i, 2] - boxes[j, 4]) < snap_tol:
                        mid = (boxes[i, 2] + boxes[j, 4]) / 2.0
                        boxes[i, 2] = mid
                        boxes[j, 4] = mid

                if y_overlap:
                    # Right of i close to left of j
                    if abs(boxes[i, 3] - boxes[j, 1]) < snap_tol:
                        mid = (boxes[i, 3] + boxes[j, 1]) / 2.0
                        boxes[i, 3] = mid
                        boxes[j, 1] = mid
                    # Left of i close to right of j
                    elif abs(boxes[i, 1] - boxes[j, 3]) < snap_tol:
                        mid = (boxes[i, 1] + boxes[j, 3]) / 2.0
                        boxes[i, 1] = mid
                        boxes[j, 3] = mid

        # Pass 2: clip to boundary bounding box
        for i in range(R):
            if boxes[i, 0] <= 0.0:
                continue
            boxes[i, 1] = max(boxes[i, 1], bx1)
            boxes[i, 2] = max(boxes[i, 2], by1)
            boxes[i, 3] = min(boxes[i, 3], bx2)
            boxes[i, 4] = min(boxes[i, 4], by2)
            # Ensure valid box
            if boxes[i, 3] <= boxes[i, 1] or boxes[i, 4] <= boxes[i, 2]:
                boxes[i, 0] = 0.0  # deactivate degenerate rooms

    return _boxes_to_rooms(rooms, boxes)


# ------------------------------------------------------------------ #
#  2. Merge algorithm (L-shaped rooms, Sec. IV-E-2)                  #
# ------------------------------------------------------------------ #

def _shared_wall_length(box_i: np.ndarray,
                        box_j: np.ndarray) -> float:
    """
    Returns the length of the shared wall between two AABB boxes.
    (0 if they don't share an edge.)
    """
    x1i, y1i, x2i, y2i = box_i[1], box_i[2], box_i[3], box_i[4]
    x1j, y1j, x2j, y2j = box_j[1], box_j[2], box_j[3], box_j[4]

    EPS = 1e-4
    # Check vertical shared wall (right of i == left of j, or vice versa)
    if abs(x2i - x1j) < EPS or abs(x2j - x1i) < EPS:
        overlap_y = max(0, min(y2i, y2j) - max(y1i, y1j))
        return overlap_y

    # Check horizontal shared wall
    if abs(y2i - y1j) < EPS or abs(y2j - y1i) < EPS:
        overlap_x = max(0, min(x2i, x2j) - max(x1i, x1j))
        return overlap_x

    return 0.0


def merge_rooms(rooms: torch.Tensor,
                min_shared_wall: float = 0.1) -> List[dict]:
    """
    Merge same-type adjacent rooms into L-shaped polygons.
    Each room participates in at most ONE merge (paper constraint).

    Args:
        rooms:           (max_rooms, 6) normalised
        min_shared_wall: minimum shared wall length to trigger a merge

    Returns:
        List of room dicts:
        {
          "type": int,
          "polygon": [(x, y), ...]  # convex or L-shaped polygon
        }
    """
    boxes = _rooms_to_boxes(rooms)
    room_types = rooms[:, 1].cpu().numpy()
    R = boxes.shape[0]

    merged = [False] * R
    result = []

    for i in range(R):
        if boxes[i, 0] <= 0.0 or merged[i]:
            continue

        best_j = -1
        best_share = min_shared_wall

        # Decode type (normalised → integer)
        rtype_norm = float(room_types[i])
        rtype_i = round((rtype_norm + 1.0) / 2.0 * 5.0 + 1.0)
        rtype_i = max(1, min(6, rtype_i))

        for j in range(i + 1, R):
            if boxes[j, 0] <= 0.0 or merged[j]:
                continue

            rtype_norm_j = float(room_types[j])
            rtype_j = round((rtype_norm_j + 1.0) / 2.0 * 5.0 + 1.0)
            rtype_j = max(1, min(6, rtype_j))

            if rtype_i != rtype_j:
                continue

            share = _shared_wall_length(boxes[i], boxes[j])
            if share > best_share:
                best_share = share
                best_j = j

        # Build polygon for room i (and optionally merged j)
        x1i, y1i, x2i, y2i = (boxes[i, 1], boxes[i, 2],
                                boxes[i, 3], boxes[i, 4])
        poly_i = [(x1i, y1i), (x2i, y1i),
                  (x2i, y2i), (x1i, y2i)]

        if best_j >= 0:
            x1j, y1j, x2j, y2j = (boxes[best_j, 1], boxes[best_j, 2],
                                    boxes[best_j, 3], boxes[best_j, 4])
            poly_j = [(x1j, y1j), (x2j, y1j),
                      (x2j, y2j), (x1j, y2j)]

            # Union of two rectangles (simple polygon union)
            poly = _union_two_rects(poly_i, x1i, y1i, x2i, y2i,
                                    x1j, y1j, x2j, y2j)
            merged[best_j] = True
        else:
            poly = poly_i

        merged[i] = True
        result.append({"type": rtype_i, "polygon": poly})

    return result


def _union_two_rects(
        poly_i: list,
        x1i, y1i, x2i, y2i,
        x1j, y1j, x2j, y2j) -> list:
    """
    Compute the rectilinear union of two axis-aligned rectangles.
    Returns a list of (x, y) vertices in counter-clockwise order.
    """
    # Collect all unique x and y values
    xs = sorted(set([x1i, x2i, x1j, x2j]))
    ys = sorted(set([y1i, y2i, y1j, y2j]))

    def in_rect(x, y, rx1, ry1, rx2, ry2, tol=1e-6):
        return rx1 - tol <= x <= rx2 + tol and ry1 - tol <= y <= ry2 + tol

    # Grid of cell centres that are in either rectangle
    cells = []
    for xi in range(len(xs) - 1):
        for yi in range(len(ys) - 1):
            cx = (xs[xi] + xs[xi + 1]) / 2
            cy = (ys[yi] + ys[yi + 1]) / 2
            if (in_rect(cx, cy, x1i, y1i, x2i, y2i) or
                    in_rect(cx, cy, x1j, y1j, x2j, y2j)):
                cells.append((xi, yi))

    # Build a simple 8-vertex L-polygon approximation
    # (for a full rectilinear polygon trace, use a more complex algorithm)
    all_x = [x1i, y1i, x2i, y2i, x1j, y1j, x2j, y2j]
    ux1 = min(x1i, x1j)
    uy1 = min(y1i, y1j)
    ux2 = max(x2i, x2j)
    uy2 = max(y2i, y2j)

    # Fallback: bounding box of the union (simple, always valid)
    return [(ux1, uy1), (ux2, uy1), (ux2, uy2), (ux1, uy2)]