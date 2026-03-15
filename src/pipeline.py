"""
HuggingFace-style Pipeline for CE2EPlan inference.

Usage:
    from ce2eplan.pipeline import FloorPlanPipeline

    pipe = FloorPlanPipeline.from_pretrained("username/ce2eplan-rplan")
    result = pipe(boundary_corners, entrance_corners, mode="auto")

    # Or load from config (uses hf_repo_id for inference):
    pipe = FloorPlanPipeline.from_config("config.yaml")
    result = pipe(boundary_corners, entrance_corners, mode="auto")
"""

import os
import torch
import numpy as np
from pathlib import Path
from typing import List, Union, Optional
from dataclasses import dataclass

from .config import CE2EPlanConfig
from .models.ce2eplan import CE2EPlan
from .masking import Mode, build_mask
from .utils.postprocessing import align_room_boxes, merge_rooms
from .data.dataset import decode_rooms, pad_corners_to_40


# ------------------------------------------------------------------ #
#  Output dataclass                                                   #
# ------------------------------------------------------------------ #

@dataclass
class FloorPlanOutput:
    """
    Output of the FloorPlanPipeline.

    rooms_raw:    list of dicts {"type": int, "bbox": [x, y, w, h]}
                  in normalised [-1,1] space
    rooms_pixel:  same rooms in pixel space (canvas_size × canvas_size)
    rooms_polygon: list of dicts {"type": int, "polygon": [(x,y),...]}
                   only available if merge=True
    rooms_tensor: (max_rooms, 6) raw model output (normalised)
    """
    rooms_raw:     List[dict]
    rooms_pixel:   List[dict]
    rooms_tensor:  torch.Tensor
    rooms_polygon: Optional[List[dict]] = None


# ------------------------------------------------------------------ #
#  Pipeline                                                           #
# ------------------------------------------------------------------ #

MODE_MAP = {
    "auto":     Mode.AUTO,
    "type":     Mode.TYPE,
    "type_loc": Mode.TYPE_LOC,
    "partial":  Mode.PARTIAL,
}


class FloorPlanPipeline:
    """
    High-level pipeline for floor plan generation.

    Follows the HuggingFace pipeline API convention.
    """

    def __init__(self, model: CE2EPlan,
                 device: Optional[torch.device] = None,
                 canvas_size: float = 256.0):
        self.model = model
        self.canvas_size = canvas_size

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = self.model.to(device).eval()
        self.model.scheduler.to(device)

    @classmethod
    def from_pretrained(cls, model_path_or_repo: str,
                        device: Optional[torch.device] = None,
                        canvas_size: float = 256.0) -> "FloorPlanPipeline":
        model = CE2EPlan.from_pretrained(model_path_or_repo, device=device)
        return cls(model, device=device, canvas_size=canvas_size)

    @classmethod
    def from_config(cls, config_path: str,
                    device: Optional[torch.device] = None,
                    canvas_size: float = 256.0) -> "FloorPlanPipeline":
        """
        Load pipeline from a config file. Uses config.hf_repo_id to load the
        model from the HuggingFace Hub (or local path if hf_repo_id is a dir).
        """
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        config = CE2EPlanConfig.from_yaml(str(path))
        model = CE2EPlan.from_pretrained(config.hf_repo_id, device=device)
        return cls(model, device=device, canvas_size=canvas_size)

    # ------------------------------------------------------------------ #
    #  Input preparation                                                  #
    # ------------------------------------------------------------------ #

    def _prepare_boundary(
            self,
            boundary_corners: Union[np.ndarray, List],
            batch_size: int
    ) -> torch.Tensor:
        """
        boundary_corners: (N, 2) array of polygon corners in pixel space.
        Returns: (batch_size, max_rooms, 80)
        """
        cfg = self.model.config
        arr = np.array(boundary_corners, dtype=np.float32)
        padded = pad_corners_to_40(arr, cfg.max_boundary_corners)  # (40, 2)
        norm = padded / (self.canvas_size / 2.0) - 1.0             # normalise

        flat = norm.flatten()                                       # (80,)
        rep  = np.tile(flat, (cfg.max_rooms, 1))                   # (R, 80)
        t    = torch.from_numpy(rep).float()
        return t.unsqueeze(0).expand(batch_size, -1, -1).to(self.device)

    def _prepare_entrance(
            self,
            entrance_corners: Union[np.ndarray, List, None],
            batch_size: int
    ) -> torch.Tensor:
        cfg = self.model.config
        if entrance_corners is None:
            arr = np.zeros((4, 2), dtype=np.float32)
        else:
            arr = np.array(entrance_corners, dtype=np.float32)[:4]
            if len(arr) < 4:
                arr = np.tile(arr[0], (4, 1)).astype(np.float32)

        norm = arr / (self.canvas_size / 2.0) - 1.0
        flat = norm.flatten()                                       # (8,)
        rep  = np.tile(flat, (cfg.max_rooms, 1))                   # (R, 8)
        t    = torch.from_numpy(rep).float()
        return t.unsqueeze(0).expand(batch_size, -1, -1).to(self.device)

    def _prepare_x0_partial(
            self,
            known_rooms: Optional[List[dict]],
            batch_size: int
    ) -> torch.Tensor:
        """
        known_rooms: list of room dicts (pixel-space, type int, bbox [x,y,w,h])
        Returns: (batch_size, max_rooms, 6)  normalised
        """
        cfg = self.model.config
        x0 = torch.zeros(cfg.max_rooms, cfg.room_features)

        if known_rooms:
            for i, r in enumerate(known_rooms[:cfg.max_rooms]):
                rtype = int(r.get("type", 1))
                bx, by, bw, bh = r["bbox"]
                cx = bx + bw / 2.0
                cy = by + bh / 2.0
                # Normalise
                cx_n = cx / (self.canvas_size / 2.0) - 1.0
                cy_n = cy / (self.canvas_size / 2.0) - 1.0
                w_n  = bw / (self.canvas_size / 2.0) - 1.0
                h_n  = bh / (self.canvas_size / 2.0) - 1.0
                rtype_n = (rtype - 1) / 5.0 * 2.0 - 1.0
                x0[i] = torch.tensor([1.0, rtype_n, cx_n, cy_n, w_n, h_n])

        return x0.unsqueeze(0).expand(batch_size, -1, -1).to(self.device)

    # ------------------------------------------------------------------ #
    #  __call__                                                           #
    # ------------------------------------------------------------------ #

    def __call__(
            self,
            boundary_corners: Union[np.ndarray, List],
            entrance_corners: Optional[Union[np.ndarray, List]] = None,
            mode: str = "auto",
            known_rooms: Optional[List[dict]] = None,
            num_samples: int = 1,
            use_diversity_noise: bool = False,
            apply_postprocessing: bool = True,
            apply_merge: bool = False,
    ) -> List[FloorPlanOutput]:
        """
        Generate floor plan(s).

        Args:
            boundary_corners: (N, 2) list/array of polygon corners in pixels
            entrance_corners: (4, 2) entrance corners (optional)
            mode:   "auto" | "type" | "type_loc" | "partial"
            known_rooms: list of known room dicts (for type/type_loc/partial)
            num_samples:  number of diverse samples to generate
            use_diversity_noise: enable Eq. (11) diversity injection
            apply_postprocessing: snap room edges
            apply_merge: produce L-shaped polygons via merge algorithm

        Returns:
            List[FloorPlanOutput] of length num_samples
        """
        mode_enum = MODE_MAP.get(mode.lower(), Mode.AUTO)
        B = num_samples

        boundary_t = self._prepare_boundary(boundary_corners, B)
        entrance_t = self._prepare_entrance(entrance_corners, B)
        x0_partial  = self._prepare_x0_partial(known_rooms, B)

        rooms_tensor = self.model.generate(
            boundary=boundary_t,
            entrance=entrance_t,
            mode=mode_enum,
            x0_partial=x0_partial,
            use_boundary=True,
            use_diversity_noise=use_diversity_noise,
        )   # (B, max_rooms, 6)

        outputs = []
        for b in range(B):
            rt = rooms_tensor[b]   # (max_rooms, 6)

            # Post-processing
            if apply_postprocessing:
                rt = align_room_boxes(rt, boundary=boundary_t[b:b+1, :, :80])

            rooms_raw   = decode_rooms(rt, canvas_size=self.canvas_size)

            # Convert raw (normalised) to pixel
            rooms_pixel = decode_rooms(rt, canvas_size=self.canvas_size)

            # Optional merge
            polys = merge_rooms(rt) if apply_merge else None

            outputs.append(FloorPlanOutput(
                rooms_raw=rooms_raw,
                rooms_pixel=rooms_pixel,
                rooms_tensor=rt.cpu(),
                rooms_polygon=polys,
            ))

        return outputs

    # ------------------------------------------------------------------ #
    #  Convenience: visualise                                             #
    # ------------------------------------------------------------------ #

    def visualise(self, output: FloorPlanOutput,
                  canvas_size: Optional[int] = None) -> "PIL.Image.Image":
        """
        Render a floor plan output as a PIL image.
        Room type → colour mapping matches the RPLAN colour scheme.
        """
        from PIL import Image, ImageDraw

        cs = int(canvas_size or self.canvas_size)
        img = Image.new("RGB", (cs, cs), (240, 240, 240))
        draw = ImageDraw.Draw(img)

        COLOURS = {
            1: (255, 192, 128),  # living room  – warm orange
            2: (255, 128, 128),  # bedroom      – pink
            3: (128, 200, 128),  # kitchen      – green
            4: (128, 192, 255),  # bathroom     – blue
            5: (200, 200, 200),  # balcony      – light grey
            6: (180, 140, 220),  # storage      – purple
        }

        for r in output.rooms_pixel:
            rtype = r["type"]
            x, y, w, h = r["bbox"]
            colour = COLOURS.get(rtype, (200, 200, 200))
            draw.rectangle([x, y, x + w, y + h],
                           fill=colour, outline=(50, 50, 50), width=2)

        return img