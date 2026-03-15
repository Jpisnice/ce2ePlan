
## CE2EPlan: Controllable End-to-End Vector Floor Plan Generation

Implementation of **CE2EPlan** from  
“Directly from Alpha to Omega: Controllable End-to-End Vector Floor Plan Generation”  
(Wang & Pajarola, IEEE TVCG 2026).

- **Backbone**: DDPM on vector floor-plan tensors
- **Noise predictor**: GATransformer (Transformer + GAT)
- **Controllability**: multi-condition masking (AUTO, TYPE, TYPE_LOC, PARTIAL)
- **Quality**: topology- and geometry-enhanced losses

---

## 1. Project Layout

- `pyproject.toml` — uv / packaging config
- `config.yaml` — training & model hyperparameters
- `requirements.txt` — minimal dependency list
- `main.py` — training entry point
- `src/`
  - `config.py` — `CE2EPlanConfig` (all hyperparams)
  - `data/dataset.py` — RPLAN loading & preprocessing
  - `models/ce2eplan.py` — top-level CE2EPlan model
  - `models/gatransformer.py` — GATransformer noise predictor
  - `diffusion.py` — DDPM scheduler
  - `masking.py` — multi-condition masking logic
  - `losses.py` — geometry-aware losses (L_alignGT, L_alignbound, L_alignneigh)
  - `training/trainer.py` — training loop
  - `utils/postprocessing.py` — box alignment & merge (L‑shaped rooms)
  - `pipeline.py` — high-level inference pipeline

---

## 2. Environment Setup

### 2.1 Using uv (recommended)

From the project root:

```bash
uv sync            # install dependencies into .venv
uv run python -c "import torch, yaml; print('OK')"
```

`pyproject.toml` and `requirements.txt` already specify:

- `torch>=2.0.0`
- `numpy>=1.24.0`
- `pillow>=9.5.0`
- `tqdm>=4.65.0`
- `pyyaml>=6.0`
- `huggingface-hub>=0.17.0`

### 2.2 Plain venv + pip (alternative)

```bash
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

---

## 3. Dataset Setup (RPLAN)

CE2EPlan is trained on the **RPLAN** dataset:

> Wu et al. 2019, “Data-driven interior plan generation for residential buildings”, ACM TOG.  
> Download from the DeepLayout project page (see comments in `src/data/dataset.py`).

### 3.1 Expected on-disk structure

`RPLANDataset` expects a directory of JSON files:

```text
data/rplan/
  00001.json
  00002.json
  ...
```

Each JSON should follow this schema (simplified):

```json
{
  "boundary": [[x, y], ...],          // polygon of exterior wall (pixels)
  "entrance": [[x, y], [x, y], ...],  // usually 4 corners
  "rooms": [
    {
      "type": "living_room",          // see ROOM_TYPE mapping
      "bbox": [x, y, w, h]            // top-left + width/height in pixels
    }
    // up to 8 rooms
  ]
}
```

Supported room types (mapped internally to 1–6):

- `living_room`, `dining_room`, `front_room`
- `master_room`, `bedroom`, `second_room`, `third_room`
- `kitchen`
- `bathroom`
- `balcony`
- `storage`, `laundry_room`

### 3.2 Preprocessing (as in the paper, Section III‑A)

For each sample:

1. **Boundary**:
   - Read `boundary` polygon.
   - If `< 40` corners, iteratively insert midpoints of the longest edge until 40.
   - Normalise coords to \([-1, 1]\).
2. **Entrance**:
   - Read 4 entrance corners (or tile if fewer).
   - Normalise to \([-1, 1]\).
3. **Rooms**:
   - Take up to `max_rooms = 8` rooms.
   - For each: `[is_room, type, cx, cy, w, h]` in pixel space.
   - Normalise:
     - `cx, cy, w, h` → \([-1, 1]\)
     - `is_room` ∈ {0,1} → \([-1, 1]\) (0→−1, 1→+1)
     - `type` ∈ {1..6} → \([-1, 1]\)
4. **Condition tensors**:
   - Boundary (40×2) → 80-dim, entrance (4×2) → 8-dim.
   - Concatenate to 88‑dim vector and **replicate 8 times** (one per room slot).

All of this is implemented in `parse_rplan_sample()` and `RPLANDataset` in `src/data/dataset.py`.

---

## 4. Configuration (`config.yaml`)

`config.yaml` controls both the **CE2EPlan architecture** and **training**:

- **Data**: `max_rooms`, `room_features`, `max_boundary_corners`, `entrance_corners`
- **GATransformer**: `hidden_dim`, `num_transformer_layers`, `num_attention_heads`, `ffn_dim`, `num_gat_heads`, `dropout`, `gat_dropout`, `mlp_hidden_dims`
- **Diffusion**: `num_diffusion_steps`, `beta_start`, `beta_end`, `beta_schedule`
- **Masking**: `mode_probs`, `partial_fill_min`, `partial_fill_max`
- **Losses**: `lambda1` (L_alignGT), `lambda2` (L_alignbound), `lambda3` (L_alignneigh), `gap_threshold`
- **Diversity**: `diversity_noise_alpha`
- **Training**: `batch_size`, `learning_rate`, `weight_decay`, `num_epochs`, `warmup_steps`, `gradient_clip`, `ema_decay`, `seed`, `num_workers`
- **Inference**: `inference_steps`, `use_diversity_noise`
- **Paths & flags**: `data_root`, `output_dir`, `use_boundary`
- **HuggingFace Hub**: `hf_repo_id`, `hf_push_checkpoints`, `hf_push_best_only` (see §5.5)

You can override these in two ways:

1. Edit `config.yaml` directly.
2. Use CLI flags for paths/flags (see below).

---

## 5. Training the Model

Ensure your environment is ready (uv or venv + `requirements.txt`) and dataset is placed as described.

### 5.1 Basic training (boundary-constrained)

```bash
uv run python main.py --config config.yaml
```

This will:

- Load `CE2EPlanConfig` from `config.yaml`
- Build `RPLANDataset` for `train` and `val` splits from `data_root`
- Train for `num_epochs` epochs
- Save checkpoints and `train_log.json` into `output_dir` (default `outputs/`)

### 5.2 Override dataset/output paths

```bash
uv run python main.py \
  --config config.yaml \
  --data-root "D:/datasets/RPLAN/json" \
  --output-dir "runs/ce2eplan_exp1"
```

### 5.3 Boundary-unconstrained training

To match the paper’s boundary-unconstrained experiments, disable the boundary condition:

```bash
uv run python main.py --config config.yaml --no-boundary
```

Internally this zeros out the boundary condition tensor `c` in the diffusion model.

### 5.4 Resuming from a checkpoint

`CE2EPlanTrainer` saves checkpoints into `output_dir`:

- `checkpoint_epochX.pt`
- `checkpoint_best.pt`

Resume training:

```bash
uv run python main.py \
  --config config.yaml \
  --resume outputs/checkpoint_best.pt
```

### 5.5 Pushing checkpoints to HuggingFace Hub

To push the inference-ready model (and optionally full checkpoints) to the Hub after training, set in `config.yaml`:

```yaml
hf_push_checkpoints: true
hf_repo_id: "your-username/ce2eplan-rplan"
hf_push_best_only: true   # only inference model; set false to also upload checkpoint_*.pt and train_log.json
```

Then run training as usual. Ensure you have write access (e.g. set `HF_TOKEN` or log in with `huggingface-cli login`). The trainer will upload the **EMA weights** from the best checkpoint as `pytorch_model.bin` and `config.json`, so the repo can be used directly for inference.

---

## 6. Validation & Monitoring

There is a built-in **validation loop**:

- Each epoch:
  - `train_epoch()` runs on the training split.
  - `validate()` runs on the validation split.
- Validation loss is printed and written into `train_log.json`.

You can inspect:

- **Training logs**: `outputs/train_log.json`
- **Best checkpoint**: `outputs/checkpoint_best.pt`

For more advanced evaluation (FID/GED, statistics, etc.), you would:

1. Export generated layouts on the test split using the trained model.
2. Reimplement the evaluation metrics from the paper (not included in this repo).

---

## 7. Inference & Controllable Generation

After training, you can either:

### 7.1 Use the pipeline API

Load from a local directory, a HuggingFace repo, or from your config (uses `hf_repo_id`):

```python
from ce2eplan.pipeline import FloorPlanPipeline

# From HuggingFace Hub or local dir with pytorch_model.bin + config.json
pipe = FloorPlanPipeline.from_pretrained("username/ce2eplan-rplan")
# Or load repo from config (e.g. after pushing with hf_push_checkpoints)
pipe = FloorPlanPipeline.from_config("config.yaml")
# Or from a local checkpoint dir
pipe = FloorPlanPipeline.from_pretrained("path/to/local/checkpoint/dir")
# boundary_corners: list/ndarray of shape (N, 2), in pixels
# entrance_corners: list/ndarray of shape (4, 2), in pixels (optional)

outputs = pipe(
    boundary_corners=boundary,
    entrance_corners=entrance,
    mode="auto",           # "auto" | "type" | "type_loc" | "partial"
    known_rooms=None,      # optional: list of rooms for control
    num_samples=4,
    use_diversity_noise=True,
    apply_postprocessing=True,
    apply_merge=False,
)

for out in outputs:
    img = pipe.visualise(out)
    img.show()
```

Modes:

- `mode="auto"` — fully automatic from boundary only.
- `mode="type"` — fix room types (pass `known_rooms` with types, coarse bbox optional).
- `mode="type_loc"` — fix types + approximate locations.
- `mode="partial"` — fix a subset of complete rooms, model fills the rest.

Each `FloorPlanOutput` contains:

- `rooms_raw` — normalised `[type, bbox]`
- `rooms_pixel` — pixel-space `[type, bbox]`
- `rooms_tensor` — raw tensor `(max_rooms, 6)`
- `rooms_polygon` — optional polygons if `apply_merge=True`.

### 7.2 Using the model directly

```python
import torch
from ce2eplan import CE2EPlanConfig, CE2EPlan
from ce2eplan.masking import Mode
from ce2eplan.data.dataset import pad_corners_to_40

config = CE2EPlanConfig.from_yaml("config.yaml")
model = CE2EPlan(config).from_pretrained("path/to/checkpoint_dir")
model.eval()

# Prepare boundary & entrance tensors as in pipeline._prepare_boundary / _prepare_entrance
# Then call:
rooms = model.generate(
    boundary=boundary_tensor,
    entrance=entrance_tensor,
    mode=Mode.AUTO,
    x0_partial=None,
    use_boundary=True,
    use_diversity_noise=True,
)
```

---

## 8. Notes

- `.gitignore` ignores caches, venvs, notebooks, logs, and training artifacts (`outputs/`, `*.pt`, etc.).  
- `uv.lock` is intentionally **not ignored** to keep installs reproducible.  
- RPLAN dataset files are **not** ignored by default (`data/` and `*.json` lines can be uncommented if you prefer to keep data out of the repo).

