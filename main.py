"""
CE2EPlan training entry point.
Run with config:  python main.py --config config.yaml
Override paths:   python main.py --config config.yaml --data-root /path/to/rplan --output-dir runs/exp1
Resume:           python main.py --config config.yaml --resume outputs/checkpoint_best.pt
"""
import argparse
import sys
from pathlib import Path

# Ensure project root and src are on path for direct run (e.g. python main.py)
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
_src = _project_root / "src"
if _src.exists() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import yaml
from src.config import CE2EPlanConfig
from src.training.trainer import CE2EPlanTrainer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CE2EPlan (Controllable End-to-End Vector Floor Plan Generation)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config YAML (default: config.yaml)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override data_root from config (RPLAN JSON directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output_dir from config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training",
    )
    parser.add_argument(
        "--no-boundary",
        action="store_true",
        help="Disable boundary condition (boundary-unconstrained generation)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    data_root = args.data_root or raw.get("data_root", "data/rplan")
    output_dir = args.output_dir or raw.get("output_dir", "outputs")
    use_boundary = False if args.no_boundary else raw.get("use_boundary", True)

    config = CE2EPlanConfig.from_dict(raw)

    trainer = CE2EPlanTrainer(
        config=config,
        data_root=data_root,
        output_dir=output_dir,
        use_boundary=use_boundary,
        resume_from=args.resume,
    )
    trainer.train()


if __name__ == "__main__":
    main()
