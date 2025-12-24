from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from consistency_composites.analysis import results_to_dataframe
from consistency_composites.config import Config, load_config, save_config
from consistency_composites.experiment import main_experiment
from consistency_composites.reproducibility import seed_everything
from consistency_composites.utils import save_json


def load_or_default_config(path: Path) -> Config:
    if path.exists():
        try:
            return load_config(path)
        except Exception as exc:  # fallback if the file is missing/empty/corrupt
            print(f"Warning: failed to load config {path}: {exc}. Recreating default config.")
    cfg = Config()
    save_config(cfg, path)
    return cfg


def main() -> None:
    config_path = Path("results/config.json")
    print("[run_experiment] Loading config...")
    cfg = load_or_default_config(config_path)
    print(
        f"[run_experiment] Config loaded: num_cufs={cfg.num_cufs}, num_generated={cfg.num_generated}, "
        f"orders_per_face={cfg.num_orders_per_face}, mode={cfg.default_edit_mode}"
    )
    seed_everything(42)
    print("[run_experiment] Running edits...")
    result = main_experiment(cfg)
    print(f"[run_experiment] Completed {len(result.edit_runs)} runs; saving outputs...")
    result_dict = {
        "config": result.config,
        "edit_runs": [asdict(run) for run in result.edit_runs],
    }
    save_json(result_dict, Path(cfg.results_root) / "edit_results.json")
    df = results_to_dataframe(result)
    df.to_csv(Path(cfg.results_root) / "edit_results.csv", index=False)
    print("[run_experiment] Saved results to", Path(cfg.results_root))


if __name__ == "__main__":
    main()
