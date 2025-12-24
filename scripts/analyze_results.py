from __future__ import annotations

from pathlib import Path

import pandas as pd

from consistency_composites.analysis import results_to_dataframe, summarize_consistency
from consistency_composites.experiment import ExperimentResult, EditRun
from consistency_composites.utils import load_json


def load_result(path: Path) -> ExperimentResult:
    data = load_json(path)
    edit_runs = [EditRun(**run) for run in data["edit_runs"]]
    return ExperimentResult(config=data.get("config", {}), edit_runs=edit_runs)


def main() -> None:
    json_path = Path("results/edit_results.json")
    csv_path = Path("results/edit_results.csv")
    print("[analyze_results] Loading results...")
    if json_path.exists():
        print(f"[analyze_results] Found JSON at {json_path}")
        result = load_result(json_path)
        df = results_to_dataframe(result)
    elif csv_path.exists():
        print(f"[analyze_results] JSON missing; using CSV at {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        raise SystemExit("No results found; run scripts.run_experiment first.")

    summary = summarize_consistency(df)
    print(f"[analyze_results] Loaded {len(df)} rows")
    print("[analyze_results] Consistency summary (mean):")
    print(summary)


if __name__ == "__main__":
    main()
