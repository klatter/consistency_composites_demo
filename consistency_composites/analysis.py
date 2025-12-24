from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .metrics import attribute_consistency
from .experiment import EditRun, ExperimentResult


def results_to_dataframe(result: ExperimentResult) -> pd.DataFrame:
    rows = []
    for run in result.edit_runs:
        cons = attribute_consistency(run.attributes_before, run.attributes_after)
        rows.append(
            {
                "original_path": run.original_path,
                "is_cufs": run.is_cufs,
                "order": run.order,
                "order_len": len(run.order),
                "gender_before": run.attributes_before.get("gender_pred"),
                "hair_before": run.attributes_before.get("hair_pred"),
                "glasses_before": run.attributes_before.get("glasses_pred"),
                "gender_after": run.attributes_after.get("gender_pred"),
                "hair_after": run.attributes_after.get("hair_pred"),
                "glasses_after": run.attributes_after.get("glasses_pred"),
                "gender_consistent": cons["gender_consistent"],
                "hair_consistent": cons["hair_consistent"],
                "glasses_consistent": cons["glasses_consistent"],
                "step_images": run.step_images,
                "final_image": run.final_image,
            }
        )
    return pd.DataFrame(rows)


def summarize_consistency(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("is_cufs")[["gender_consistent", "hair_consistent", "glasses_consistent"]].mean()
    return grouped.reset_index()


def plot_consistency_bars(df: pd.DataFrame) -> None:
    grouped = summarize_consistency(df)
    ax = grouped.plot(x="is_cufs", kind="bar", rot=0, figsize=(6, 4))
    ax.set_ylabel("Consistency (mean)")
    ax.set_xlabel("Dataset: True=C U F S, False=Generated")
    plt.tight_layout()
    plt.show()


def visualize_run(run: EditRun) -> None:
    images: List[Image.Image] = [Image.open(run.original_path).convert("RGB")]
    for p in run.step_images:
        images.append(Image.open(p).convert("RGB"))
    images.append(Image.open(run.final_image).convert("RGB"))
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]
    for ax, img in zip(axes, images):
        ax.imshow(img)
        ax.axis("off")
    fig.suptitle(f"Order: {', '.join(run.order)}")
    plt.tight_layout()
    plt.show()
