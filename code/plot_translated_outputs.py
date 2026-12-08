import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_matrix_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def load_rotation_outputs(rotation: int, output_dir: Path):
    trial_path = output_dir / f"model_spiking_{rotation}_trial_outputs.csv"
    syn_path = output_dir / f"model_spiking_{rotation}_synapse_paths.csv"
    dms_a_path = output_dir / f"model_spiking_{rotation}_w_vis_dms_A_final.csv"
    dms_b_path = output_dir / f"model_spiking_{rotation}_w_vis_dms_B_final.csv"
    pm_a_path = output_dir / f"model_spiking_{rotation}_w_vis_pm_A_final.csv"
    pm_b_path = output_dir / f"model_spiking_{rotation}_w_vis_pm_B_final.csv"

    required = [trial_path, syn_path, dms_a_path, dms_b_path, pm_a_path, pm_b_path]
    missing = [p for p in required if not p.exists()]
    if missing:
        missing_str = "\n".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required files for rotation {rotation}:\n{missing_str}"
        )

    df_trial = pd.read_csv(trial_path)
    df_syn = pd.read_csv(syn_path)
    w_dms_a = load_matrix_csv(dms_a_path)
    w_dms_b = load_matrix_csv(dms_b_path)
    w_pm_a = load_matrix_csv(pm_a_path)
    w_pm_b = load_matrix_csv(pm_b_path)

    return df_trial, df_syn, w_dms_a, w_dms_b, w_pm_a, w_pm_b


def plot_rotation_summary(rotation: int, output_dir: Path, figures_dir: Path) -> Path:
    df_trial, df_syn, w_dms_a, w_dms_b, w_pm_a, w_pm_b = load_rotation_outputs(
        rotation, output_dir
    )

    acc = (df_trial["resp"] == df_trial["cat"]).astype(float).to_numpy()
    trial_idx = df_trial["trial"].to_numpy()

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    fig.suptitle(f"Translated C Model | Rotation {rotation}", fontsize=14)

    ax = axes[0, 0]
    ax.plot(trial_idx, df_trial["rpe"], label="RPE", lw=1.25)
    ax.plot(trial_idx, df_trial["p"], label="Prediction p", lw=1.25)
    ax.set_title("RPE and Prediction")
    ax.set_xlabel("Trial")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(trial_idx, acc, alpha=0.5, label="Accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Response Accuracy")
    ax.set_xlabel("Trial")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 2]
    ax.plot(trial_idx, df_trial["rt"], color="tab:purple")
    ax.set_title("Response Time")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Time (ms)")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(df_syn["trial"], df_syn["w24"], label="PM A->DLS A")
    ax.plot(df_syn["trial"], df_syn["w25"], label="PM A->DLS B")
    ax.plot(df_syn["trial"], df_syn["w34"], label="PM B->DLS A")
    ax.plot(df_syn["trial"], df_syn["w35"], label="PM B->DLS B")
    ax.set_title("Stage 2 Subcortical")
    ax.set_xlabel("Trial")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    ax.plot(df_syn["trial"], df_syn["w26"], label="PM A->M1 A")
    ax.plot(df_syn["trial"], df_syn["w27"], label="PM A->M1 B")
    ax.plot(df_syn["trial"], df_syn["w36"], label="PM B->M1 A")
    ax.plot(df_syn["trial"], df_syn["w37"], label="PM B->M1 B")
    ax.set_title("Stage 2 Cortical")
    ax.set_xlabel("Trial")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 2]
    ax.plot(trial_idx, np.cumsum(df_trial["r"].to_numpy()), color="tab:green")
    ax.set_title("Cumulative Correct")
    ax.set_xlabel("Trial")
    ax.grid(alpha=0.25)

    im = axes[2, 0].imshow(w_dms_a, cmap="viridis")
    axes[2, 0].set_title("w_vis_dms_A (final)")
    axes[2, 0].set_xticks([])
    axes[2, 0].set_yticks([])
    fig.colorbar(im, ax=axes[2, 0], fraction=0.046, pad=0.04)

    im = axes[2, 1].imshow(w_dms_b, cmap="viridis")
    axes[2, 1].set_title("w_vis_dms_B (final)")
    axes[2, 1].set_xticks([])
    axes[2, 1].set_yticks([])
    fig.colorbar(im, ax=axes[2, 1], fraction=0.046, pad=0.04)

    ax = axes[2, 2]
    ax.hist(w_pm_a.ravel(), bins=40, alpha=0.6, label="w_vis_pm_A")
    ax.hist(w_pm_b.ravel(), bins=40, alpha=0.6, label="w_vis_pm_B")
    ax.set_title("vis->PM Weight Distribution")
    ax.set_xlabel("Weight")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / f"model_spiking_translated_{rotation}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def add_day_prepost_columns(df_trial: pd.DataFrame, n_probe_trials: int) -> pd.DataFrame:
    out = df_trial.copy()

    is_probe = out["phase"] == 1
    probe_starts = is_probe & ~is_probe.shift(fill_value=False)
    probe_blocks = probe_starts.cumsum()

    out["day_post"] = np.where(is_probe, probe_blocks, 0)
    out["day_pre"] = pd.Series(out["day_post"]).shift(
        -n_probe_trials, fill_value=0
    )

    out["day"] = 0
    out.loc[out["day_pre"] != 0, "day"] = out.loc[out["day_pre"] != 0, "day_pre"]
    out.loc[out["day_post"] != 0, "day"] = out.loc[out["day_post"] != 0, "day_post"]

    out["prepost"] = "NA"
    out.loc[out["day_pre"] != 0, "prepost"] = "pre"
    out.loc[out["day_post"] != 0, "prepost"] = "post"

    out["acc"] = (out["resp"] == out["cat"]).astype(float)
    out = out[out["prepost"] != "NA"].copy()
    return out


def plot_90_vs_180_block_accuracy(
    output_dir: Path, figures_dir: Path, n_probe_trials: int, block_size: int
) -> Path:
    df_90, _, _, _, _, _ = load_rotation_outputs(90, output_dir)
    df_180, _, _, _, _, _ = load_rotation_outputs(180, output_dir)

    ds_90 = add_day_prepost_columns(df_90, n_probe_trials)
    ds_180 = add_day_prepost_columns(df_180, n_probe_trials)

    ds_90["rotation"] = 90
    ds_180["rotation"] = 180

    ds = pd.concat([ds_90[["acc", "day", "prepost", "rotation"]], ds_180[["acc", "day", "prepost", "rotation"]]])
    ds["trial"] = ds.groupby(["rotation", "day", "prepost"]).cumcount() + 1
    ds["block"] = ((ds["trial"] - 1) // block_size) + 1

    fig, ax = plt.subplots(3, 2, squeeze=False, figsize=(8, 12))

    for row, day in enumerate([1, 2, 3]):
        for col, rot in enumerate([90, 180]):
            panel = ds[(ds["rotation"] == rot) & (ds["day"] == day)]
            if panel.empty:
                ax[row, col].set_title(f"{rot} Degree Rotation Day {day}")
                ax[row, col].set_xlabel("Block")
                ax[row, col].set_ylabel("Accuracy")
                ax[row, col].set_ylim(0, 1)
                ax[row, col].grid(alpha=0.25)
                continue

            sns.lineplot(
                data=panel,
                x="block",
                y="acc",
                hue="prepost",
                err_style="bars",
                ax=ax[row, col],
            )
            ax[row, col].set_title(f"{rot} Degree Rotation Day {day}")
            ax[row, col].set_ylim(0, 1)
            ax[row, col].grid(alpha=0.25)

    plt.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "barplot_90_vs_180_translated.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot outputs from model_spiking_cat_translated.c"
    )
    parser.add_argument(
        "--rotations",
        type=int,
        nargs="+",
        default=[90, 180],
        help="Rotations to plot in per-rotation summary (default: 90 180)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory containing C output CSV files",
    )
    parser.add_argument(
        "--figures-dir",
        default="figures",
        help="Directory to write PNG figures",
    )
    parser.add_argument(
        "--probe-trials",
        type=int,
        default=50,
        help="Number of probe trials per probe block (default: 50)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=50,
        help="Accuracy block size for the 90-vs-180 figure (default: 50)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)

    # Per-rotation summary figures.
    for rot in args.rotations:
        out = plot_rotation_summary(rot, output_dir, figures_dir)
        print(f"Wrote {out}")

    # Combined 90-vs-180 block-accuracy figure, modeled after plot_simulation_2.
    if 90 in args.rotations and 180 in args.rotations:
        out = plot_90_vs_180_block_accuracy(
            output_dir, figures_dir, args.probe_trials, args.block_size
        )
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
