"""Rebuild the manuscript figures and pooled tables from the archived runs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pd_pinn import CASES, METHODS, Network, TAU, predict, reference


CASE_LABELS = {"taylor_green": "Taylor–Green vortex", "forced_multimode": "Forced multimode flow"}
METHOD_LABELS = {"standard": "Standard", "cartesian": "Cartesian", "polar": "Polar"}
COLORS = {"standard": "#415063", "cartesian": "#b36018", "polar": "#176d75"}
METRIC_KEYS = ("velocity_rel_l2", "pressure_rel_l2", "divergence_rms", "momentum_rms", "cpu_seconds", "optimizer_evaluations")


def read_runs(directory):
    with (directory / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["case"], row["method"], int(row["seed"])): {key: float(row[key]) for key in METRIC_KEYS}
        for row in rows
    }


def summarize(datasets, output):
    fieldnames = ["initial_points", "case", "method", "seeds"]
    for key in METRIC_KEYS:
        fieldnames.extend(f"{key}_{stat}" for stat in ("median", "min", "max"))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for count, data in datasets:
            for case in CASES:
                for method in METHODS:
                    rows = [row for (c, m, _), row in data.items() if (case, method) == (c, m)]
                    summary = {"initial_points": count, "case": case, "method": method, "seeds": len(rows)}
                    for key in METRIC_KEYS:
                        values = [row[key] for row in rows]
                        for stat, fn in (("median", np.median), ("min", np.min), ("max", np.max)):
                            summary[f"{key}_{stat}"] = fn(values)
                    writer.writerow(summary)


def metric_figure(data, count, figure_dir):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.25), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.10, hspace=0.10)
    for row, case in enumerate(CASES):
        seeds = sorted(seed for (c, m, seed) in data if c == case and m == "standard")
        for col, (key, label) in enumerate(
            (("velocity_rel_l2", "Relative velocity error (%)"), ("pressure_rel_l2", "Relative pressure error (%)"))
        ):
            ax = axes[row, col]
            values = np.array([[100 * data[case, method, seed][key] for method in METHODS] for seed in seeds])
            for measurements in values:
                ax.plot([0, 1, 2], measurements, color="#a9b1bb", linewidth=0.85, zorder=1)
            for j, method in enumerate(METHODS):
                ax.scatter(np.full(len(seeds), j), values[:, j], s=29, color=COLORS[method],
                           edgecolor="white", linewidth=0.45, zorder=2)
                median = np.median(values[:, j])
                ax.hlines(median, j - 0.17, j + 0.17, color="#182332", linewidth=2.0, zorder=3)
            ax.set_title(f"({chr(97 + 2*row + col)}) {CASE_LABELS[case]}", loc="left")
            ax.set_xticks([0, 1, 2], [METHOD_LABELS[m] for m in METHODS])
            ax.set_xlim(-0.26, 2.26)
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#e3e8eb", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, figure_dir / f"errors_{count}")


def field_figure(result_dir, figure_dir, seed=11):
    case = "forced_multimode"
    model = np.load(result_dir / f"{case}_polar_{seed}.npz")
    grid = 96
    coordinates = TAU * (np.arange(grid) + 0.5) / grid
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    points = np.column_stack((x.ravel(), y.ravel(), np.full(grid*grid, 0.5)))
    truth = reference(case, points)[0][0]
    estimate = predict(Network(int(model["width"])), model["weights"], points)[0]
    for fields in (truth, estimate):
        fields[:, 2] -= np.mean(fields[:, 2])

    fig = plt.figure(figsize=(8.1, 4.8), layout="constrained")
    gs = fig.add_gridspec(2, 5, width_ratios=(1, 1, 0.075, 1, 0.075))
    for row, (index, name) in enumerate(((0, "$u$"), (2, "Mean-free $p$"))):
        ref = truth[:, index].reshape(grid, grid)
        pred = estimate[:, index].reshape(grid, grid)
        error = np.abs(pred - ref)
        limit = np.maximum(np.max(np.abs(truth[:, index])), np.max(np.abs(estimate[:, index])))
        names = [f"Reference {name}", f"Polar PINN {name}", "Absolute error"]
        axes = [fig.add_subplot(gs[row, j]) for j in (0, 1, 3)]
        for j, (ax, field, heading) in enumerate(zip(axes, (ref, pred, error), names)):
            kwargs = dict(cmap="RdBu_r", vmin=-limit, vmax=limit) if j != 2 else dict(cmap="magma", vmin=0)
            plotted = ax.imshow(field, origin="lower", extent=(0, TAU, 0, TAU), interpolation="nearest", **kwargs)
            ax.set_title(f"({chr(97+3*row+j)}) {heading}", loc="left")
            ax.set_xticks((0, np.pi, TAU), ("0", "$\\pi$", "$2\\pi$"))
            ax.set_yticks((0, np.pi, TAU), ("0", "$\\pi$", "$2\\pi$"))
            if j == 0:
                ax.set_ylabel("$y$")
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel("$x$")
            if j in (1, 2):
                bar = fig.colorbar(plotted, cax=fig.add_subplot(gs[row, 2 if j == 1 else 4]))
                bar.ax.tick_params(labelsize=8)
    save_figure(fig, figure_dir / "multimode_fields")


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, default=Path("results"))
    parser.add_argument("--sparse", type=Path, default=Path("results_sparse"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.labelsize": 9.3, "axes.titlesize": 10,
        "axes.titleweight": "bold", "pdf.fonttype": 42,
    })
    data = [(256, read_runs(args.dense)), (16, read_runs(args.sparse))]
    summarize(data, args.output)
    for count, runs in data:
        metric_figure(runs, count, args.output)
    field_figure(args.dense, args.output)


if __name__ == "__main__":
    main()
