"""Plot each test year, seed, and lead from the completed rolling replay."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


EXPERIMENTAL = "experimental"
CONTROLS = (("control_rainfall", "Control 1"), ("control_cio", "Control 2"))
GROUPS = (EXPERIMENTAL, *(key for key, _ in CONTROLS))
MODELS = (*GROUPS, "persistence", "climatology")
LABELS = ("Experimental group (rainfall + CIO)", "Control 1 (rainfall only)", "Control 2 (CIO only)")
COLORS = ("#D55E00", "#0072B2", "#00845F")
MODEL_MARKERS = ("D", "o", "^")
MODEL_STYLES = ("--", "-", ":")
REGIONS = (("focus", "Focus region"), ("east_asia", "East Asia"))
METRICS = (("mean_grid_time_r", "Grid-cell temporal r", "%.2f"),
           ("rmse_mm", "RMSE (mm/24 h)", "%.2f"),
           ("mae_mm", "MAE (mm/24 h)", "%.2f"))
INK = "#162735"
SECONDARY = "#465a6a"
SEED_STYLES = ("-", "--", ":")
LEADS = np.arange(1, 21)


def load_rows(path, key_fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    entries = {}
    for row in rows:
        key = tuple(int(row[k]) if k in ("seed", "year", "lead_days") else row[k] for k in key_fields)
        if key in entries:
            raise ValueError(f"Duplicate record in {path.name}: {key}")
        entries[key] = row
    return entries


def read_scores(folder):
    run = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    protocol = run["protocol"]
    seeds, years = sorted(run["configuration"]["seeds"]), sorted(protocol["test"])
    fields = ("seed", "year", "lead_days", "region")
    scores = load_rows(folder / "metrics.csv", (*fields, "group"))
    paired = load_rows(folder / "paired_improvement.csv", (*fields, "control"))
    sample_keys = list(itertools.product(seeds, years, LEADS, (r for r, _ in REGIONS)))
    expect = {(s, y, lead, region, m) for s, y, lead, region in sample_keys for m in MODELS}
    expect_paired = {(s, y, lead, region, control)
                     for s, y, lead, region in sample_keys for control, _ in CONTROLS}
    if set(scores) != expect or set(paired) != expect_paired:
        raise ValueError("Expected complete 1–20 day scores for every seed, year, and region")
    for key, row in scores.items():
        if int(row["target_days"]) != protocol["target_days_per_lead"]:
            raise ValueError(f"Target count mismatch: {key}")
        if int(row["grid_cells"]) != {"focus": 629, "east_asia": 8181}[key[3]]:
            raise ValueError(f"Grid count mismatch: {key}")
    for key, record in paired.items():
        merged = scores[key[:-1] + (EXPERIMENTAL,)]
        for metric in ("mae", "rmse"):
            delta = float(scores[key][f"{metric}_mm"]) - float(merged[f"{metric}_mm"])
            np.testing.assert_allclose(float(record[f"{metric}_reduction_mm"]), delta, atol=1e-10)
    return scores, seeds, years


def series(scores, seed, year, region, model, metric):
    return np.asarray([float(scores[seed, year, lead, region, model][metric] or "nan") for lead in LEADS])


def header(fig, title, subtitle):
    fig.text(0.052, 0.965, title, size=27, weight="bold", color=INK, va="top")
    fig.text(0.052, 0.922, subtitle, size=12, color=SECONDARY, va="top")


def plot_scores(scores, seeds, years, output, *, average_seeds=False):
    fig, axes = plt.subplots(4, 3, figsize=(16, 13), dpi=175)
    fig.subplots_adjust(left=0.081, right=0.976, bottom=0.10, top=0.835, hspace=0.49, wspace=0.24)
    if average_seeds:
        seed_labels = ", ".join(map(str, seeds))
        header(fig, "ASTGRN scores averaged across random seeds",
               f"Each point averages seeds {seed_labels} equally within one test year, region, and lead time.")
    else:
        header(fig, "ASTGRN scores by lead time and random seed",
               "Each colored curve shows one training seed. Both test years contribute 112 target days at each lead.")
    model_keys = [Line2D([], [], color=color, lw=2.4, label=label, marker=marker,
                         ls=style if average_seeds else "-")
                  for color, label, marker, style in zip(COLORS, LABELS, MODEL_MARKERS, MODEL_STYLES)]
    model_keys.append(Line2D([], [], color="#58636b", lw=1.6, ls="-.", label="Training climatology"))
    legend = fig.legend(handles=model_keys, loc="upper left", bbox_to_anchor=(0.050, 0.899),
                        ncol=4, frameon=False, fontsize=10, borderaxespad=0)
    fig.add_artist(legend)
    if not average_seeds:
        seed_keys = [Line2D([], [], color=INK, lw=1.5, ls=style, label=str(seed))
                     for seed, style in zip(seeds, SEED_STYLES)]
        fig.legend(handles=seed_keys, loc="upper right", bbox_to_anchor=(0.976, 0.899), ncol=3,
                   title="Random seed", frameon=False, fontsize=9, borderaxespad=0)
    for i, (region, region_label) in enumerate(REGIONS):
        for j, (metric, label, fmt) in enumerate(METRICS):
            curves = {(year, model): np.stack([series(scores, seed, year, region, model, metric)
                                                for seed in seeds])
                      for year, model in itertools.product(years, (*GROUPS, "climatology"))}
            if average_seeds:
                curves = {key: values.mean(axis=0, keepdims=True) for key, values in curves.items()}
            pooled = np.concatenate(list(curves.values()))
            low, high = np.nanmin(pooled), np.nanmax(pooled)
            margin = (high - low) * 0.08
            for k, year in enumerate(years):
                ax = axes[i * len(years) + k, j]
                ax.set_title(f"{year}  {region_label}  ·  {label}", loc="left", size=11, pad=9, color=INK)
                if metric == "mean_grid_time_r":
                    ax.axhline(0, lw=0.75, color="#b0bac2", zorder=0)
                baseline = curves[year, "climatology"][0]
                ax.plot(LEADS, baseline, color="#58636b", lw=1.65, ls="-.", zorder=2)
                for arm, (model, color, marker) in enumerate(zip(GROUPS, COLORS, MODEL_MARKERS)):
                    styles = (MODEL_STYLES[arm],) if average_seeds else SEED_STYLES
                    for values, style in zip(curves[year, model], styles):
                        ax.plot(LEADS, values, color=color, ls=style, marker=marker, zorder=3,
                                markevery=None if average_seeds else (arm, 6),
                                markersize=4.3 if average_seeds else 3.1,
                                lw=2.2 if average_seeds else 1.5, alpha=0.94)
                ax.set_xlim(1, 20)
                ax.set_ylim(low - margin, high + margin)
                ax.set_xticks((1, 5, 10, 15, 20))
                ax.set_xlabel("Lead time (days)" if i == len(REGIONS) - 1 and k == len(years) - 1 else "")
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
                ax.grid(axis="y", color="#dfe6eb", linewidth=0.7)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["bottom", "left"]].set_color("#a7b4bf")
                ax.tick_params(labelsize=9, colors=SECONDARY)
    fig.text(0.052, 0.034,
             "Higher r and lower RMSE or MAE are better. Both years share the same limits within each region and metric.",
             size=10.5, color=SECONDARY)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def plot_deltas(scores, seeds, years, output):
    runs = list(itertools.product(years, seeds))
    comparisons = [(region, region_label, base, base_label)
                   for base, base_label in CONTROLS
                   for region, region_label in REGIONS]
    values = {}
    scales = []
    for metric, _, _ in METRICS:
        for region, _, base, _ in comparisons:
            values[region, base, metric] = np.asarray([
                (series(scores, seed, year, region, EXPERIMENTAL, metric)
                 - series(scores, seed, year, region, base, metric))
                * (1 if metric == "mean_grid_time_r" else -1)
                for year, seed in runs
            ])
        bound = max(np.nanmax(np.abs(values[region, base, metric])) for region, _, base, _ in comparisons)
        scales.append(float(bound))
    cmap = LinearSegmentedColormap.from_list("benefit", ("#ac481b", "#f5f7f8", "#05767c")).with_extremes(bad="#b8bdc3")
    fig = plt.figure(figsize=(17, 12), dpi=175)
    gs = fig.add_gridspec(5, 3, height_ratios=(1, 1, 1, 1, 0.13), left=0.104, right=0.975,
                          bottom=0.113, top=0.852, hspace=0.49, wspace=0.43)
    header(fig, "Experimental group versus each control",
           "Teal indicates improvement and orange indicates deterioration. Each cell is one test year, seed, and lead.")
    for col, ((metric, label, _), bound) in enumerate(zip(METRICS, scales)):
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
        for row, (region, name, base, base_label) in enumerate(comparisons):
            ax = fig.add_subplot(gs[row, col])
            image = ax.imshow(values[region, base, metric], norm=norm, cmap=cmap, interpolation="nearest",
                              aspect="auto", extent=(0.5, 20.5, len(runs) - 0.5, -0.5))
            ax.set_title(f"{name} · vs {base_label} · {label}", loc="left", pad=8, size=9.7, color=INK)
            ax.axhline(len(seeds) - 0.5, color="#5d717d", lw=1)
            ax.set(xticks=LEADS, yticks=np.arange(len(runs)),
                   yticklabels=[f"{year} · {seed}" for year, seed in runs])
            ax.set_xticks(np.arange(1.5, 20.5), minor=True)
            ax.set_yticks(np.arange(0.5, len(runs) - 0.5), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.45)
            ax.tick_params(axis="both", which="both", length=0, labelsize=7.7, pad=3, colors=SECONDARY)
            ax.spines[:].set_visible(False)
        colorbar = fig.colorbar(image, cax=fig.add_subplot(gs[-1, col]), orientation="horizontal",
                                ticks=(-bound, 0, bound), format=FormatStrFormatter("%+.3f"))
        colorbar.ax.tick_params(labelsize=9, length=2)
        colorbar.outline.set_visible(False)
    fig.text(0.052, 0.052, "Columns show lead time in days. Rows show test year and seed.",
             size=10.5, color=SECONDARY)
    fig.text(0.052, 0.027,
             "Improvement is experimental minus control for r and control minus experimental for errors. "
             "Each metric uses one symmetric scale.",
             size=10.5, color=SECONDARY)
    fig.savefig(output, facecolor="white")
    plt.close(fig)
    return dict((metric[0], [-bound, bound]) for metric, bound in zip(METRICS, scales))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.font is not None:
        fontManager.addfont(args.font)
    plt.rcParams.update({"font.family": FontProperties(fname=args.font).get_name() if args.font else "DejaVu Sans",
                         "axes.unicode_minus": False, "figure.facecolor": "white"})
    folder = args.results
    scores, seeds, years = read_scores(folder)
    plot_scores(scores, seeds, years, folder / "scores_by_lead.png")
    plot_scores(scores, seeds, years, folder / "mean_scores_by_lead.png", average_seeds=True)
    ranges = plot_deltas(scores, seeds, years, folder / "paired_changes.png")
    manifest = {
        "run": "cio_raincast_rolling_1_20_20261129",
        "input_sha256_lf": {
            name: hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("metrics.csv", "paired_improvement.csv", "run_manifest.json")
        },
        "test_years": years, "seeds": seeds, "leads_days": LEADS.tolist(), "paired_color_limits": ranges,
        "reference_in_absolute_figure": "training climatology",
        "model_colors": dict(zip(GROUPS, COLORS)),
        "mean_scores_aggregation": "equal-weight arithmetic mean across seeds per test year, region, and lead",
        "scope": "historical replay of archived data",
        "matplotlib": matplotlib.__version__, "numpy": np.__version__,
        "files": ["scores_by_lead.png", "mean_scores_by_lead.png", "paired_changes.png"],
    }
    (folder / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
