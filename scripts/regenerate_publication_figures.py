"""Regenerate presentation figures from saved results; never fit or evaluate models.

Usage: python scripts/regenerate_publication_figures.py --phase all
       python scripts/regenerate_publication_figures.py --phase 6
       python scripts/regenerate_publication_figures.py --only 5/noise 5/architecture
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from continuum_robot.kinematics import pcc_model  # noqa: E402
from publication_style import COLORS, INK, MUTED, REFERENCE, clean_axes, use_style  # noqa: E402

RESULTS = ROOT / "results" / "final"
OUTPUT = ROOT / "figures" / "publication"
ONLY: set[str] | None = None
DATA = ROOT / "data" / "final"
EXPERIMENTS = ("random", "sparse_2", "sparse_5", "sparse_10", "region_1", "region_2", "region_3")
METHODS = ("PCC", "Linear", "Ridge2", "Ridge3", "KNN", "FFNN")


def read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Saved source required for figure is missing: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def save(fig, phase: int, name: str, vector: bool = True) -> None:
    if ONLY is not None and f"{phase}/{name}" not in ONLY:
        plt.close(fig)
        return
    folder = OUTPUT / f"phase{phase}"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    if vector:
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Created {folder.relative_to(ROOT)}/{name}.png" + (" (+ SVG, PDF)" if vector else ""))


def phase1() -> None:
    fig = plt.figure(figsize=(7.1, 3.35), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    commands = [(0, 0, 0), (8, 0, 0), (0, 8, 0), (6, 6, 0)]
    colors = [REFERENCE, COLORS["PCC"], COLORS["FFNN"], COLORS["KNN"]]
    for command, color in zip(commands, colors):
        x, y, z, _ = pcc_model.pcc_shape(*command)
        ax.plot(x, y, z, color=color, linewidth=1.8, label=str(command))
        ax.scatter([x[-1]], [y[-1]], [z[-1]], color=color, s=12)
    ax.set(xlabel="X [mm]", ylabel="Y [mm]", zlabel="Z [mm]", xlim=(-55, 55), ylim=(-55, 55), zlim=(0, 110))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-65)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.line.set_color("#adb8b1")
    ax.legend(title="Tendon shortening [mm]", loc="upper left", bbox_to_anchor=(-.05, 1.05), frameon=False, fontsize=7)
    ax2 = fig.add_subplot(122)
    points = []
    levels = np.linspace(0, 10, 11)
    for i in range(3):
        for j in range(i + 1, 3):
            for a in levels:
                for b in levels:
                    dl = [0.0, 0.0, 0.0]
                    dl[i], dl[j] = a, b
                    points.append(pcc_model.pcc_forward(*dl)[:3])
    points = np.unique(np.asarray(points).round(7), axis=0)
    ax2.scatter(points[:, 0], points[:, 1], s=3, c=points[:, 2], cmap="viridis", rasterized=True)
    ax2.set(xlabel="X [mm]", ylabel="Y [mm]", aspect="equal")
    clean_axes(ax2, "both")
    ax2.set_title("Analytical reachable tips · 1 mm grid · max. 2 active", loc="left", fontsize=7, color=MUTED, pad=9)
    save(fig, 1, "analytical_geometry_and_workspace", vector=False)


def phase2() -> None:
    frame = read(DATA / "dataset_3.csv")
    subset = frame.nlargest(8, "dXYZ")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained")
    ax = axes[0]
    for row in subset.itertuples(index=False):
        ax.plot([row.X_pcc, row.X_real], [row.Y_pcc, row.Y_real], color=COLORS["PCC"], alpha=.55, linewidth=1)
    ax.scatter(subset.X_pcc, subset.Y_pcc, s=23, color=COLORS["PCC"], label="PCC")
    ax.scatter(subset.X_real, subset.Y_real, s=28, facecolors="white", edgecolors=COLORS["FFNN"], label="Synthetic reference")
    ax.set(xlabel="X [mm]", ylabel="Y [mm]", aspect="equal")
    clean_axes(ax, "both")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02),
              borderaxespad=0, fontsize=7)
    axes[1].hist(frame.dXYZ, bins=45, color=COLORS["PCC"], edgecolor="white", linewidth=.3)
    axes[1].set(xlabel="Residual norm [mm]", ylabel="Samples")
    clean_axes(axes[1])
    axes[1].set_title(f"N = {len(frame):,} · eight largest residual vectors shown at left",
                      loc="right", fontsize=7, color=MUTED, pad=9)
    save(fig, 2, "synthetic_reference_and_residuals")

    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    # Journal-style, explicitly routed diagram. Coordinates are in a fixed
    # 120 × 61 design grid; connectors never depend on an automatic layout.
    fig, ax = plt.subplots(figsize=(11.4, 6.0))
    fig.subplots_adjust(left=.025, right=.985, bottom=.035, top=.97)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 61)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([2, 118], [31.5, 31.5], color="#d9dfdb", linewidth=.8)
    ax.text(3, 59, "(a)  Residual model training", color=INK, fontsize=11, weight="semibold", va="center")
    ax.text(3, 29, "(b)  Inference and held-out evaluation", color=INK, fontsize=11, weight="semibold", va="center")

    neutral = "#8c9992"
    copper = COLORS["PCC"]
    green = COLORS["FFNN"]

    def node(x, y, w, h, label, *, border=neutral, fill="white", detail=None, size=9):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=.9, edgecolor=border, facecolor=fill))
        if detail is None:
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size, color=INK)
        else:
            ax.text(x + w / 2, y + h * .65, label, ha="center", va="center", fontsize=size, color=INK)
            ax.text(x + w / 2, y + h * .28, detail, ha="center", va="center", fontsize=8, color=MUTED)

    def route(*points, color=neutral, dashed=False):
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot((start[0], end[0]), (start[1], end[1]), color=color,
                    linewidth=1.0, linestyle="--" if dashed else "-")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=8, linewidth=1.0, color=color,
                                     linestyle="--" if dashed else "-"))

    # (a) Two reference branches produce a residual target; the original
    # tendon command independently enters the training-pair input.
    node(4, 43, 15, 6, "Tendon shortening", detail=r"$\Delta\ell=[\Delta\ell_1,\Delta\ell_2,\Delta\ell_3]$")
    node(25, 51, 15, 6, "Analytical PCC", border=copper, fill="#fcf8f5")
    node(25, 37, 15, 6, "Synthetic reference", border=neutral, fill="#f7f8f7")
    node(45, 51, 11, 6, r"$\mathbf{p}_{\mathrm{PCC}}$", border=copper, fill="#fcf8f5", size=9)
    node(45, 37, 11, 6, r"$\mathbf{p}_{\mathrm{syn}}$", border=neutral, fill="#f7f8f7", size=9)
    node(62, 43, 16, 6, "Residual target",
         detail=r"$\Delta\mathbf{p}=\mathbf{p}_{\mathrm{syn}}-\mathbf{p}_{\mathrm{PCC}}$", size=8)
    node(83, 43, 12, 6, "Training pairs", detail=r"$(\Delta\ell,\Delta\mathbf{p})$")
    node(100, 43, 16, 6, "FFNN fitting", detail="train / validation", border=green, fill="#f5faf7")
    node(100, 34, 16, 6, "Trained predictor", detail=r"$f_{\mathrm{NN}}(\Delta\ell)$", border=green, fill="#f5faf7")

    route((19, 46), (22, 46), (22, 54), (25, 54))
    route((22, 46), (22, 40), (25, 40))
    route((40, 54), (45, 54), color=copper)
    route((40, 40), (45, 40))
    route((56, 54), (59, 54), (59, 47.5), (62, 47.5), color=copper)
    route((56, 40), (60, 40), (60, 44.5), (62, 44.5))
    route((78, 46), (83, 46))
    route((11.5, 43), (11.5, 33), (89, 33), (89, 43))
    ax.text(49, 35, r"training input $\Delta\ell$", fontsize=8, color=MUTED, ha="center")
    route((95, 46), (100, 46), color=green)
    route((108, 43), (108, 40), color=green)

    # (b) The trained model and PCC receive the same new command. The held-out
    # reference follows a separate dashed route into evaluation only.
    node(4, 13, 15, 6, "New tendon command", detail=r"$\Delta\ell$", size=8)
    node(26, 20, 15, 6, "Analytical PCC", border=copper, fill="#fcf8f5")
    node(26, 6, 15, 6, "Trained FFNN", detail=r"$f_{\mathrm{NN}}$ from (a)", border=green, fill="#f5faf7")
    node(46, 20, 12, 6, "PCC endpoint", detail=r"$\mathbf{p}_{\mathrm{PCC}}$", border=copper, fill="#fcf8f5")
    node(46, 6, 12, 6, "Predicted residual", detail=r"$f_{\mathrm{NN}}(\Delta\ell)$", border=green, fill="#f5faf7")
    ax.add_patch(Circle((66, 16), 2.3, edgecolor=INK, facecolor="white", linewidth=1.0))
    ax.text(66, 16, "+", ha="center", va="center", fontsize=12, color=INK)
    node(73, 13, 16, 6, "Corrected endpoint",
         detail=r"$\mathbf{p}_{\mathrm{corr}}=\mathbf{p}_{\mathrm{PCC}}+f_{\mathrm{NN}}(\Delta\ell)$",
         border=green, fill="#f5faf7", size=8)
    node(73, 3, 16, 6, "Held-out reference", detail=r"$\mathbf{p}_{\mathrm{syn}}$ · evaluation only",
         border=neutral, fill="#f7f8f7", size=8)
    ax.add_patch(Rectangle((98, 10), 19, 12, linewidth=.9,
                           edgecolor=neutral, facecolor="#f7f8f7"))
    ax.text(107.5, 20, "Held-out endpoint errors", ha="center", va="center", fontsize=9, color=INK)
    ax.text(107.5, 16.8, r"$\Vert\mathbf{p}_{\mathrm{syn}}-\mathbf{p}_{\mathrm{PCC}}\Vert_2$",
            ha="center", va="center", fontsize=8, color=copper)
    ax.text(107.5, 13.1, r"$\Vert\mathbf{p}_{\mathrm{syn}}-\mathbf{p}_{\mathrm{corr}}\Vert_2$",
            ha="center", va="center", fontsize=8, color=green)

    route((19, 17), (22, 17), (22, 23), (26, 23))
    route((22, 17), (22, 9), (26, 9))
    route((41, 23), (46, 23), color=copper)
    route((41, 9), (46, 9), color=green)
    route((58, 23), (66, 23), (66, 18.3), color=copper)
    route((58, 9), (66, 9), (66, 13.7), color=green)
    route((66, 23), (66, 27), (94, 27), (94, 19), (98, 19), color=copper)
    route((68.3, 16), (73, 16), color=green)
    route((89, 16), (98, 16), color=green)
    route((19, 14), (20, 14), (20, 4), (70, 4), (70, 6), (73, 6), dashed=True)
    route((89, 6), (94, 6), (94, 13), (98, 13), dashed=True)
    save(fig, 2, "residual_compensation_pipeline")


def phase3() -> None:
    base = RESULTS / "phase3_forward_compensation"
    rows = read(base / "phase3_metrics.csv")
    boundary = read(base / "phase3_boundary_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained", sharey=False)
    for ax, data, caption in zip(axes, (rows, boundary), ("Full held-out test", "Boundary / large bend")):
        names = data.method.tolist()
        ax.barh(range(len(names)), data.RMSE_norm, color=[COLORS.get(name, MUTED) for name in names], height=.66)
        ax.set_yticks(range(len(names)), [name.replace("PCC + ", "+ ") for name in names])
        ax.invert_yaxis(); ax.set_xlabel("Euclidean RMSE [mm]")
        ax.text(.98, .02, f"{caption}; N = {int(data.N.iloc[0]):,}", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
        clean_axes(ax, "x")
    save(fig, 3, "forward_model_rmse")

    fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
    selected = rows[rows.method.isin(["PCC", "PCC + NN"])]
    x = np.arange(3); width = .34
    for offset, row in zip((-.17, .17), selected.itertuples(index=False)):
        values = [row.RMSE_X, row.RMSE_Y, row.RMSE_Z]
        ax.bar(x + offset, values, width, label=row.method, color=COLORS[row.method])
    ax.set_xticks(x, ["X", "Y", "Z"]); ax.set(ylabel="Per-axis RMSE [mm]")
    ax.legend(frameon=False); clean_axes(ax)
    save(fig, 3, "forward_axis_error")
    print("Phase 3 per-sample error distribution and numeric loss history are not saved here; original plots remain in results/final/phase3_forward_compensation/.")


def phase4() -> None:
    sources = [("phase4_ik_validation", "deterministic"), ("phase4_ik_validation_noise05", "noise_05")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained", sharey=True)
    for ax, (source, caption) in zip(axes, sources):
        rows = read(RESULTS / source / "phase4_ik_results.csv")
        for method in ("PCC IK", "PCC+NN IK"):
            values = rows.loc[rows.method == method, "err_norm"]
            ax.hist(values, bins=np.linspace(0, max(5, rows.err_norm.max()), 24), alpha=.64, label=method, color=COLORS[method])
        ax.set(xlabel="Reached − target norm [mm]", ylabel="Target count")
        ax.text(.96, .95, caption, transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
        clean_axes(ax)
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.22), ncol=2)
    save(fig, 4, "ik_error_distributions")

    rows = read(RESULTS / "phase4_ik_validation" / "phase4_ik_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05), layout="constrained")
    for ax, method in zip(axes, ("PCC IK", "PCC+NN IK")):
        data = rows.loc[rows.method == method]
        ax.scatter(data.target_x, data.target_y, s=15, color=REFERENCE, label="Target")
        ax.scatter(data.reached_x, data.reached_y, s=17, facecolors="none", edgecolors=COLORS[method], label="Reached")
        for row in data.itertuples(index=False):
            ax.plot([row.target_x, row.reached_x], [row.target_y, row.reached_y], color=COLORS[method], alpha=.32, linewidth=.6)
        ax.set(xlabel="X [mm]", ylabel="Y [mm]", aspect="equal")
        ax.text(.03,.97,method,transform=ax.transAxes,va="top",fontsize=9,color=INK)
        clean_axes(ax, "both")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2)
    save(fig, 4, "target_vs_reached_xy")

    fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
    for method in ("PCC IK", "PCC+NN IK"):
        data = rows.loc[rows.method == method].sort_values("target_index")
        ax.plot(data.target_index, data.err_norm, marker="o", markersize=2.5, label=method, color=COLORS[method])
    ax.set(xlabel="Sampled target index (not a trajectory)", ylabel="Reached − target norm [mm]")
    ax.legend(frameon=False); clean_axes(ax)
    save(fig, 4, "ik_error_by_target")

    fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
    groups = [name for name in rows.target_group.unique()]
    x = np.arange(len(groups)); width = .35
    for offset, method in zip((-.175, .175), ("PCC IK", "PCC+NN IK")):
        data = rows.loc[rows.method == method]
        values = [np.sqrt(np.mean(np.square(data.loc[data.target_group == group, "err_norm"]))) for group in groups]
        ax.bar(x + offset, values, width, label=method, color=COLORS[method])
    ax.set_xticks(x, [name.replace("_", " ") for name in groups])
    ax.set(ylabel="Reached − target RMSE [mm]")
    ax.legend(frameon=False); clean_axes(ax)
    save(fig, 4, "ik_error_by_target_group")


def phase5() -> None:
    base = RESULTS / "summer_experiments"
    studies = [
        ("dataset_size", "dataset_size", "Training-set size", "Training samples", "dataset_size"),
        ("noise", "sigma_mm", "Test observation noise", "Gaussian σ [mm]", "noise"),
        ("generalization", "test_range", "Actuation-range generalization", "Test range", "generalization"),
        ("architecture", "architecture", "Network capacity", "Architecture", "architecture"),
    ]
    for name, xfield, caption, xlabel, filename in studies:
        rows = read(base / f"{name}_metrics.csv")
        fig, ax = plt.subplots(figsize=(5.5, 3.0), layout="constrained")
        if name in ("dataset_size", "noise"):
            for method, data in rows.groupby("method", sort=False):
                ax.plot(data[xfield], data.RMSE_norm, marker="o", markersize=4, color=COLORS.get(method, COLORS["FFNN"]), label=method)
            if rows.method.nunique() > 1: ax.legend(frameon=False)
        else:
            labels = [str(row[xfield]) + (" / " + str(row.method) if name == "generalization" else "") for _, row in rows.iterrows()]
            methods = rows["method"] if "method" in rows.columns else ["FFNN"] * len(rows)

            ax.bar(
                range(len(rows)),
                rows["RMSE_norm"],
                color=[COLORS.get(method, COLORS["FFNN"]) for method in methods],
                width=.63
            )
            ax.set_xticks(range(len(rows)), labels, rotation=20 if len(rows) > 4 else 0, ha="right" if len(rows) > 4 else "center")
        ax.set(xlabel=xlabel if name in ("dataset_size", "noise") else None, ylabel="Euclidean RMSE [mm]")
        if name == "noise":
            ax.set_title("Saved model evaluated only; no retraining", loc="right", fontsize=7, color=MUTED, pad=9)
        if name == "architecture":
            ax.set_title("Small numerical differences; no uncertainty bars", loc="right", fontsize=7, color=MUTED, pad=9)
        clean_axes(ax)
        save(fig, 5, filename)


def phase6() -> None:
    base = RESULTS / "phase6_review_v2"
    all_rows = read(base / "all_metrics.csv")
    random = read(base / "random" / "predictions.csv")
    metrics = all_rows[all_rows.experiment == "random"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    axes[0].scatter(random.x_real, random.y_real, s=1.8, alpha=.3, color=REFERENCE, rasterized=True)
    axes[0].set(xlabel="Measured X [mm]", ylabel="Measured Y [mm]", aspect="equal")
    axes[0].text(.02,.98,f"N = {len(random):,}; saved test split",transform=axes[0].transAxes,va="top",fontsize=7,color=MUTED)
    clean_axes(axes[0], "both")
    ordered = metrics.set_index("method").reindex(METHODS)
    axes[1].barh(range(len(METHODS)), ordered.RMSE_norm, color=[COLORS[name] for name in METHODS])
    axes[1].set_yticks(range(len(METHODS)), METHODS); axes[1].invert_yaxis()
    axes[1].set(xlabel="Endpoint RMSE [mm]"); clean_axes(axes[1], "x")
    save(fig, 6, "measured_workspace_and_random_accuracy", vector=False)

    fig, ax = plt.subplots(figsize=(5.6, 3.1), layout="constrained")
    for method in ("PCC", "KNN", "FFNN"):
        values = np.sort(random[f"e_{method}"].to_numpy(float))
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=method, color=COLORS[method])
    ax.set(xlabel="Endpoint error [mm]", ylabel="Empirical cumulative fraction", ylim=(0, 1.01))
    ax.legend(frameon=False, loc="lower right"); clean_axes(ax)
    save(fig, 6, "random_error_cdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for method in METHODS[1:]:
        data = all_rows[all_rows.method == method].set_index("experiment")
        axes[0].plot([.2,.5,1.0], [data.loc[f"sparse_{i}","RMSE_norm"] for i in (2,5,10)], marker="o", markersize=3, label=method, color=COLORS[method])
    axes[0].set(xlabel="Training grid spacing [mm]", ylabel="Test endpoint RMSE [mm]", xticks=[.2,.5,1.0])
    clean_axes(axes[0]); axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1.02),
                                       borderaxespad=0, ncol=3, fontsize=7)
    width=.14; centers=np.arange(3)
    for index, method in enumerate(METHODS[1:]):
        data=all_rows[all_rows.method==method].set_index("experiment")
        axes[1].bar(centers + (index-2)*width, [data.loc[f"region_{i}","RMSE_norm"] for i in (1,2,3)], width, color=COLORS[method])
    axes[1].set_xticks(centers,["Region 1","Region 2","Region 3"])
    axes[1].set(ylabel="Test endpoint RMSE [mm]"); clean_axes(axes[1])
    save(fig, 6, "sparse_and_region_generalization")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    x=np.arange(3)
    for offset, method in zip((-.16,.16),("PCC","FFNN")):
        row=metrics.loc[metrics.method==method].iloc[0]
        axes[0].bar(x+offset,[row.RMSE_X,row.RMSE_Y,row.RMSE_Z],.3,label=method,color=COLORS[method])
    axes[0].set_xticks(x,["X","Y","Z"]);axes[0].set(ylabel="Axis RMSE [mm]")
    axes[0].legend(frameon=False);clean_axes(axes[0])
    paired=read(base / "paired_legacy_comparison.csv")
    paired=paired[(paired.experiment=="random") & paired.method.isin(METHODS)]
    x=np.arange(len(paired))
    axes[1].scatter(x-.08,paired.old_RMSE_mm,color="#85928b",label="Earlier version",s=22)
    axes[1].scatter(x+.08,paired.new_RMSE_mm,color=COLORS["FFNN"],label="Review v2",s=22)
    for i,row in enumerate(paired.itertuples(index=False)):
        axes[1].plot([i-.08,i+.08],[row.old_RMSE_mm,row.new_RMSE_mm],color="#b4beb7",linewidth=.8)
    axes[1].set_xticks(x,paired.method,rotation=35,ha="right")
    axes[1].set(ylabel="Random-test RMSE [mm]")
    axes[1].legend(frameon=False,fontsize=7);clean_axes(axes[1])
    save(fig, 6, "axis_and_paired_version_comparison")

    plane = random[(random.l3 == 0) & (random.l1 > 0) & (random.l2 > 0)]
    if not plane.empty:
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained", sharex=True, sharey=True)
        cap = float(metrics.loc[metrics.method == "PCC", "P95_norm"].iloc[0])
        for ax, method in zip(axes, ("PCC", "FFNN")):
            artist = ax.scatter(plane.l1 / 10, plane.l2 / 10, c=plane[f"e_{method}"], cmap="viridis",
                                vmin=0, vmax=cap, s=12, edgecolors="none", rasterized=True)
            ax.set(xlabel="Tendon 1 shortening [mm]", ylabel="Tendon 2 shortening [mm]")
            ax.set_title(method, loc="left", color=INK, fontsize=9, pad=8)
            clean_axes(ax, "both")
        fig.suptitle("Endpoint error · common 0–P95(PCC) scale", fontsize=8, color=MUTED)
        fig.colorbar(artist, ax=axes, label="Error [mm]", shrink=.84, pad=.02)
        save(fig, 6, "plane12_error_map", vector=False)

    history_path = ROOT / "artifacts" / "phase6_review_v2" / "random" / "FFNN_history.csv"
    if history_path.is_file():
        history = read(history_path)
        fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
        ax.plot(history.epoch, history.train_MSE_scaled, label="Training", color=COLORS["FFNN"])
        ax.plot(history.epoch, history.validation_MSE_scaled, label="Validation", color=COLORS["PCC"])
        ax.set(xlabel="Epoch", ylabel="Scaled residual MSE")
        ax.legend(frameon=False); clean_axes(ax)
        save(fig, 6, "random_ffnn_training_history")


def main() -> None:
    global ONLY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "1", "2", "3", "4", "5", "6"], default="all")
    parser.add_argument("--only", nargs="+", metavar="PHASE/FIGURE",
                        help="Write only named figures, for example 5/noise 5/architecture")
    args = parser.parse_args()
    ONLY = set(args.only) if args.only else None
    use_style()
    generators = {1: phase1, 2: phase2, 3: phase3, 4: phase4, 5: phase5, 6: phase6}
    for phase, generator in generators.items():
        if args.phase in ("all", str(phase)) and (ONLY is None or any(
                name.startswith(f"{phase}/") for name in ONLY)):
            generator()


if __name__ == "__main__":
    main()
