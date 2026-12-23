"""Tumor 3724: model-derived comparison of TWO T1 lineage subtrees.

Primary contrast: Tumor == '3724_NT_T1', subtree 17 versus subtree 56.
The other tumor sites and subtree 57 are NOT treated as matched controls.

Figures (PNG and true-vector SVG):
    Figure_3724_A_T1_GP_gene_response_violins
    Figure_3724_B_T1_GP_Gaussian_response_contrasts
    Figure_3724_C_decoder_gene_reliance
    Figure_3724_D_GP_response_abundance_check
    Figure_3724_E_subtree57_S1_vs_T1_decoder_response (optional)
    Figure_3724_F_cross_vs_within_subtree_responses (standalone extension)
    Figure_3724_G_cross_subtree_specificity_genes (standalone extension)

Core computation uses the TRAINED DeepTracing decoder and aligned final_latent.
No gene is selected by differential expression on observed counts. Observed
original UMI counts are used ONLY to assess abundance-related sensitivity.

Notebook example:
    from analyze_3724_model_derived_responses import analyze_3724_model_responses

    result = analyze_3724_model_responses(
        adata=pruned_adata,
        model=model,
        final_latent=final_latent,
        output_dir=RESULTS_DIR / "3724_model_derived_responses",
        # Pass latent_cell_names=cell_names if latents were loaded from disk.
    )

After an earlier plotting-only failure (do NOT rerun 24 T1 permutations):
    plot_saved_3724_responses(RESULTS_DIR / "3724_model_derived_responses")
    analyze_3724_subtree57_site_responses(
        adata=pruned_adata, model=model, final_latent=final_latent,
        output_dir=RESULTS_DIR / "3724_model_derived_responses",
    )

Additional lineage-specificity check (does NOT recompute Figures A-E):
    from analyze_3724_model_derived_responses import analyze_3724_cross_subtree_swaps
    cross = analyze_3724_cross_subtree_swaps(
        adata=pruned_adata, model=model, final_latent=final_latent,
        output_dir=RESULTS_DIR / "3724_model_derived_responses",
    )

Requirements: numpy, pandas, matplotlib, scipy and your trained model.

Scientific caveats:
* Decoder block swapping is an out-of-distribution perturbation in general.
* 'GP-associated' means model sensitivity, NOT causal lineage regulation.
* CIs are descriptive cell-resampling intervals, not biological-replicate CIs.
* Training/evaluation cell splitting mitigates visual selection bias but is
  NOT an independent test set for the already-trained model.
* Cross-versus-within donor swaps may have DIFFERENT latent distances; their
  raw decoder-response difference is a descriptive contrast, not a causal or
  distance-adjusted estimate of lineage-specific gene regulation.
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


GP_COLOR = "#477BAE"
GAUSSIAN_COLOR = "#E38C43"
DEFAULT_SUBTREE_COLORS = {
    "17": "#B13FFF",  # Purple
    "56": "#16C5D8",  # Cyan
}
PLOT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "svg.fonttype": "none",  # vector lines and editable SVG text
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#414141",
    "axes.labelcolor": "#252525",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
}


def _save(fig: plt.Figure, folder: Path, stem: str, dpi: int = 230) -> None:
    fig.savefig(folder / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(folder / f"{stem}.png", bbox_inches="tight", dpi=dpi)
    plt.show()
    plt.close(fig)


def _avoid_annotation_overlap(fig: plt.Figure, ax, annotations: list) -> None:
    """Resolve nearby gene-label overlaps and keep every label inside its axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    accepted = []
    for ann in annotations:
        # Prioritize previously added (usually highest-response) genes.
        anchor_dx = 5 if ann.xy[0] < np.mean(ax.get_xlim()) else -5
        directions = (anchor_dx, -anchor_dx)
        valid = False
        for dx in directions:
            for dy in (7, 18, -11, 29, -23, 40, -35, 52, -46):
                ann.set_position((dx, dy))
                ann.set_ha("left" if dx > 0 else "right")
                bounds = ann.get_window_extent(renderer)
                contained = (
                    bounds.x0 >= ax.bbox.x0 + 1
                    and bounds.x1 <= ax.bbox.x1 - 1
                    and bounds.y0 >= ax.bbox.y0 + 1
                    and bounds.y1 <= ax.bbox.y1 - 1
                )
                if contained and all(not bounds.overlaps(b) for b in accepted):
                    accepted.append(bounds)
                    valid = True
                    break
            if valid:
                break
        if not valid:
            # Too-crowded labels are better omitted than covered by others.
            ann.set_visible(False)


def _decode_log1p(model, latent: np.ndarray, n_genes: int,
                  batch_size: int) -> np.ndarray:
    """Decode NB mean; never standardize the decoder output."""
    result = np.asarray(
        model.batching_recon_samples(latent, batch_size=batch_size),
        dtype=np.float32,
    )
    if result.shape != (len(latent), n_genes):
        raise ValueError(
            f"Decoder returned {result.shape}; expected {(len(latent), n_genes)}. "
            "Check model input genes and latent dimensions."
        )
    if not np.isfinite(result).all() or (result < -1e-7).any():
        raise ValueError("Decoder returned a nonfinite or negative NB mean.")
    return np.log1p(np.maximum(result, 0.0))


def _get_original_log_counts(adata, indices: np.ndarray,
                             counts_layer: str) -> np.ndarray:
    """Read ONLY original integer UMI counts, never adata.X or scaled .raw.X."""
    if counts_layer not in adata.layers:
        raise KeyError(
            f"Missing adata.layers[{counts_layer!r}]. The 3724 analysis needs "
            "original UMI counts to correct GP-response abundance bias."
        )
    if "size_factors" not in adata.obs:
        raise KeyError("Missing adata.obs['size_factors'].")
    counts = adata.layers[counts_layer][indices, :]
    if hasattr(counts, "toarray"):
        counts = counts.toarray()
    counts = np.asarray(counts, dtype=np.float32)
    if counts.shape != (len(indices), adata.n_vars):
        raise ValueError("Count layer is not aligned with adata variables.")
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-5)):
        raise ValueError(
            f"adata.layers[{counts_layer!r}] is not nonnegative integer UMI "
            "counts. Do not use adata.X after normalization/log1p/scale."
        )
    factors = adata.obs["size_factors"].to_numpy(dtype=np.float32)[indices]
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("size_factors must be finite and strictly positive.")
    return np.log1p(counts / factors[:, None])


def _balanced_donors(
    recipients: np.ndarray,
    donor_groups: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose donors 50/50 from T1 subtree 17/56; always exclude oneself."""
    assignment = rng.integers(0, 2, size=len(recipients))
    donors = np.empty(len(recipients), dtype=np.int64)
    for group in range(2):
        mask = assignment == group
        pool = donor_groups[group]
        if not np.any(mask):
            continue
        draws = rng.integers(0, len(pool), size=int(mask.sum()))
        chosen = pool[draws]
        same = chosen == recipients[mask]
        # Deterministic circular advance is unbiased conditional on the draw.
        if np.any(same):
            chosen[same] = pool[(draws[same] + 1) % len(pool)]
        donors[mask] = chosen
    if np.any(donors == recipients):
        raise RuntimeError("Donor selection erroneously included a self-swap.")
    return donors


def _abundance_corrected_table(
    genes: np.ndarray,
    observed_means: np.ndarray,
    gp_abs: np.ndarray,
    ga_abs: np.ndarray,
    n_bins: int,
) -> pd.DataFrame:
    """Compare a GP response with genes of similar observed mean abundance."""
    if len(genes) < 2:
        raise ValueError("Need at least two modeled genes.")
    if np.unique(observed_means).size < 2:
        raise ValueError("All modeled genes have the same observed abundance.")
    bins = np.asarray(pd.qcut(
        observed_means, q=min(max(2, n_bins), len(genes)),
        labels=False, duplicates="drop",
    ), dtype=int)
    medians = np.empty(len(genes), dtype=np.float64)
    percentiles = np.empty(len(genes), dtype=np.float64)
    bin_sizes = np.empty(len(genes), dtype=int)
    for b in np.unique(bins):
        ix = np.flatnonzero(bins == b)
        medians[ix] = np.median(gp_abs[ix])
        percentiles[ix] = rankdata(gp_abs[ix], method="average") / len(ix)
        bin_sizes[ix] = len(ix)
    fractions = gp_abs / np.maximum(gp_abs + ga_abs, 1e-12)
    return pd.DataFrame({
        "gene": genes,
        "mean_observed_log1p_UMI_over_size_factor": observed_means,
        "GP_mean_absolute_decoder_response": gp_abs,
        "Gaussian_mean_absolute_decoder_response": ga_abs,
        "GP_response_fraction": fractions,
        "abundance_bin": bins + 1,
        "genes_in_abundance_bin": bin_sizes,
        "abundance_matched_GP_median": medians,
        "GP_response_above_abundance_median": gp_abs - medians,
        "GP_percentile_within_abundance_bin": percentiles,
    })


def _bootstrap_differences(
    x: np.ndarray, y: np.ndarray, n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell bootstrap on an N x (selected-gene) response matrix."""
    point = x.mean(axis=0) - y.mean(axis=0)
    results = np.empty((n_bootstrap, x.shape[1]), dtype=np.float32)
    for k in range(n_bootstrap):
        xx = x[rng.integers(0, len(x), size=len(x))]
        yy = y[rng.integers(0, len(y), size=len(y))]
        results[k] = xx.mean(axis=0) - yy.mean(axis=0)
    lo, hi = np.quantile(results, [0.025, 0.975], axis=0)
    return point, lo, hi


def _draw_main_violins(
    folder: Path, genes: list[str], vals: np.ndarray,
    labels: np.ndarray, subtree_colors: dict[str, str],
    site_name: str, group_names: tuple[str, str],
) -> None:
    n = len(genes)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    with plt.rc_context(PLOT_RC):
        fig, axs = plt.subplots(
            nrows, ncols, figsize=(4.15 * ncols, 3.45 * nrows),
            constrained_layout=True, squeeze=False,
        )
        for j, gene in enumerate(genes):
            ax = axs.flat[j]
            for pos, group in enumerate(group_names, start=1):
                v = vals[labels == group, j]
                if len(v) >= 4 and np.std(v) > 1e-7:
                    plot = ax.violinplot(
                        [v], positions=[pos], widths=0.72,
                        showmedians=False, showmeans=False, showextrema=False,
                    )
                    for body in plot["bodies"]:
                        body.set_facecolor(subtree_colors[group])
                        body.set_edgecolor("none")
                        body.set_alpha(0.72)
                median, q1, q3 = np.quantile(v, [0.50, 0.25, 0.75])
                ax.vlines(pos, q1, q3, color="#2E2E2E", lw=3.1, zorder=3)
                ax.hlines(median, pos - .13, pos + .13,
                          color="white", lw=2.3, zorder=4)
            ax.axhline(0, color="#858585", ls="--", lw=.9)
            ax.set_xticks([1, 2])
            ax.set_xticklabels([f"Subtree {g}" for g in group_names])
            ax.set_title(gene, fontweight="bold", fontsize=13)
            if j % ncols == 0:
                ax.set_ylabel("GP-associated decoder shift\n(log1p NB mean)")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axs.flat[n:]:
            ax.axis("off")
        sizes = [int(np.sum(labels == g)) for g in group_names]
        fig.suptitle(
            f"a  Tumor 3724: lineage-specific GP decoder responses within {site_name}\n"
            f"Evaluation cells: subtree {group_names[0]} n={sizes[0]}  |  "
            f"subtree {group_names[1]} n={sizes[1]}",
            fontsize=13, fontweight="bold",
        )
        _save(fig, folder, "Figure_3724_A_T1_GP_gene_response_violins")


def _draw_contrasts(
    folder: Path,
    table: pd.DataFrame,
    group_names: tuple[str, str],
    site_name: str,
) -> None:
    """
    Publication-style paired forest plot.

    GP and Gaussian decoder responses are displayed on the
    same row for each gene.

    Points: mean decoder response differences.
    Whiskers: cell-bootstrap 95% confidence intervals.

    No statistics are recalculated.
    """

    # ---------------------------------------------------------
    # 1. Prepare data
    # ---------------------------------------------------------
    plotted = (
        table.sort_values(
            "eval_GP_difference",
            ascending=True
        )
        .reset_index(drop=True)
    )

    genes = plotted["gene"].astype(str).tolist()
    n_genes = len(genes)

    y = np.arange(n_genes)

    gp = plotted["eval_GP_difference"].to_numpy(dtype=float)
    ga = plotted["eval_Gaussian_difference"].to_numpy(dtype=float)

    gp_low = plotted["GP_CI95_low"].to_numpy(dtype=float)
    gp_high = plotted["GP_CI95_high"].to_numpy(dtype=float)

    ga_low = plotted["Gaussian_CI95_low"].to_numpy(dtype=float)
    ga_high = plotted["Gaussian_CI95_high"].to_numpy(dtype=float)

    # Error bars are calculated from the original confidence intervals.
    gp_error = np.vstack([
        np.maximum(gp - gp_low, 0),
        np.maximum(gp_high - gp, 0),
    ])

    ga_error = np.vstack([
        np.maximum(ga - ga_low, 0),
        np.maximum(ga_high - ga, 0),
    ])

    # ---------------------------------------------------------
    # 2. Figure settings
    # ---------------------------------------------------------
    GP_C = "#356E9F"
    GA_C = "#D58B4B"
    CONNECTOR_C = "#C5CBD0"

    with plt.rc_context(PLOT_RC):

        fig, ax = plt.subplots(
            figsize=(5.4, 3.6),
            constrained_layout=True,
        )

        # -----------------------------------------------------
        # 3. Subtle horizontal guides
        # -----------------------------------------------------
        for yi in y:
            ax.axhline(
                yi,
                color="#F0F0F0",
                linewidth=0.65,
                zorder=0,
            )

        # Zero reference
        ax.axvline(
            0,
            color="#858585",
            linestyle=(0, (3, 3)),
            linewidth=0.9,
            zorder=1,
        )

        # -----------------------------------------------------
        # 4. Connect GP and Gaussian estimates
        # -----------------------------------------------------
        for i in range(n_genes):
            ax.plot(
                [ga[i], gp[i]],
                [y[i], y[i]],
                color=CONNECTOR_C,
                linewidth=1.35,
                solid_capstyle="round",
                zorder=2,
            )

        # -----------------------------------------------------
        # 5. Gaussian estimates: open diamonds
        # -----------------------------------------------------
        ax.errorbar(
            ga,
            y,
            xerr=ga_error,
            fmt="D",
            markersize=5.2,

            markerfacecolor="white",
            markeredgecolor=GA_C,
            markeredgewidth=1.35,

            ecolor=GA_C,
            elinewidth=1.0,
            capsize=2.2,
            capthick=1.0,

            linestyle="none",
            zorder=4,
        )

        # -----------------------------------------------------
        # 6. GP estimates: filled circles
        # -----------------------------------------------------
        ax.errorbar(
            gp,
            y,
            xerr=gp_error,
            fmt="o",
            markersize=5.8,

            markerfacecolor=GP_C,
            markeredgecolor="white",
            markeredgewidth=0.55,

            ecolor=GP_C,
            elinewidth=1.15,
            capsize=2.2,
            capthick=1.0,

            linestyle="none",
            zorder=5,
        )

        # -----------------------------------------------------
        # 7. Axes
        # -----------------------------------------------------
        ax.set_yticks(y)
        ax.set_yticklabels(
            genes,
            fontsize=10,
            fontstyle="italic",
        )

        ax.set_ylim(-0.55, n_genes - 0.45)

        # Symmetric x-axis
        max_effect = np.nanmax(
            np.abs(
                np.concatenate([
                    gp_low, gp_high,
                    ga_low, ga_high,
                ])
            )
        )

        x_limit = (
            np.ceil(max_effect * 1.08 / 0.5) * 0.5
        )

        x_limit = max(x_limit, 0.5)

        ax.set_xlim(-x_limit, x_limit)

        ax.set_xticks(
            np.arange(
                -x_limit,
                x_limit + 0.01,
                0.5,
            )
        )

        ax.set_xlabel(
            f"Decoder response difference "
            f"({group_names[0]} − {group_names[1]})",
            fontsize=10,
            labelpad=8,
        )

        # No internal title: use the manuscript caption.

        # -----------------------------------------------------
        # 8. Spines and ticks
        # -----------------------------------------------------
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)

        ax.spines["bottom"].set_color("#555555")
        ax.spines["bottom"].set_linewidth(0.8)

        ax.tick_params(
            axis="x",
            labelsize=9,
            length=3,
            width=0.8,
            color="#555555",
        )

        ax.tick_params(
            axis="y",
            length=0,
            pad=8,
        )

        # -----------------------------------------------------
        # 9. Compact legend
        # -----------------------------------------------------
        legend_elements = [
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=GP_C,
                markeredgecolor=GP_C,
                markersize=6,
                label="GP",
            ),
            Line2D(
                [0], [0],
                marker="D",
                color="none",
                markerfacecolor="white",
                markeredgecolor=GA_C,
                markeredgewidth=1.3,
                markersize=5.5,
                label="Gaussian",
            ),
        ]

        ax.legend(
            handles=legend_elements,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            frameon=False,
            fontsize=9,
            handletextpad=0.5,
            columnspacing=1.8,
            borderaxespad=0.0,
        )

        # -----------------------------------------------------
        # 10. Save SVG and PNG
        # -----------------------------------------------------
        _save(
            fig,
            folder,
            "Figure_3724_B_T1_GP_Gaussian_response_contrasts",
            dpi=300,
        )

def _draw_reliance(folder: Path, ranking: pd.DataFrame,
                   n_top: int, highlights: list[str]) -> None:
    gp = ranking["GP_mean_absolute_decoder_response"].to_numpy()
    ga = ranking["Gaussian_mean_absolute_decoder_response"].to_numpy()
    fraction = ranking["GP_response_fraction"].to_numpy()
    xmax = max(float(np.max(gp)), float(np.max(ga)), 1e-5)
    with plt.rc_context(PLOT_RC):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(13.3, 5.5),
            gridspec_kw={"width_ratios": [1.05, 1]},
            constrained_layout=True,
        )
        scatter = ax.scatter(gp, ga, s=34, alpha=.85, c=fraction,
                             cmap="coolwarm", vmin=0, vmax=1)
        ax.plot([0, xmax], [0, xmax], ls="--", color="#777777", lw=1)
        ax.set_xlim(-.04 * xmax, 1.15 * xmax)
        ax.set_ylim(-.04 * xmax, 1.12 * xmax)
        ax.set_xlabel("GP mean absolute decoder response (log1p)")
        ax.set_ylabel("Gaussian mean absolute decoder response (log1p)")
        ax.set_title("a  Trained-decoder gene reliance (T1)",
                     weight="bold", loc="left")
        labels = list(dict.fromkeys(
            list(ranking.nlargest(4, "GP_mean_absolute_decoder_response")["gene"])
            + list(ranking.nlargest(2, "Gaussian_mean_absolute_decoder_response")["gene"])
            + highlights[:3]
        ))
        pos = ranking.set_index("gene")
        anns = []
        for gene in labels:
            if gene not in pos.index:
                continue
            row = pos.loc[gene]
            xx = float(row["GP_mean_absolute_decoder_response"])
            yy = float(row["Gaussian_mean_absolute_decoder_response"])
            anns.append(ax.annotate(
                gene, (xx, yy), xytext=(-5 if xx > .8 * xmax else 5, 5),
                textcoords="offset points", fontsize=8,
                ha="right" if xx > .8 * xmax else "left",
            ))
        cb = fig.colorbar(scatter, ax=ax, fraction=.047, pad=.02)
        cb.set_label("GP / (GP + Gaussian)")
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        chosen = ranking.nlargest(min(n_top, len(ranking)),
                                  "GP_mean_absolute_decoder_response").iloc[::-1]
        loc = np.arange(len(chosen))
        bx.barh(loc + .17, chosen["GP_mean_absolute_decoder_response"],
                height=.34, color=GP_COLOR, label="GP")
        bx.barh(loc - .17, chosen["Gaussian_mean_absolute_decoder_response"],
                height=.34, color=GAUSSIAN_COLOR, label="Gaussian")
        bx.set_yticks(loc)
        bx.set_yticklabels(chosen["gene"])
        bx.set_xlabel("Mean absolute decoder response (log1p)")
        bx.set_title("b  Genes ranked by GP response", loc="left", weight="bold")
        bx.legend(loc="lower right", frameon=False)
        for axis in (ax, bx):
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        _avoid_annotation_overlap(fig, ax, anns)
        _save(fig, folder, "Figure_3724_C_decoder_gene_reliance")


def _draw_abundance(folder: Path, ranking: pd.DataFrame,
                    highlights: list[str], n_top: int = 12) -> float:
    xkey = "mean_observed_log1p_UMI_over_size_factor"
    ykey = "GP_mean_absolute_decoder_response"
    x, y = ranking[xkey].to_numpy(), ranking[ykey].to_numpy()
    rho, _ = spearmanr(x, y)
    with plt.rc_context(PLOT_RC):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(13.3, 5.4),
            gridspec_kw={"width_ratios": [1.06, 1]},
            constrained_layout=True,
        )
        frac = ranking["GP_response_fraction"].to_numpy()
        scatter = ax.scatter(x, y, c=frac, cmap="coolwarm", vmin=0,
                             vmax=1, s=34, alpha=.86)
        for _, part in ranking.groupby("abundance_bin"):
            ax.scatter(part[xkey].median(), part[ykey].median(), s=38,
                       color="#262626", marker="D", zorder=4)
        ax.scatter([], [], s=32, color="#262626", marker="D",
                   label="Within-bin median")
        ax.legend(frameon=False, loc="lower right", fontsize=8)
        ax.set_title(
            f"a  GP response versus observed abundance  (Spearman ρ={rho:.3f})",
            loc="left", fontsize=11, weight="bold",
        )
        ax.set_xlabel("Observed mean log1p(original UMI / size factor)")
        ax.set_ylabel("GP mean absolute decoder response (log1p)")
        ax.margins(x=.10, y=.17)
        to_annotate = list(dict.fromkeys(
            list(ranking.nlargest(3, ykey)["gene"]) + highlights[:3]
        ))
        row_lookup = ranking.set_index("gene")
        anns = []
        for g in to_annotate:
            if g not in row_lookup.index:
                continue
            v = row_lookup.loc[g]
            xx, yy = float(v[xkey]), float(v[ykey])
            anns.append(ax.annotate(
                g, (xx, yy), xytext=(-5 if xx > np.median(x) else 5, 6),
                textcoords="offset points", fontsize=8,
                ha="right" if xx > np.median(x) else "left",
            ))
        cb = fig.colorbar(scatter, ax=ax, fraction=.047, pad=.02)
        cb.set_label("GP / (GP + Gaussian)")
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        chosen = ranking.nlargest(
            min(n_top, len(ranking)), "GP_response_above_abundance_median"
        ).iloc[::-1]
        bx.barh(np.arange(len(chosen)),
                chosen["GP_response_above_abundance_median"],
                height=.67, color=GP_COLOR)
        bx.set_yticks(np.arange(len(chosen)))
        bx.set_yticklabels(chosen["gene"])
        bx.set_xlabel("GP response − same-abundance-bin GP median")
        bx.set_title("b  Abundance-adjusted GP response", loc="left",
                     weight="bold")
        bx.axvline(0, color="#999999", lw=.9)
        for axis in (ax, bx):
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        _avoid_annotation_overlap(fig, ax, anns)
        _save(fig, folder, "Figure_3724_D_GP_response_abundance_check")
    return float(rho)


def plot_saved_3724_responses(output_dir, n_top_bar_genes: int = 12,
                              subtree_colors=None) -> dict:
    """Replot Figures A-D from existing NPZ/CSV without ANY decoder forward pass.

    Useful if the previous calculation completed but older Matplotlib failed
    during drawing. This function does not require AnnData, latents or a model.
    """
    folder = Path(output_dir)
    # This script's older NPZ stored pandas-derived gene labels as object
    # arrays. Loading this OWN output requires pickle support; do not pass
    # third-party or untrusted NPZ files to this helper.
    with np.load(folder / "sampled_per_cell_decoder_responses.npz",
                 allow_pickle=True) as saved:
        genes = np.asarray(saved["genes"]).astype(str)
        split = np.asarray(saved["split"]).astype(str)
        clades = np.asarray(saved["subtree"]).astype(str)
        sites = np.asarray(saved["tumor_site"]).astype(str)
        eval_gp = np.asarray(saved["GP_signed"])[split == "evaluation"]
    table = pd.read_csv(folder / "selected_gene_T1_17_vs_56_heldout_contrasts.csv")
    ranking = pd.read_csv(folder / "all_genes_training_decoder_reliance_abundance.csv")
    chosen = table["gene"].astype(str).tolist()
    gene_index = {g: i for i, g in enumerate(genes)}
    indices = [gene_index[g] for g in chosen]
    eval_clades = clades[split == "evaluation"]
    selected_groups = ("17", "56")
    site = str(sites[0])
    palette = {**DEFAULT_SUBTREE_COLORS, **(subtree_colors or {})}
    _draw_main_violins(folder, chosen, eval_gp[:, indices], eval_clades,
                       palette, site, selected_groups)
    _draw_contrasts(folder, table, selected_groups, site)
    _draw_reliance(folder, ranking, n_top_bar_genes, chosen)
    _draw_abundance(folder, ranking, chosen)
    print("Replotted all existing 3724 A-D figures without recomputation:", folder)
    return {"output_dir": str(folder), "selected_genes": chosen}


def _plot_subtree57_site_comparison(
    folder: Path, gene_names: list[str], gp: np.ndarray,
    labels: np.ndarray, effect: pd.DataFrame,
    full_n: tuple[int, int], site_names: tuple[str, str],
) -> None:
    """One compact supplementary figure: four violins plus block contrasts."""
    colors = {site_names[0]: "#d62728", site_names[1]: "#9467bd"}
    with plt.rc_context(PLOT_RC):
        fig = plt.figure(figsize=(13.3, 7.0), constrained_layout=True)
        grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.12])
        for j, gene in enumerate(gene_names):
            ax = fig.add_subplot(grid[j // 2, j % 2])
            for x, site in enumerate(site_names, start=1):
                values = gp[labels == site, j]
                if len(values) >= 4 and np.std(values) > 1e-8:
                    violin = ax.violinplot(
                        [values], positions=[x], widths=.74,
                        showmedians=False, showmeans=False, showextrema=False,
                    )
                    for part in violin["bodies"]:
                        part.set_facecolor(colors[site])
                        part.set_edgecolor("none")
                        part.set_alpha(.72)
                p25, med, p75 = np.quantile(values, [.25, .5, .75])
                ax.vlines(x, p25, p75, color="#303030", lw=3)
                ax.hlines(med, x - .13, x + .13,
                          color="white", lw=2.3, zorder=4)
            ax.axhline(0, color="#888888", lw=.85, ls="--")
            ax.set_xticks([1, 2])
            ax.set_xticklabels(["S1", "T1"])
            ax.set_title(gene, fontsize=12, weight="bold")
            if j % 2 == 0:
                ax.set_ylabel("GP decoder shift\n(log1p NB mean)")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        ax = fig.add_subplot(grid[:, 2])
        pl = effect.sort_values("eval_GP_difference")
        y = np.arange(len(pl), dtype=float)
        ax.axvline(0, ls="--", lw=.8, color="#888888")
        for block, color, offset in [("GP", GP_COLOR, +.16),
                                     ("Gaussian", GAUSSIAN_COLOR, -.16)]:
            center = pl[f"eval_{block}_difference"].to_numpy()
            lo = pl[f"{block}_CI95_low"].to_numpy()
            hi = pl[f"{block}_CI95_high"].to_numpy()
            ax.errorbar(center, y + offset,
                        xerr=[np.maximum(center - lo, 0),
                              np.maximum(hi - center, 0)],
                        fmt="o", ms=5.3, capsize=2.1,
                        color=color, ecolor=color, lw=1.5, label=block)
        ax.set_yticks(y)
        ax.set_yticklabels(pl["gene"].tolist())
        ax.set_xlabel("S1 − T1 mean decoder shift\n(log1p NB mean)")
        ax.set_title("Decoder-block contrast\n(cell-bootstrap 95% interval)",
                     fontsize=11, weight="bold")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.suptitle(
            "Subtree 57: model-derived tumor-site responses within one lineage subtree\n"
            f"S1 n={full_n[0]}  |  T1 n={full_n[1]}  "
            "(cross-site latent swapping; descriptive)",
            fontsize=13, weight="bold",
        )
        _save(fig, folder, "Figure_3724_E_subtree57_S1_vs_T1_decoder_response")


def _analyze_subtree57_site_responses(
    *, adata, model, z, folder: Path, tumor_key: str, subtree_key: str,
    counts_layer: str, gp_dim: int, n_per_site: int, n_permutations: int,
    n_bootstrap: int, n_abundance_bins: int, n_genes_shown: int,
    random_state: int, batch_size: int,
    subtree57_label: str = "57",
    site_names: tuple[str, str] = ("3724_NT_S1", "3724_NT_T1"),
) -> dict:
    """Subtree-57 controlled site contrast; donors come from the OTHER site.

    This is deliberately a different intervention than T1's within-site swaps.
    Crossing tumor sites may be more out-of-distribution; compare the GP-vs-
    Gaussian contrast *within this panel*, not absolute effects across panels.
    """
    site = adata.obs[tumor_key].astype(str).to_numpy()
    clade = adata.obs[subtree_key].astype(str).to_numpy()
    pools = tuple(np.flatnonzero((clade == str(subtree57_label)) &
                                 (site == name)) for name in site_names)
    if min(map(len, pools)) < 30:
        warnings.warn("Subtree 57 has <30 cells in at least one site; "
                      "skipping Figure E.", stacklevel=2)
        return {"skipped": True, "full_counts": list(map(len, pools))}
    if n_per_site < 30:
        raise ValueError("n_subtree57_per_site must be >=30.")
    if not 1 <= n_genes_shown <= 4:
        raise ValueError("Figure E supports 1 to 4 genes in its compact layout.")
    rng = np.random.default_rng(random_state)
    selected, evaluated = [], []
    for pool in pools:
        n = min(n_per_site, len(pool))
        sampled = rng.choice(pool, size=n, replace=False)
        permuted = rng.permutation(sampled)
        cutoff = max(1, n // 2)
        selected.append(permuted[:cutoff])
        evaluated.append(permuted[cutoff:])
    train_idx = np.concatenate(selected)
    eval_idx = np.concatenate(evaluated)
    rows = np.concatenate([train_idx, eval_idx])
    halves = np.asarray(["selection"] * len(train_idx) +
                       ["evaluation"] * len(eval_idx))
    labels = site[rows]
    training = halves == "selection"
    evaluation = halves == "evaluation"
    genes = np.asarray(adata.var_names.astype(str))
    original_log = _get_original_log_counts(adata, rows, counts_layer)
    baseline = _decode_log1p(model, z[rows], len(genes), batch_size)
    signed_gp = np.zeros_like(baseline, dtype=np.float64)
    signed_ga = np.zeros_like(baseline, dtype=np.float64)
    abs_gp = np.zeros_like(baseline, dtype=np.float64)
    abs_ga = np.zeros_like(baseline, dtype=np.float64)
    for rep in range(n_permutations):
        donors = np.empty(len(rows), dtype=int)
        for group, src in enumerate(site_names):
            mask = labels == src
            # Donor is in the same subtree but at the OPPOSITE tumor site.
            donors[mask] = rng.choice(pools[1 - group], size=np.sum(mask))
        altered_gp = z[rows].copy()
        altered_ga = z[rows].copy()
        altered_gp[:, :gp_dim] = z[donors, :gp_dim]
        altered_ga[:, gp_dim:] = z[donors, gp_dim:]
        difference_gp = baseline - _decode_log1p(
            model, altered_gp, len(genes), batch_size)
        difference_ga = baseline - _decode_log1p(
            model, altered_ga, len(genes), batch_size)
        signed_gp += difference_gp
        signed_ga += difference_ga
        abs_gp += np.abs(difference_gp)
        abs_ga += np.abs(difference_ga)
        if (rep + 1) % max(1, n_permutations // 4) == 0:
            print(f"3724 subtree 57 S1/T1 swaps: {rep+1}/{n_permutations}")
    signed_gp = (signed_gp / n_permutations).astype(np.float32)
    signed_ga = (signed_ga / n_permutations).astype(np.float32)
    abs_gp = (abs_gp / n_permutations).astype(np.float32)
    abs_ga = (abs_ga / n_permutations).astype(np.float32)

    rank = _abundance_corrected_table(
        genes, original_log[training].mean(axis=0),
        abs_gp[training].mean(axis=0), abs_ga[training].mean(axis=0),
        n_abundance_bins,
    )
    gp_diff_train = (
        signed_gp[training & (labels == site_names[0])].mean(axis=0)
        - signed_gp[training & (labels == site_names[1])].mean(axis=0)
    )
    rank["train_GP_site_difference_S1_minus_T1"] = gp_diff_train
    rank["selection_score"] = (
        np.abs(gp_diff_train)
        * rank["GP_response_above_abundance_median"].clip(lower=0)
    )
    candidates = rank[
        (rank["GP_response_above_abundance_median"] > 0)
        & (rank["GP_response_fraction"] >= .55)
    ]
    if len(candidates) < n_genes_shown:
        candidates = rank[rank["GP_response_above_abundance_median"] > 0]
    if len(candidates) < n_genes_shown:
        warnings.warn("No sufficiently responsive genes for subtree 57; "
                      "skipping Figure E.", stacklevel=2)
        return {"skipped": True, "full_counts": list(map(len, pools))}
    chosen = candidates.nlargest(n_genes_shown, "selection_score")["gene"].tolist()
    index = {name: i for i, name in enumerate(genes)}
    chosen_idx = [index[name] for name in chosen]
    rank["selected_for_Figure_E"] = rank["gene"].isin(chosen)
    effect_data = []
    for block, values in [("GP", signed_gp), ("Gaussian", signed_ga)]:
        group0 = values[evaluation & (labels == site_names[0])][:, chosen_idx]
        group1 = values[evaluation & (labels == site_names[1])][:, chosen_idx]
        point, lo, hi = _bootstrap_differences(group0, group1,
                                              n_bootstrap, rng)
        effect_data.append(pd.DataFrame({
            "gene": chosen,
            f"eval_{block}_difference": point,
            f"{block}_CI95_low": lo,
            f"{block}_CI95_high": hi,
        }))
    effects = effect_data[0].merge(effect_data[1], on="gene")
    effects["cross_site_swap_out_of_distribution_caution"] = True
    rank.to_csv(folder / "subtree57_all_genes_site_decoder_reliance.csv", index=False)
    effects.to_csv(folder / "subtree57_S1_vs_T1_heldout_decoder_contrasts.csv",
                   index=False)
    np.savez_compressed(
        folder / "subtree57_sampled_model_responses.npz",
        genes=genes, cell_names=np.asarray(adata.obs_names.astype(str))[rows],
        tumor_site=labels, split=halves,
        GP_signed=signed_gp, Gaussian_signed=signed_ga,
    )
    _plot_subtree57_site_comparison(
        folder, chosen, signed_gp[evaluation][:, chosen_idx], labels[evaluation],
        effects, (len(pools[0]), len(pools[1])), site_names)
    return {
        "skipped": False,
        "site_names": list(site_names),
        "subtree": str(subtree57_label),
        "full_counts": list(map(len, pools)),
        "evaluation_counts": list(map(len, evaluated)),
        "selected_genes": chosen,
        "intervention": "Cross-tumor-site block swap within subtree 57",
        "interpretation_limit": "Site-associated model response; noncausal and potentially OOD",
    }


def analyze_3724_subtree57_site_responses(
    *, adata, model, final_latent, output_dir,
    tumor_key="Tumor", subtree_key="subtree", counts_layer="counts",
    gp_dim=None, latent_cell_names=None,
    n_per_site=400, n_permutations=24, n_bootstrap=500,
    n_abundance_bins=8, n_genes_shown=4,
    random_state=53, batch_size=512,
) -> dict:
    """Standalone Figure E; useful after cached A-D plots have been recovered."""
    z = np.asarray(final_latent, dtype=np.float32)
    if latent_cell_names is not None:
        from_names = pd.Index(np.asarray(latent_cell_names).astype(str))
        to_names = pd.Index(adata.obs_names.astype(str))
        if not from_names.is_unique or set(from_names) != set(to_names):
            raise ValueError("latent_cell_names must match adata.obs_names.")
        z = z[from_names.get_indexer(to_names)]
    else:
        warnings.warn("Assuming latent cell order matches adata.obs_names.",
                      stacklevel=2)
    n_gp = int(getattr(model, "GP_dim", -1) if gp_dim is None else gp_dim)
    if (z.ndim != 2 or z.shape[0] != adata.n_obs or not np.isfinite(z).all()
            or not 0 < n_gp < z.shape[1]):
        raise ValueError("Invalid model GP dimension or final_latent alignment.")
    if getattr(model, "input_dim", adata.n_vars) != adata.n_vars:
        raise ValueError("Model gene count differs from AnnData.")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    return _analyze_subtree57_site_responses(
        adata=adata, model=model, z=z, folder=folder,
        tumor_key=tumor_key, subtree_key=subtree_key,
        counts_layer=counts_layer, gp_dim=n_gp,
        n_per_site=n_per_site, n_permutations=n_permutations,
        n_bootstrap=n_bootstrap, n_abundance_bins=n_abundance_bins,
        n_genes_shown=n_genes_shown, random_state=random_state,
        batch_size=batch_size,
    )


def analyze_3724_model_responses(
    *,
    adata,
    model,
    final_latent,
    output_dir,
    tumor_key: str = "Tumor",
    subtree_key: str = "subtree",
    tumor_site: str = "3724_NT_T1",
    compare_subtrees: tuple[str, str] = ("17", "56"),
    counts_layer: str = "counts",
    gp_dim: int | None = None,
    latent_cell_names=None,
    training_gene_names=None,
    n_per_subtree: int | None = 2500,
    selection_fraction: float = .50,
    n_permutations: int = 24,
    n_bootstrap: int = 500,
    n_abundance_bins: int = 8,
    n_violin_genes: int = 6,
    n_top_bar_genes: int = 12,
    random_state: int = 42,
    batch_size: int = 512,
    subtree_colors: dict[str, str] | None = None,
    include_subtree57_site_comparison: bool = False,
    n_subtree57_per_site: int = 400,
    n_subtree57_genes: int = 4,
) -> dict:
    """Model-derived within-T1 subtree-17/56 comparisons for Tumor 3724.

    Latents must have EXACTLY the same row order as adata. Pass
    latent_cell_names when loaded from an external file to validate/reorder.

    For each selected cell i, randomly substitute the GP block (or Gaussian
    block) with a different donor from the *same T1 site*, selecting equally
    from subtree 17 and subtree 56. Keep the other block FIXED.

        GP signed(i,g) = log1p(decoder(z_i)[g])
                         - E_d log1p(decoder(z_GP,d, z_Gauss,i)[g])
        GP reliance(g) = E_{i,d} |log1p(decoder(z_i)[g])
                              - log1p(decoder(z_GP,d,z_Gauss,i)[g])|

    Gaussian analogously; all responses are model-based, not observed DE.
    Select genes using a TRAINING half; report violins/contrasts from a
    disjoint EVALUATION half of cells (trained decoder is unchanged).
    """
    if len(compare_subtrees) != 2 or compare_subtrees[0] == compare_subtrees[1]:
        raise ValueError("compare_subtrees must contain TWO distinct labels.")
    groups = tuple(map(str, compare_subtrees))
    if n_permutations < 4 or n_bootstrap < 50:
        raise ValueError("Use at least 4 permutations and 50 bootstrap replicates.")
    if not .2 <= selection_fraction <= .8:
        raise ValueError("selection_fraction must be between 0.2 and 0.8.")
    if n_violin_genes < 1 or n_top_bar_genes < 1:
        raise ValueError("Gene counts for figures must be positive.")
    if n_per_subtree is not None and n_per_subtree < 30:
        raise ValueError("n_per_subtree must be >=30 (or None for all cells).")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    for k in (tumor_key, subtree_key):
        if k not in adata.obs:
            raise KeyError(f"Missing adata.obs[{k!r}].")
    genes = np.asarray(adata.var_names.astype(str))
    if len(set(genes)) != len(genes):
        raise ValueError("Gene names must be unique.")
    if getattr(model, "input_dim", len(genes)) != len(genes):
        raise ValueError("Model input_dim differs from the AnnData gene count.")
    if training_gene_names is not None and not np.array_equal(
        genes, np.asarray(training_gene_names).astype(str)
    ):
        raise ValueError(
            "adata.var_names are not in the exact trained decoder gene order."
        )

    z = np.asarray(final_latent, dtype=np.float32)
    if latent_cell_names is not None:
        source = pd.Index(np.asarray(latent_cell_names).astype(str))
        expected = pd.Index(adata.obs_names.astype(str))
        if not source.is_unique or not expected.is_unique or set(source) != set(expected):
            raise ValueError("latent_cell_names must exactly match adata.obs_names.")
        z = z[source.get_indexer(expected)]
    else:
        warnings.warn(
            "Assuming final_latent rows are aligned EXACTLY with adata.obs_names. "
            "Use latent_cell_names if latent was loaded from disk.",
            stacklevel=2,
        )
    if z.ndim != 2 or z.shape[0] != adata.n_obs or not np.isfinite(z).all():
        raise ValueError("Invalid final_latent shape or nonfinite values.")
    n_gp = int(getattr(model, "GP_dim", -1) if gp_dim is None else gp_dim)
    if not 0 < n_gp < z.shape[1]:
        raise ValueError("GP_dim must be in (0, latent dimensionality).")
    if getattr(model, "GP_dim", n_gp) != n_gp:
        raise ValueError("gp_dim disagrees with the trained model.GP_dim.")

    site = adata.obs[tumor_key].astype(str).to_numpy()
    branch = adata.obs[subtree_key].astype(str).to_numpy()
    counts_all = pd.crosstab(pd.Series(branch, name="subtree"),
                             pd.Series(site, name="tumor_site"))
    site_mask = site == str(tumor_site)
    pools = tuple(np.flatnonzero(site_mask & (branch == g)) for g in groups)
    if any(len(p) < 30 for p in pools):
        raise ValueError(
            f"Too few cells for within-site comparison {tumor_site}: "
            f"{[(g, len(p)) for g, p in zip(groups, pools)]}."
        )

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    counts_all.to_csv(folder / "subtree_by_tumor_site_counts.csv")
    rng = np.random.default_rng(random_state)
    sampled = []
    split_train, split_eval = [], []
    for g, pool in zip(groups, pools):
        limit = len(pool) if n_per_subtree is None else min(len(pool), n_per_subtree)
        subsample = np.sort(rng.choice(pool, size=limit, replace=False))
        randomized = rng.permutation(subsample)
        n_train = int(np.floor(len(randomized) * selection_fraction))
        split_train.append(np.sort(randomized[:n_train]))
        split_eval.append(np.sort(randomized[n_train:]))
        sampled.append(subsample)
        print(f"{tumor_site} / subtree {g}: full={len(pool)}, "
              f"sampled={len(subsample)}, select={n_train}, "
              f"evaluate={len(subsample) - n_train}")
    selection_rows = np.concatenate(split_train)
    evaluation_rows = np.concatenate(split_eval)
    rows = np.concatenate([selection_rows, evaluation_rows])
    split_name = np.asarray(
        ["selection"] * len(selection_rows) + ["evaluation"] * len(evaluation_rows)
    )
    cell_branches = branch[rows]
    observed_log = _get_original_log_counts(adata, rows, counts_layer)
    baseline = _decode_log1p(model, z[rows], len(genes), batch_size)
    gp_signed = np.zeros_like(baseline, dtype=np.float64)
    gaussian_signed = np.zeros_like(baseline, dtype=np.float64)
    gp_absolute = np.zeros_like(baseline, dtype=np.float64)
    gaussian_absolute = np.zeros_like(baseline, dtype=np.float64)

    for rep in range(n_permutations):
        donors = _balanced_donors(rows, pools, rng)
        swap_gp = z[rows].copy()
        swap_gaussian = z[rows].copy()
        swap_gp[:, :n_gp] = z[donors, :n_gp]
        swap_gaussian[:, n_gp:] = z[donors, n_gp:]
        d_gp = baseline - _decode_log1p(model, swap_gp, len(genes), batch_size)
        d_ga = baseline - _decode_log1p(model, swap_gaussian,
                                      len(genes), batch_size)
        gp_signed += d_gp
        gaussian_signed += d_ga
        gp_absolute += np.abs(d_gp)
        gaussian_absolute += np.abs(d_ga)
        if (rep + 1) % max(1, n_permutations // 4) == 0:
            print(f"3724 T1 decoder swaps: {rep + 1}/{n_permutations}")
    gp_signed = (gp_signed / n_permutations).astype(np.float32)
    gaussian_signed = (gaussian_signed / n_permutations).astype(np.float32)
    gp_absolute = (gp_absolute / n_permutations).astype(np.float32)
    gaussian_absolute = (gaussian_absolute / n_permutations).astype(np.float32)

    selecting = split_name == "selection"
    evaluating = split_name == "evaluation"
    response_scores = _abundance_corrected_table(
        genes,
        observed_log[selecting].mean(axis=0),
        gp_absolute[selecting].mean(axis=0),
        gaussian_absolute[selecting].mean(axis=0),
        n_abundance_bins,
    )
    # Training-only lineage contrast: no gene is selected by observed counts.
    train_gp_means = {}
    train_ga_means = {}
    for g in groups:
        mask = selecting & (cell_branches == g)
        train_gp_means[g] = gp_signed[mask].mean(axis=0)
        train_ga_means[g] = gaussian_signed[mask].mean(axis=0)
    contrast_train = train_gp_means[groups[0]] - train_gp_means[groups[1]]
    response_scores["train_GP_subtree_difference"] = contrast_train
    response_scores["train_absolute_GP_subtree_difference"] = np.abs(contrast_train)
    response_scores["train_Gaussian_subtree_difference"] = (
        train_ga_means[groups[0]] - train_ga_means[groups[1]]
    )
    response_scores["selection_score"] = (
        response_scores["train_absolute_GP_subtree_difference"]
        * response_scores["GP_response_above_abundance_median"].clip(lower=0)
    )
    # Prefer GP-dominant and abundance-excess genes; relax if too few survive.
    gp_mid = float(response_scores["GP_mean_absolute_decoder_response"].median())
    mask = (
        (response_scores["GP_response_above_abundance_median"] > 0)
        & (response_scores["GP_response_fraction"] >= .55)
        & (response_scores["GP_mean_absolute_decoder_response"] >= gp_mid)
    )
    candidates = response_scores[mask]
    if len(candidates) < n_violin_genes:
        warnings.warn(
            "Fewer GP-dominant, above-abundance candidates than requested; "
            "relaxing the GP-fraction threshold, but retaining positive "
            "abundance-adjusted response.", stacklevel=2,
        )
        candidates = response_scores[
            response_scores["GP_response_above_abundance_median"] > 0
        ]
    if len(candidates) < n_violin_genes:
        raise ValueError("Not enough abundance-adjusted responsive genes.")
    chosen_names = candidates.nlargest(
        n_violin_genes, "selection_score"
    )["gene"].tolist()
    gene_map = {g: j for j, g in enumerate(genes)}
    chosen_idx = [gene_map[g] for g in chosen_names]
    response_scores["selected_for_primary_figures"] = (
        response_scores["gene"].isin(chosen_names)
    )

    # Evaluation-cell only estimates and cell-level descriptive intervals.
    contrast_rows = []
    for block, data in [("GP", gp_signed),
                        ("Gaussian", gaussian_signed)]:
        x = data[evaluating & (cell_branches == groups[0])][:, chosen_idx]
        y = data[evaluating & (cell_branches == groups[1])][:, chosen_idx]
        point, lo, hi = _bootstrap_differences(x, y, n_bootstrap, rng)
        contrast_rows.append(pd.DataFrame({
            "gene": chosen_names,
            f"eval_{block}_difference": point,
            f"{block}_CI95_low": lo,
            f"{block}_CI95_high": hi,
            f"eval_{block}_mean_subtree_{groups[0]}": x.mean(axis=0),
            f"eval_{block}_mean_subtree_{groups[1]}": y.mean(axis=0),
        }))
    results = contrast_rows[0].merge(contrast_rows[1], on="gene",
                                      validate="one_to_one")
    results = results.merge(
        response_scores[[
            "gene", "train_GP_subtree_difference", "selection_score",
            "GP_response_above_abundance_median", "GP_response_fraction",
        ]], on="gene", validate="one_to_one",
    )
    results["training_evaluation_GP_sign_consistent"] = (
        np.sign(results["train_GP_subtree_difference"])
        == np.sign(results["eval_GP_difference"])
    )
    results["evaluation_GP_CI_excludes_zero"] = (
        (results["GP_CI95_low"] > 0) | (results["GP_CI95_high"] < 0)
    )
    results["GP_contrast_magnitude_exceeds_Gaussian"] = (
        results["eval_GP_difference"].abs()
        > results["eval_Gaussian_difference"].abs()
    )
    response_scores = response_scores.sort_values(
        "GP_mean_absolute_decoder_response", ascending=False
    ).reset_index(drop=True)
    results.to_csv(folder / "selected_gene_T1_17_vs_56_heldout_contrasts.csv",
                   index=False)
    response_scores.to_csv(
        folder / "all_genes_training_decoder_reliance_abundance.csv", index=False
    )
    np.savez_compressed(
        folder / "sampled_per_cell_decoder_responses.npz",
        cell_names=np.asarray(adata.obs_names.astype(str))[rows],
        adata_row_index=rows, tumor_site=np.asarray([tumor_site] * len(rows)),
        subtree=cell_branches, split=split_name, genes=genes,
        GP_signed=gp_signed, Gaussian_signed=gaussian_signed,
        GP_absolute=gp_absolute, Gaussian_absolute=gaussian_absolute,
    )
    palette = {**DEFAULT_SUBTREE_COLORS, **(subtree_colors or {})}
    eval_vals = gp_signed[evaluating][:, chosen_idx]
    _draw_main_violins(folder, chosen_names, eval_vals,
                       cell_branches[evaluating], palette, tumor_site, groups)
    _draw_contrasts(folder, results, groups, tumor_site)
    _draw_reliance(folder, response_scores, n_top_bar_genes, chosen_names)
    rho = _draw_abundance(folder, response_scores, chosen_names)

    subtree57_result = None
    if include_subtree57_site_comparison:
        subtree57_result = _analyze_subtree57_site_responses(
            adata=adata, model=model, z=z, folder=folder,
            tumor_key=tumor_key, subtree_key=subtree_key,
            counts_layer=counts_layer, gp_dim=n_gp,
            n_per_site=n_subtree57_per_site,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap, n_abundance_bins=n_abundance_bins,
            n_genes_shown=n_subtree57_genes,
            random_state=random_state + 11, batch_size=batch_size,
        )

    report = {
        "tumor_site": str(tumor_site),
        "compared_subtrees": list(groups),
        "all_T1_cell_count": int(site_mask.sum()),
        "full_subtree_T1_counts": {
            group: int(len(idx)) for group, idx in zip(groups, pools)
        },
        "selection_cell_counts": {
            g: int(np.sum(selecting & (cell_branches == g))) for g in groups
        },
        "evaluation_cell_counts": {
            g: int(np.sum(evaluating & (cell_branches == g))) for g in groups
        },
        "model_gene_count": len(genes),
        "GP_dim": int(n_gp),
        "Gaussian_dim": int(z.shape[1] - n_gp),
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "donor_strategy": (
            "Other T1 cell, 50% chance subtree 17 vs 50% subtree 56; "
            "the non-swapped latent block stays fixed"
        ),
        "gene_selection": (
            "Training cells only: positive GP excess over abundance-bin "
            "median, GP fraction preferably >=0.55; rank by GP excess "
            "times absolute training signed subtree difference"
        ),
        "abundance_source": f"adata.layers[{counts_layer!r}] / size_factors",
        "spearman_GP_reliance_vs_observed_mean_abundance": float(rho),
        "genes_selected": chosen_names,
        "subtree57_S1_T1_optional_comparison": subtree57_result,
        "cell_bootstrap_intervals_are_not_biological_replication": True,
        "model_was_trained_on_both_selection_and_evaluation_cells": True,
        "interpretation": (
            "Trained-decoder latent sensitivity; not causal gene regulation "
            "or independent experimental validation"
        ),
    }
    (folder / "analysis_settings_and_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("3724 analysis complete:", folder)
    print("Selected model-derived genes:", ", ".join(chosen_names))
    print(f"GP response versus observed gene abundance: Spearman rho={rho:.3f}")
    print("See selected_gene_T1_17_vs_56_heldout_contrasts.csv for held-out effects.")
    return {
        "output_dir": str(folder),
        "selected_genes": chosen_names,
        "gene_ranking": response_scores,
        "heldout_contrasts": results,
        "subtree57": subtree57_result,
        "settings": report,
    }


def _draw_cross_within_comparison(
    folder: Path, table: pd.DataFrame, tumor_site: str,
    groups: tuple[str, str],
) -> None:
    """Figure F: paired, held-out within- versus cross-subtree responses."""
    order = table.sort_values("GP_eval_cross_minus_within", ascending=True)
    yy = np.arange(len(order), dtype=float)
    with plt.rc_context(PLOT_RC):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(13.0, max(4.2, len(order) * .47 + 2)),
            gridspec_kw={"width_ratios": [1.0, 1.15]},
            constrained_layout=True,
        )
        ax.barh(yy + .17, order["GP_eval_cross"], height=.32,
                color="#AD7DAD", alpha=.94, label="Cross-subtree GP swap")
        ax.barh(yy - .17, order["GP_eval_within"], height=.32,
                color="#809B96", alpha=.94, label="Within-subtree GP swap")
        ax.set_yticks(yy)
        ax.set_yticklabels(order["gene"].tolist())
        ax.set_xlabel("Mean absolute GP decoder response (log1p)")
        ax.set_title("a  Same- versus different-subtree donors",
                     loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="lower right")

        bx.axvline(0, color="#858585", lw=1, ls="--")
        for block, col, off, label in [
            ("GP", GP_COLOR, +.16, "GP block"),
            ("Gaussian", GAUSSIAN_COLOR, -.16, "Gaussian block"),
        ]:
            centers = order[f"{block}_eval_cross_minus_within"].to_numpy()
            lo = order[f"{block}_CI95_low"].to_numpy()
            hi = order[f"{block}_CI95_high"].to_numpy()
            bx.errorbar(
                centers, yy + off,
                xerr=[np.maximum(centers - lo, 0),
                      np.maximum(hi - centers, 0)],
                fmt="o", markersize=5.8, capsize=2, elinewidth=1.5,
                color=col, ecolor=col, label=label,
            )
        bx.set_yticks(yy)
        bx.set_yticklabels(order["gene"].tolist())
        bx.set_xlabel("Cross − within mean absolute decoder response (log1p)")
        bx.set_title("b  Excess response (paired cell-bootstrap 95% CI)",
                     loc="left", fontweight="bold")
        bx.legend(frameon=False, fontsize=8, loc="lower right")
        for axis in (ax, bx):
            for edge in ("top", "right"):
                axis.spines[edge].set_visible(False)
        fig.suptitle(
            f"Tumor 3724: GP sensitivity within versus across subtrees "
            f"{groups[0]}/{groups[1]} ({tumor_site})\n"
            "Held-out cells; raw response excess is NOT adjusted for latent distance",
            fontsize=12, fontweight="bold",
        )
        _save(fig, folder, "Figure_3724_F_cross_vs_within_subtree_responses")


def _draw_cross_subtree_gene_ranking(
    folder: Path, table: pd.DataFrame, selected: pd.DataFrame,
    n_top: int,
) -> None:
    """Figure G: 200-gene within/cross scatter and held-out top candidates."""
    with plt.rc_context(PLOT_RC):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(13.3, 5.45),
            gridspec_kw={"width_ratios": [1.05, 1]},
            constrained_layout=True,
        )
        x = table["GP_eval_within"].to_numpy()
        y = table["GP_eval_cross"].to_numpy()
        color = table["GP_train_cross_minus_within"].to_numpy()
        limit = float(max(np.max(x), np.max(y), 1e-4)) * 1.12
        largest = float(np.max(np.abs(color)))
        sc = ax.scatter(x, y, c=color, cmap="coolwarm",
                        vmin=-max(largest, 1e-4),
                        vmax=max(largest, 1e-4),
                        s=31, alpha=.82)
        ax.plot([0, limit], [0, limit], ls="--", color="#777777", lw=1)
        ax.set_xlim(-.015 * limit, limit)
        ax.set_ylim(-.015 * limit, limit)
        ax.set_xlabel("GP response: within-subtree swap (log1p)")
        ax.set_ylabel("GP response: cross-subtree swap (log1p)")
        ax.set_title("a  Cross- versus within-subtree sensitivity",
                     fontweight="bold", loc="left")
        annotations = []
        for _, row in selected.head(min(6, len(selected))).iterrows():
            annotations.append(ax.annotate(
                str(row["gene"]),
                (float(row["GP_eval_within"]), float(row["GP_eval_cross"])),
                xytext=(5, 7), textcoords="offset points", fontsize=8,
            ))
        cb = fig.colorbar(sc, ax=ax, fraction=.047, pad=.02)
        cb.set_label("Training GP cross − within response")
        if cb.solids is not None:
            cb.solids.set_rasterized(False)

        part = selected.head(min(n_top, len(selected))).iloc[::-1]
        yy = np.arange(len(part))
        bx.axvline(0, color="#858585", lw=1, ls="--")
        bx.barh(yy + .17, part["GP_eval_cross_minus_within"],
                height=.33, label="GP", color=GP_COLOR)
        bx.barh(yy - .17, part["Gaussian_eval_cross_minus_within"],
                height=.33, label="Gaussian", color=GAUSSIAN_COLOR)
        bx.set_yticks(yy)
        bx.set_yticklabels(part["gene"].tolist())
        bx.set_xlabel("Held-out cross − within response (log1p)")
        bx.set_title("b  Model-selected cross-subtree response genes",
                     loc="left", fontweight="bold")
        bx.legend(frameon=False, loc="lower right")
        for axis in (ax, bx):
            for edge in ("top", "right"):
                axis.spines[edge].set_visible(False)
        _avoid_annotation_overlap(fig, ax, annotations)
        _save(fig, folder, "Figure_3724_G_cross_subtree_specificity_genes")


def _paired_stratified_bootstrap(
    per_cell: np.ndarray, branch: np.ndarray,
    groups: tuple[str, str], n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap cross-minus-within contrasts, keeping equal subtree weights."""
    x = per_cell[branch == groups[0]]
    y = per_cell[branch == groups[1]]
    if not len(x) or not len(y):
        raise ValueError("Both subtree groups need evaluation cells.")
    point = (x.mean(axis=0) + y.mean(axis=0)) / 2
    replicates = np.empty((n_bootstrap, per_cell.shape[1]), dtype=np.float32)
    for k in range(n_bootstrap):
        a = x[rng.integers(0, len(x), len(x))].mean(axis=0)
        b = y[rng.integers(0, len(y), len(y))].mean(axis=0)
        replicates[k] = (a + b) / 2
    lo, hi = np.quantile(replicates, [.025, .975], axis=0)
    return point, lo, hi


def analyze_3724_cross_subtree_swaps(
    *, adata, model, final_latent, output_dir,
    tumor_key: str = "Tumor", subtree_key: str = "subtree",
    tumor_site: str = "3724_NT_T1",
    compare_subtrees: tuple[str, str] = ("17", "56"),
    counts_layer: str = "counts",
    gp_dim: int | None = None,
    latent_cell_names=None,
    training_gene_names=None,
    n_per_subtree: int = 800,
    selection_fraction: float = .5,
    n_permutations: int = 16,
    n_bootstrap: int = 500,
    n_abundance_bins: int = 8,
    n_top_genes: int = 12,
    n_reference_genes: int = 6,
    random_state: int = 72,
    batch_size: int = 512,
) -> dict:
    """Additional T1 GP/Gaussian same-subtree vs cross-subtree donor controls.

    Keeps original Figures A-E COMPLETELY unchanged. For each recipient cell
    and block, 16 repeated paired donor draws compare a donor from the SAME
    subtree to a donor from the OTHER subtree, always holding the other latent
    block fixed. All donors originate from the SAME tumor site, T1.

    GP_excess(g) = E_i E_r |decode(z_i) - decode(z_GP,cross;z_G,i)|
                 - E_i E_r |decode(z_i) - decode(z_GP,within;z_G,i)|.

    This is descriptive and NOT distance-adjusted. The script explicitly
    records within/cross standardized latent distances in the summary JSON.
    Genes for Figure G are selected using TRAINING cells only, corrected by
    abundance-bin medians of the TRAINING cross-within GP excess.
    """
    groups = tuple(map(str, compare_subtrees))
    if len(groups) != 2 or groups[0] == groups[1]:
        raise ValueError("compare_subtrees must contain two distinct labels.")
    if n_per_subtree < 40 or not .2 <= selection_fraction <= .8:
        raise ValueError("n_per_subtree>=40 and 0.2<=selection_fraction<=0.8 required.")
    if n_permutations < 4 or n_bootstrap < 50 or n_top_genes < 1:
        raise ValueError("Need >=4 swaps, >=50 bootstraps and >=1 displayed gene.")
    for key in (tumor_key, subtree_key):
        if key not in adata.obs:
            raise KeyError(f"Missing adata.obs[{key!r}].")
    genes = np.asarray(adata.var_names.astype(str))
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicated gene names; cannot match model genes.")
    if getattr(model, "input_dim", len(genes)) != len(genes):
        raise ValueError("Model gene count differs from adata.n_vars.")
    if training_gene_names is not None and not np.array_equal(
        genes, np.asarray(training_gene_names).astype(str)
    ):
        raise ValueError("Gene order does not match the trained decoder.")
    z = np.asarray(final_latent, dtype=np.float32)
    if latent_cell_names is not None:
        sources = pd.Index(np.asarray(latent_cell_names).astype(str))
        targets = pd.Index(adata.obs_names.astype(str))
        if (not sources.is_unique or not targets.is_unique
                or set(sources) != set(targets)):
            raise ValueError("latent_cell_names must match adata.obs_names exactly.")
        z = z[sources.get_indexer(targets)]
    else:
        warnings.warn("Assuming final_latent rows match adata.obs_names exactly. "
                      "Pass latent_cell_names to validate ordering.", stacklevel=2)
    dim_gp = int(getattr(model, "GP_dim", -1) if gp_dim is None else gp_dim)
    if (z.ndim != 2 or z.shape[0] != adata.n_obs or
            not np.isfinite(z).all() or not 0 < dim_gp < z.shape[1]):
        raise ValueError("Invalid latent alignment, shape or GP dimension.")
    if getattr(model, "GP_dim", dim_gp) != dim_gp:
        raise ValueError("Supplied GP dimension disagrees with model.GP_dim.")

    site = adata.obs[tumor_key].astype(str).to_numpy()
    branches = adata.obs[subtree_key].astype(str).to_numpy()
    pools = tuple(np.flatnonzero((site == tumor_site) & (branches == g))
                  for g in groups)
    if min(map(len, pools)) < 40:
        raise ValueError("Too few T1 cells for within/cross 17/56 analysis.")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    selecting, evaluating = [], []
    for pool, g in zip(pools, groups):
        sampled = rng.choice(pool, size=min(n_per_subtree, len(pool)),
                             replace=False)
        randomized = rng.permutation(sampled)
        n_select = max(1, int(np.floor(len(randomized) * selection_fraction)))
        selecting.append(randomized[:n_select])
        evaluating.append(randomized[n_select:])
        print(f"3724 cross-subtree: {g}, selection={len(selecting[-1])}, "
              f"evaluation={len(evaluating[-1])}")
    selection_rows = np.concatenate(selecting)
    evaluation_rows = np.concatenate(evaluating)
    rows = np.concatenate([selection_rows, evaluation_rows])
    split = np.asarray(["selection"] * len(selection_rows) +
                       ["evaluation"] * len(evaluation_rows))
    labels = branches[rows]
    select_mask = split == "selection"
    eval_mask = split == "evaluation"
    baseline = _decode_log1p(model, z[rows], len(genes), batch_size)
    mean_log_counts = _get_original_log_counts(
        adata, rows[select_mask], counts_layer).mean(axis=0)
    response = {b: {t: np.zeros_like(baseline, dtype=np.float64)
                    for t in ("within", "cross")}
                for b in ("GP", "Gaussian")}

    # Standardized Euclidean distances are diagnostic, not a correction of
    # the decoder response. Use the same coordinate scales for both donors.
    scale = np.std(z[rows], axis=0).astype(np.float64)
    scale = np.maximum(scale, 1e-5)
    norm_dist = {b: {t: 0.0 for t in ("within", "cross")}
                 for b in ("GP", "Gaussian")}
    labels_gp = labels == groups[0]
    labels_ga = ~labels_gp

    for rep in range(n_permutations):
        for donor_kind in ("within", "cross"):
            donors = np.empty(len(rows), dtype=np.int64)
            for group_idx, recipients_mask in enumerate((labels_gp, labels_ga)):
                pool = pools[group_idx if donor_kind == "within" else 1 - group_idx]
                rec = rows[recipients_mask]
                draws = rng.integers(0, len(pool), size=len(rec))
                chosen = pool[draws].copy()
                same = chosen == rec
                if np.any(same):
                    chosen[same] = pool[(draws[same] + 1) % len(pool)]
                donors[recipients_mask] = chosen
            if np.any(donors == rows):
                raise RuntimeError("A within/cross donor was its recipient.")
            for block, sl in (("GP", slice(None, dim_gp)),
                              ("Gaussian", slice(dim_gp, None))):
                swapped = z[rows].copy()
                swapped[:, sl] = z[donors, sl]
                differences = baseline - _decode_log1p(
                    model, swapped, len(genes), batch_size)
                response[block][donor_kind] += np.abs(differences)
                standardized_delta = (
                    (z[rows, sl].astype(np.float64) - z[donors, sl]) /
                    scale[sl]
                )
                distances = np.sqrt(np.mean(standardized_delta ** 2, axis=1))
                norm_dist[block][donor_kind] += float(np.mean(distances))
        if (rep + 1) % max(1, n_permutations // 4) == 0:
            print(f"3724 GP/Gaussian within/cross swaps: "
                  f"{rep + 1}/{n_permutations}")

    for block in response:
        for donor_kind in response[block]:
            response[block][donor_kind] = (
                response[block][donor_kind] / n_permutations
            ).astype(np.float32)
            norm_dist[block][donor_kind] /= n_permutations

    out = pd.DataFrame({
        "gene": genes,
        "mean_observed_log1p_UMI_over_size_factor": mean_log_counts,
    })
    for block in ("GP", "Gaussian"):
        diff = response[block]["cross"] - response[block]["within"]
        for kind in ("within", "cross"):
            out[f"{block}_train_{kind}"] = (
                response[block][kind][select_mask].mean(axis=0))
            out[f"{block}_eval_{kind}"] = (
                response[block][kind][eval_mask].mean(axis=0))
        out[f"{block}_train_cross_minus_within"] = diff[select_mask].mean(axis=0)
        out[f"{block}_eval_cross_minus_within"] = diff[eval_mask].mean(axis=0)

    # Compare training scores against same-abundance training genes; unlike
    # ordinary reliance scores this contrast may be negative.
    bin_idx = np.asarray(pd.qcut(
        mean_log_counts,
        q=min(max(2, n_abundance_bins), len(genes)),
        labels=False, duplicates="drop",
    ), dtype=int)
    out["abundance_bin"] = bin_idx + 1
    train_gp_excess = out["GP_train_cross_minus_within"].to_numpy()
    matched_medians = np.empty(len(genes), dtype=np.float64)
    for b in np.unique(bin_idx):
        idx = np.flatnonzero(bin_idx == b)
        matched_medians[idx] = np.median(train_gp_excess[idx])
    out["train_abundance_bin_GP_excess_median"] = matched_medians
    out["train_GP_excess_above_abundance_bin_median"] = (
        train_gp_excess - matched_medians
    )

    # Gene selection depends on the selection half only. Preserve original
    # six Figure-A/B candidates in Figure F when their saved CSV is present.
    original_csv = folder / "selected_gene_T1_17_vs_56_heldout_contrasts.csv"
    reference = []
    if original_csv.exists():
        original = pd.read_csv(original_csv)
        reference = [g for g in original["gene"].astype(str).tolist()
                     if g in set(genes)][:n_reference_genes]
    if not reference:
        reference = out.nlargest(
            min(n_reference_genes, len(out)),
            "GP_train_cross_minus_within")['gene'].tolist()
    candidates = out[
        (out["GP_train_cross_minus_within"] > 0)
        & (out["train_GP_excess_above_abundance_bin_median"] > 0)
    ].sort_values("train_GP_excess_above_abundance_bin_median", ascending=False)
    if len(candidates) < n_top_genes:
        # A gene may be worse than the matched-bin median and still have a
        # real positive cross-minus-within response. Keep this transparent.
        candidates = out[out["GP_train_cross_minus_within"] > 0].sort_values(
            "train_GP_excess_above_abundance_bin_median", ascending=False)
    if len(candidates) == 0:
        warnings.warn(
            "No modeled gene had a positive training GP cross-minus-within "
            "response. Showing the largest (possibly nonpositive) contrasts "
            "as descriptive controls, not positive lineage-specific signals.",
            stacklevel=2,
        )
        candidates = out.sort_values(
            "GP_train_cross_minus_within", ascending=False)
    top_genes = candidates["gene"].head(n_top_genes).tolist()
    genes_for_intervals = list(dict.fromkeys(reference + top_genes))
    lookup = {name: i for i, name in enumerate(genes)}
    indices = [lookup[name] for name in genes_for_intervals]
    out["selected_for_Figure_F"] = out["gene"].isin(reference)
    out["selected_for_Figure_G"] = out["gene"].isin(top_genes)
    for block in ("GP", "Gaussian"):
        per_cell = (response[block]["cross"] -
                    response[block]["within"])[eval_mask][:, indices]
        point, lo, hi = _paired_stratified_bootstrap(
            per_cell, labels[eval_mask], groups, n_bootstrap, rng)
        out[f"{block}_CI95_low"] = np.nan
        out[f"{block}_CI95_high"] = np.nan
        ci_idx = out.set_index("gene").index.get_indexer(genes_for_intervals)
        out.loc[ci_idx, f"{block}_CI95_low"] = lo
        out.loc[ci_idx, f"{block}_CI95_high"] = hi
        if not np.allclose(
            point, out.iloc[ci_idx][f"{block}_eval_cross_minus_within"],
            rtol=1e-4, atol=1e-5,
        ):
            raise RuntimeError("Stratified bootstrap mean disagrees with held-out estimate.")

    selected = out.set_index("gene").loc[top_genes].reset_index()
    reference_data = out.set_index("gene").loc[reference].reset_index()
    out.to_csv(folder / "all_genes_cross_vs_within_model_responses.csv", index=False)
    selected.to_csv(folder / "top_genes_cross_subtree_heldout_responses.csv", index=False)
    reference_data.to_csv(folder / "reference_genes_cross_subtree_heldout_responses.csv",
                          index=False)
    _draw_cross_within_comparison(folder, reference_data, str(tumor_site), groups)
    _draw_cross_subtree_gene_ranking(folder, out, selected, n_top_genes)
    dist_summary = {
        block: {
            "mean_standardized_latent_distance_within": norm_dist[block]["within"],
            "mean_standardized_latent_distance_cross": norm_dist[block]["cross"],
            "cross_within_distance_ratio": (
                norm_dist[block]["cross"] /
                max(norm_dist[block]["within"], 1e-10)
            ),
        }
        for block in ("GP", "Gaussian")
    }
    info = {
        "tumor_site": str(tumor_site),
        "compare_subtrees": list(groups),
        "full_counts": dict(zip(groups, map(len, pools))),
        "selection_counts": dict(zip(groups, map(len, selecting))),
        "evaluation_counts": dict(zip(groups, map(len, evaluating))),
        "n_permutations": n_permutations,
        "n_bootstrap": n_bootstrap,
        "n_modeled_genes": len(genes),
        "reference_genes_from_existing_Figures_A_B": reference,
        "model_selected_gene_candidates_Figure_G": top_genes,
        "standardized_latent_distances": dist_summary,
        "gene_selection": "Selection half: GP cross-minus-within > 0, "
                          "prefer positive excess over same-abundance-bin "
                          "median; evaluate on disjoint cells",
        "interpretation": "Descriptive decoder sensitivity beyond within-subtree "
                          "swaps; raw effects are not matched for latent distance, "
                          "not gene regulation or causal lineage effects",
    }
    (folder / "cross_subtree_analysis_summary.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Cross-subtree control figures F/G saved:", folder)
    print("GP standardized latent-distance ratio cross/within: "
          f"{dist_summary['GP']['cross_within_distance_ratio']:.3f}")
    return {
        "output_dir": str(folder),
        "all_gene_responses": out,
        "reference_gene_responses": reference_data,
        "selected_cross_subtree_genes": selected,
        "summary": info,
    }


if __name__ == "__main__":
    print("Import this module in your 3724 notebook; see the usage example above.")



