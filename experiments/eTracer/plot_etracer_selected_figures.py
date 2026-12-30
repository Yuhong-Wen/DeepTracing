"""Unified plotting module: Figure 5f, Figure A, Figure B (EE–LE only), Figure C.

No DE or ORA is recomputed here. Save SVG/PDF/PNG and show in Jupyter.
All panels retain the original criteria and data sources.
"""
from __future__ import annotations

import re
from pathlib import Path
from textwrap import fill
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


COLORS = {
    "shared": "#53799D",
    "raw_only": "#A8AEB2",
    "den_supported": "#9774A9",
    "den_other": "#DAC9E2",
    "raw": "#547C9D",
    "den": "#9876AA",
    "first": "#4B7598",
    "second": "#AF785C",
    "zero": "#8E949A",
}

DEFAULT_GENES = {
    "0_to_4": ("Hsp90aa1", "Socs3", "Ccl2"),
    "4_to_6": ("Cdk1", "Birc5", "Ube2c"),
}

# Post hoc representative terms; these are NOT the top five by adjusted p.
# IDs affect display only. Missing/ineligible terms are never forced into a plot.
EE_LE_IDS = ("R-HSA-69278", "R-HSA-69618", "R-HSA-2500257")
SHARED_IDS = ("R-HSA-877300", "R-HSA-909733", "R-HSA-1280215",
              "GO:0051607", "GO:0002181")

def _prefer(frame, ids, limit, overlap=.85):
    import warnings
    frame = frame.sort_values(["FDR_BH", "p_value", "term"], kind="stable").reset_index(drop=True)
    chosen = []
    for key in ids:
        if len(chosen) >= limit:
            break
        match = frame.term.astype(str).str.contains(re.escape(key) + r"(?![0-9])", regex=True)
        if not match.any():
            warnings.warn(f"Not eligible for display: {key}; trying other significant terms.")
        else:
            chosen.append(int(frame.index[match][0]))
    hits = [set(str(g).split(";")) - {"", "nan"} for g in frame.hit_genes]
    for j in frame.index:
        if len(chosen) >= limit:
            break
        if j not in chosen and not any(len(hits[j] & hits[k]) / max(1, len(hits[j] | hits[k])) >= overlap for k in chosen):
            chosen.append(j)
    return frame.iloc[chosen].sort_values(["FDR_BH", "p_value", "term"]).copy()


def _period_name(period):
    return "Weeks " + period.replace("_to_", "–")

def _require_columns(table, columns, path):
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError("{} is missing columns: {}".format(path, sorted(missing)))

def _style():
    return plt.rc_context({
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": "#464B51",
        "axes.labelcolor": "#24272A", "text.color": "#24272A",
        "xtick.color": "#41464B", "ytick.color": "#41464B",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

def _clean_axes(ax, grid="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#E8EAEC", linewidth=.65)
        ax.set_axisbelow(True)

def _category_counts(table, support_cutoff):
    category = table.discovery_category.astype(str)
    is_den = category.eq("denoised_only")
    support = pd.to_numeric(table.raw_sign_agreement_on_den_sig,
                            errors="coerce").ge(support_cutoff)
    return {
        "shared": int(category.eq("shared").sum()),
        "raw_only": int(category.eq("raw_only").sum()),
        "den_supported": int((is_den & support).sum()),
        "den_other": int((is_den & ~support).sum()),
    }

def _short_term(name):
    s = re.sub(r"\s*\(GO:\d+\)$", "", str(name))
    s = re.sub(r"\s+R-HSA-\d+$", "", s)
    return s

def _representatives(pathways, period, group, max_n=5, q_cutoff=.05):
    eligible = pathways.loc[
        (pathways.period == period) & (pathways.group == group)
        & (pathways.FDR_BH <= q_cutoff) & (pathways.n_hits >= 2)
    ].sort_values(["FDR_BH", "p_value", "term"], kind="stable")
    return _prefer(eligible, EE_LE_IDS, min(max_n, 3), overlap=.65)

def _plot_one_clone_scatter(ax, subset, gene, color):
    g = subset.loc[subset.gene.eq(gene)].copy()
    raw = pd.to_numeric(g.log2FC_raw, errors="coerce").to_numpy(dtype=float)
    den = pd.to_numeric(g.log2FC_den, errors="coerce").to_numpy(dtype=float)
    good = np.isfinite(raw) & np.isfinite(den)
    raw, den = raw[good], den[good]
    if not len(raw):
        ax.text(.5, .5, "No paired clone-level tests", transform=ax.transAxes,
                ha="center", va="center", fontsize=9)
        ax.set_title(gene, loc="left", fontstyle="italic", fontweight="bold")
        _clean_axes(ax, grid=None)
        return
    max_range = max(.6, float(np.max(np.abs(np.r_[raw, den]))) * 1.12)
    ax.plot([-max_range, max_range], [-max_range, max_range], ls="--",
            color="#B2B5B9", lw=1.1, zorder=1)
    ax.axhline(0, lw=.7, color="#D1D3D5", zorder=0)
    ax.axvline(0, lw=.7, color="#D1D3D5", zorder=0)
    ax.scatter(raw, den, c=color, s=30, alpha=.82,
               edgecolors="white", linewidths=.35, zorder=2)
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_aspect("equal", adjustable="box")
    # This descriptive agreement is *not* validation on independent samples.
    agreement = int(np.sum(np.sign(raw) == np.sign(den)))
    ax.text(.025, .975, "n={} clones; same sign {}/{}".format(
        len(raw), agreement, len(raw)), transform=ax.transAxes,
        ha="left", va="top", fontsize=8, color="#50565A")
    ax.set_title(gene, loc="left", fontstyle="italic", fontweight="bold")
    ax.set_xlabel("Raw UMI log2FC", fontsize=9)
    ax.set_ylabel("Inferred log2FC", fontsize=9)
    ax.tick_params(labelsize=8)
    _clean_axes(ax, grid=None)

def _save(fig, folder, stem, dpi=260, show=True):
    paths = {}
    for extension in ("svg", "pdf", "png"):
        dst = folder / "{}.{}".format(stem, extension)
        fig.savefig(dst, dpi=dpi, facecolor="white", bbox_inches="tight")
        paths[extension] = dst
    if show:
        plt.show()
    plt.close(fig)
    return paths

def plot_candidate_counts(gene_tables, folder, support_cutoff=.70, show=True):
    """Panel A: balanced stacked bars; shared genes counted in both sources."""
    with _style():
        periods = list(gene_tables)
        fig, ax = plt.subplots(figsize=(9.8, 4.45))
        positions, labels = [], []
        for i, period in enumerate(periods):
            counts = _category_counts(gene_tables[period], support_cutoff)
            y_raw, y_den = 3 * i, 3 * i + 0.92
            for pos, mode, keys in (
                (y_raw, "Raw UMI", ("shared", "raw_only")),
                (y_den, "DeepTracing-inferred", ("shared", "den_supported", "den_other")),
            ):
                positions.append(pos)
                labels.append("{}  |  {}".format(_period_name(period), mode))
                left = 0
                for key in keys:
                    n = counts[key]
                    if n:
                        ax.barh(pos, n, left=left, height=.66,
                                color=COLORS[key], edgecolor="white", linewidth=.7)
                        if n >= 10:
                            ax.text(left + n / 2, pos, str(n), va="center", ha="center",
                                    fontsize=10, color=("white" if key in
                                                      ("shared", "den_supported") else "#303438"),
                                    fontweight="bold")
                        left += n
                ax.text(left + 3, pos, "n={}".format(left), va="center",
                        ha="left", fontsize=10, color="#44494D")
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()
        xmax = max(max(sum(_category_counts(t, support_cutoff)[k] for k in keys)
                       for keys in (("shared", "raw_only"), ("shared", "den_supported", "den_other")))
                   for t in gene_tables.values())
        ax.set_xlim(0, xmax * 1.12 + 2)
        ax.set_xlabel("Number of genes passing cross-clone candidate criteria")
        ax.set_title("a  Temporal candidate-gene detection", loc="left",
                     fontweight="bold", pad=12)
        _clean_axes(ax)
        handles = [
            Patch(facecolor=COLORS["shared"], label="Detected by both"),
            Patch(facecolor=COLORS["raw_only"], label="Raw only"),
            Patch(facecolor=COLORS["den_supported"],
                  label="DeepTracing only; raw direction support ≥ {:.0%}".format(support_cutoff)),
            Patch(facecolor=COLORS["den_other"], label="DeepTracing only; other"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.22),
                  ncol=2, frameon=False, fontsize=9, columnspacing=1.5)
        fig.text(.51, -.075, "Candidate calls use nominal within-clone Welch/BH criteria (exploratory).",
                 ha="center", fontsize=9, color="#666A6E")
        return _save(fig, folder, "Figure_eTRACER_A_candidate_genes", show=show)

def plot_pathways_ee_le(pathways, folder, q_cutoff=.05, max_n=5, show=True):
    """Original Figure B lower section, alone: EE–LE den_only_down."""
    tab = _representatives(pathways, "4_to_6", "den_only_down", max_n, q_cutoff)
    tab = tab.sort_values(["FDR_BH", "p_value", "term"], kind="stable")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = "Figure_eTRACER_B_EE_LE_pathways"
    tab.to_csv(folder / f"{stem}_displayed_pathways.csv", index=False)
    threshold = -np.log10(q_cutoff)
    x = -np.log10(tab.FDR_BH.clip(lower=1e-300).to_numpy(dtype=float))
    x_min = max(0.0, threshold - .20)
    x_max = max(x_min + .70, float(x.max()) + .18) if len(x) else x_min + 1.
    dot_area = lambda n: 40 + 11 * float(n)
    color = COLORS["den_supported"]
    with _style():
        fig, ax = plt.subplots(figsize=(9.4, 4.25))
        _clean_axes(ax)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.9)
            spine.set_edgecolor("#565D62")
        ax.set_xlim(x_min, x_max)
        ax.axvline(threshold, color="#93999E", ls="--", lw=1, zorder=1)
        ax.set_xlabel(r"$-\log_{10}$(BH-adjusted pathway $p$)", fontsize=10)
        ax.set_title("EE–LE  ·  Direction-supported inferred-only decreases", loc="left",
                     fontweight="bold", fontsize=10.5, pad=12)
        if len(tab):
            y = np.arange(len(tab))
            ax.scatter(x, y, s=[dot_area(n) for n in tab.n_hits], color=color,
                       alpha=.91, linewidth=.8, edgecolor="white", zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels([fill(_short_term(t), width=40, break_long_words=False)
                                for t in tab.term], fontsize=8.9)
            ax.set_ylim(-.65, len(tab)-.35)
            ax.invert_yaxis()
            hit_max = int(tab.n_hits.max())
            ticks = sorted(set(min(n, hit_max) for n in (3, 6, 12)))
            handles = [ax.scatter([], [], s=dot_area(n), color="#8C9298",
                                  edgecolor="white", linewidth=.7) for n in ticks]
            fig.legend(handles, [str(n) for n in ticks], title="Gene count",
                       loc="lower center", bbox_to_anchor=(.72, .08), ncol=len(ticks),
                       frameon=False, fontsize=9, title_fontsize=9, columnspacing=1.5)
        else:
            ax.text(.5, .5, "No pathway passes threshold", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_yticks([])
        ax.tick_params(axis="y", length=0, pad=7)
        fig.subplots_adjust(left=.49, right=.96, top=.83, bottom=.31)
        fig.suptitle("b  Functional enrichment of temporal gene candidates", x=.49,
                     ha="left", y=.97, fontweight="bold", fontsize=13)
        fig.text(.49, .025, "Exploratory ORA; pathway q values do not calibrate upstream gene selection.",
                 fontsize=8.2, ha="left", color="#62666A")
        return _save(fig, folder, stem, show=show), tab


def plot_clone_agreement(clone_tables, folder, genes_by_period=None, show=True):
    """Panel C: each dot represents a paired raw/denoised gene/clone contrast."""
    genes_by_period = dict(DEFAULT_GENES if genes_by_period is None
                           else genes_by_period)
    periods = list(clone_tables)
    n_rows = max(len(genes_by_period.get(period, ())) for period in periods)
    if n_rows == 0:
        raise ValueError("genes_by_period must specify at least one gene")
    with _style():
        fig, axes = plt.subplots(n_rows, len(periods),
                                 figsize=(5.3 * len(periods), 3.55 * n_rows),
                                 squeeze=False)
        for col, period in enumerate(periods):
            chosen = tuple(genes_by_period.get(period, ()))
            for row in range(n_rows):
                ax = axes[row, col]
                if row >= len(chosen):
                    ax.axis("off")
                else:
                    color = COLORS["first"] if col == 0 else COLORS["second"]
                    _plot_one_clone_scatter(ax, clone_tables[period], chosen[row], color)
                    if row == 0:
                        ax.text(.55, 1.14, _period_name(period), transform=ax.transAxes,
                                fontweight="bold", ha="center", fontsize=12)
        fig.suptitle("c  Clone-level temporal changes in observed and inferred expression",
                     fontweight="bold", fontsize=13, y=.995)
        fig.subplots_adjust(hspace=.45, wspace=.28, top=.89, bottom=.07,
                            left=.09, right=.98)
        return _save(fig, folder, "Figure_eTRACER_C_clone_level_agreement", show=show)

PURPLE = "#9876AA"
BLUE = "#547C9D"

DEFAULT_ADDITIONAL_GO_IDS = (
    "GO:0042981", "R-HSA-9010553", "GO:0071621", "R-HSA-449147", "R-HSA-1234174",
)

def _short_name(term):
    term = str(term)
    term = re.sub(r"\s*\(GO:\d+\)$", "", term)
    term = re.sub(r"\s+R-HSA-\d+$", "", term)
    return term

def _select_terms(data, group, period, n_terms, cutoff, min_hits):
    selection = data.loc[
        data["period"].eq(period)
        & data["group"].eq(group)
        & data["FDR_BH"].le(cutoff)
        & data["n_hits"].ge(min_hits)
    ].copy()
    if group == "shared" and period == "0_to_4":
        return _prefer(selection, SHARED_IDS, n_terms)
    selection = selection.sort_values(
        ["FDR_BH", "p_value", "term"], kind="mergesort"
    )
    # An identical annotation could occur in more than one library.
    selection = selection.drop_duplicates(["library", "term"])
    # Avoid five very similar terms when more distinct significant terms exist.
    chosen = []
    seen = set()
    for _, row in selection.iterrows():
        genes = {x.strip().upper() for x in str(row["hit_genes"]).split(";") if x.strip()}
        key = _short_name(row["term"]).casefold()
        if key in seen:
            continue
        if any(len(genes | prior) > 0 and len(genes & prior) / len(genes | prior) >= 0.85
               for prior in (e[1] for e in chosen)):
            continue
        chosen.append((row, genes))
        seen.add(key)
        if len(chosen) >= n_terms:
            break
    # If diversity filtering left fewer than requested, fill by significance.
    # This matches the original Figure f convention of up to 5 entries/group.
    if len(chosen) < n_terms:
        used = {str(e[0]["library"]) + "||" + str(e[0]["term"]) for e in chosen}
        for _, row in selection.iterrows():
            key = str(row["library"]) + "||" + str(row["term"])
            if key not in used:
                chosen.append((row, set()))
                used.add(key)
                if len(chosen) >= n_terms:
                    break
    return pd.DataFrame([entry[0] for entry in chosen], columns=selection.columns)

def _select_additional_terms(data, audit_table, period, n_terms,
                             cutoff, min_hits, min_new_hits, preferred_go_ids):
    """Filter by audit criteria; display ORIGINAL den_total ORA q-values/hits."""
    audit = audit_table.copy()
    needed = {"library", "term", "den_q", "shared_q", "n_extra_hits"}
    missing = needed - set(audit.columns)
    if missing:
        raise ValueError("Audit table missing columns: " + ", ".join(sorted(missing)))
    if "period" in audit.columns:
        audit = audit.loc[audit.period.eq(period)].copy()
    for c in ("den_q", "shared_q", "n_extra_hits"):
        audit[c] = pd.to_numeric(audit[c], errors="coerce")
    audit = audit.loc[(audit.den_q <= cutoff) &
                      (audit.shared_q > cutoff) &
                      (audit.n_extra_hits >= min_new_hits)].copy()
    if audit.duplicated(["library", "term"]).any():
        raise ValueError("Audit has duplicate library/term rows")

    den = data.loc[data.period.eq(period) & data.group.eq("den_total")].copy()
    if den.duplicated(["library", "term"]).any():
        raise ValueError("ORA table has duplicate den_total library/term rows")
    matching = den.merge(audit[list(needed)], on=["library", "term"],
                         how="inner", validate="one_to_one")
    matching = matching.loc[(matching.FDR_BH <= cutoff) &
                            (matching.n_hits >= min_hits)].copy()
    if not matching.empty and not np.allclose(
            matching["FDR_BH"].to_numpy(dtype=float),
            matching["den_q"].to_numpy(dtype=float), rtol=1e-5, atol=1e-8):
        raise ValueError("Audit and ORA den_total q values differ. Regenerate audit "
                         "using the same fullset ORA table.")

    return _prefer(matching, preferred_go_ids, n_terms)

def plot_figure5f(pathways=None,
                  output_dir="./results_gene_analyse/temporal_program_figures",
                  period="0_to_4",
                  n_terms=5,
                  q_cutoff=0.05,
                  min_hits=2,
                  panel_letter="f",
                  file_stem=None,
                  upper_mode="all_significant",
                  audit_table=None,
                  audit_csv=None,
                  min_new_hits=2,
                  preferred_go_ids=DEFAULT_ADDITIONAL_GO_IDS,
                  source_csv="./results_gene_analyse/fullset_pathway_comparison/"
                             "all_raw_vs_deeptracing_ORA_tests.csv.gz",
                  show=True):
    """Plot a single Figure f with two separate ORA groups, unchanged layout.

    Parameters
    ----------
    pathways : DataFrame, path, or None
        Prefer results['pathways'] from analyze_etracer_total_pathways.
        If None, use the saved fullset ORA CSV at source_csv.
    output_dir : str or Path
        Directory for SVG/PDF/PNG and displayed pathway table.
    period : {'0_to_4','4_to_6'}
        Which transition to display; original Figure f uses '0_to_4'.
    n_terms : int
        Number of significant pathways to display PER group.
    q_cutoff : float
        Pathway-level BH-adjusted q threshold (not gene-level calibration).
    panel_letter : str
        Letter shown before the figure title ("f" for main BL–EE,
        "e" for supplementary EE–LE).
    file_stem : str or None
        Output filename stem. Defaults to the original Figure5f filename
        for BL–EE or an EE–LE supplementary filename for 4_to_6.

    upper_mode : {'all_significant', 'additional_significant'}
        all_significant retains previous behaviour; additional_significant
        restricts ONLY the top section to den_total significant / Shared
        nonsignificant with >=min_new_hits additional den-only gene hits.
    audit_table : pd.DataFrame or None
        E.g. audit_results['0_to_4']['priority'].
    audit_csv : path or None
        Audit CSV if audit_table is not passed. Default under output of
        audit_additional_pathways, derived from source_csv location.
    preferred_go_ids : tuple of str
        Display-order priorities among eligible terms, never bypass filters.

    Returns
    -------
    dict with output paths and the displayed rows.
    """
    if pathways is None:
        pathways = pd.read_csv(source_csv)
    elif isinstance(pathways, (str, Path)):
        pathways = pd.read_csv(pathways)
    else:
        pathways = pathways.copy()
    needed = {"period", "group", "library", "term", "FDR_BH", "p_value",
              "n_hits", "hit_genes"}
    absent = needed - set(pathways.columns)
    if absent:
        raise ValueError("Missing ORA columns: " + ", ".join(sorted(absent)))
    available = set(pathways.loc[pathways.period.eq(period), "group"])
    if not {"den_total", "shared"} <= available:
        raise ValueError(
            "Need groups 'den_total' and 'shared' for {}. "
            "Rerun analyze_etracer_total_pathways(..., "
            "include_supplementary_sets=True) first. Available: {}".format(
                period, sorted(available)))
    for col in ("FDR_BH", "p_value", "n_hits"):
        pathways[col] = pd.to_numeric(pathways[col], errors="coerce")

    if upper_mode == "all_significant":
        upper = _select_terms(pathways, "den_total", period, n_terms, q_cutoff, min_hits)
        upper_label = "DeepTracing-all candidate genes"
    elif upper_mode == "additional_significant":
        if audit_table is None:
            if audit_csv is None:
                audit_csv = (Path(source_csv).parent
                             / "extra_pathway_audit"
                             / "{}_priority_new_hit_pathways.csv".format(period))
            audit_file = Path(audit_csv)
            if not audit_file.is_file():
                raise FileNotFoundError("Missing audit results: {}. Run "
                                        "audit_additional_pathways first.".format(audit_file))
            audit_table = pd.read_csv(audit_file)
        if not isinstance(audit_table, pd.DataFrame):
            raise TypeError("audit_table must be a pandas DataFrame")
        upper = _select_additional_terms(
            pathways, audit_table, period, n_terms, q_cutoff,
            min_hits, min_new_hits, preferred_go_ids)
        upper_label = "Additional pathways in DeepTracing-all"
    else:
        raise ValueError("upper_mode must be 'all_significant' or 'additional_significant'")
    lower = _select_terms(pathways, "shared", period, n_terms, q_cutoff, min_hits)
    selected = pd.concat([upper, lower], ignore_index=True)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if selected.empty:
        raise ValueError("No significant terms in either gene group for {}".format(period))
    if file_stem is None:
        file_stem = ("Figure5f_DeepTracing_all_vs_shared" if period == "0_to_4"
                     else "FigureS3e_EE_LE_DeepTracing_all_vs_shared")
    file_stem = str(file_stem)
    if any(ch in file_stem for ch in ("/", "\\")):
        raise ValueError("file_stem must be a filename without directory separators")
    selected.to_csv(out / "{}_displayed_pathways.csv".format(file_stem), index=False)

    threshold = -np.log10(q_cutoff)
    xs = -np.log10(selected["FDR_BH"].clip(lower=1e-300).to_numpy())
    x_left = max(0.0, threshold - 0.17)
    x_right = max(float(xs.max()) + 0.22, threshold + 0.60)
    if x_right - x_left > 10:
        # Extreme q-values are real; warn through plot width rather than clipping.
        pass

    max_hits = int(max(selected["n_hits"].max(), 1))
    def dot_size(n):
        return 28 + 8.5 * float(n)

    n_upper, n_lower = len(upper), len(lower)
    y_top_header = 0
    y_upper = np.arange(1, n_upper + 1, dtype=float)
    y_bottom_header = n_upper + 2.4
    y_lower = np.arange(y_bottom_header + 1, y_bottom_header + n_lower + 1, dtype=float)

    with plt.rc_context({
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.facecolor": "white", "font.family": "DejaVu Sans",
        "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.edgecolor": "#747B81", "xtick.color": "#383D41",
        "ytick.color": "#383D41", "text.color": "#262B30",
    }):
        fig, ax = plt.subplots(figsize=(10.4, 7.4))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#7B838A")
            spine.set_linewidth(.85)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E9EBED", linewidth=.65)
        ax.axvline(threshold, color="#999FA5", linewidth=.85,
                   linestyle="--", zorder=1)
        if n_upper and n_lower:
            ax.axhline(n_upper + 1.65, color="#BFC5C9", linewidth=.7,
                       linestyle=":", zorder=1)
        y_all, names = [], []
        for frame, ys, color in ((upper, y_upper, PURPLE), (lower, y_lower, BLUE)):
            if not len(frame):
                continue
            these_x = -np.log10(frame["FDR_BH"].clip(lower=1e-300).to_numpy())
            ax.scatter(these_x, ys,
                       s=[dot_size(n) for n in frame["n_hits"]],
                       facecolor=color, edgecolor="white", linewidth=.8,
                       alpha=.95, zorder=3)
            y_all.extend(ys.tolist())
            names.extend(textwrap.fill(_short_name(t), width=44,
                                       break_long_words=False)
                         for t in frame["term"])
        ax.set_yticks(y_all)
        ax.set_yticklabels(names, fontsize=9)
        ax.tick_params(axis="y", length=0, pad=7)
        for y, text, color in ((y_top_header, upper_label, PURPLE),
                               (y_bottom_header, "Shared candidate genes", BLUE)):
            ax.text(x_left + .02 * (x_right - x_left), y, text,
                    fontsize=11, fontweight="bold", color=color,
                    ha="left", va="center", zorder=4)
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(-.65, max(y_bottom_header, y_lower[-1] if n_lower else y_bottom_header) + .55)
        ax.invert_yaxis()
        ax.set_xlabel(r"$-\log_{10}$(BH-adjusted pathway $p$)", fontsize=10)
        label = "BL–EE" if period == "0_to_4" else ("EE–LE" if period == "4_to_6" else period)
        fig.suptitle("{}   Functional enrichment of temporal gene candidates ({})".format(panel_letter, label),
                     fontsize=12, fontweight="medium", x=.51, y=.975)

        size_ticks = sorted(set([max(1, int(round(max_hits * .3))),
                                 max(1, int(round(max_hits * .6))), max_hits]))
        handles = [ax.scatter([], [], s=dot_size(n), color="#999FA5",
                              edgecolor="white", linewidth=.7) for n in size_ticks]
        fig.text(.53, .095, "Gene count", color="#565C61", fontsize=8.5,
                 ha="left", va="center")
        fig.legend(handles, [str(n) for n in size_ticks],
                   loc="lower center", ncol=len(size_ticks),
                   bbox_to_anchor=(.79, .062), frameon=False,
                   fontsize=8.2, handletextpad=.3, columnspacing=1.0)
        fig.text(.51, .026,
                 "Exploratory ORA; pathway q values do not calibrate upstream gene selection.",
                 fontsize=7.6, color="#666B70", ha="center")
        fig.subplots_adjust(left=.44, right=.975, top=.90, bottom=.20)
        files = _save(fig, out, file_stem, show=show)
    print("ORA figure ({}) saved: {}".format(upper_mode, files["svg"]))
    return {"files": files, "displayed_pathways": selected,
            "upper": upper, "lower": lower}

def plot_etracer_selected_figures(
    results_root="./results_gene_analyse",
    output_dir=None,
    support_cutoff=.70,
    pathway_q_cutoff=.05,
    genes_by_period=None,
    show=True,
):
    """Draw ONLY A, B (EE–LE), C, and 5f, all saved and shown."""
    root = Path(results_root)
    fixed = root / "fixed_fdr_clone_discoveries"
    full = root / "fullset_pathway_comparison"
    out = Path(output_dir) if output_dir else root / "temporal_program_figures"
    out.mkdir(parents=True, exist_ok=True)
    periods = ("0_to_4", "4_to_6")
    genes, clones = {}, {}
    for period in periods:
        gene_file = fixed / f"{period}_all_gene_discoveries.csv"
        clone_file = fixed / f"{period}_matched_clone_gene_tests.csv.gz"
        genes[period] = pd.read_csv(gene_file)
        clones[period] = pd.read_csv(clone_file, dtype={"clone": str})
        _require_columns(genes[period], ("gene", "discovery_category",
                          "raw_sign_agreement_on_den_sig"), gene_file)
        _require_columns(clones[period], ("clone", "gene", "log2FC_raw", "log2FC_den"), clone_file)
    b_path = root / "exploratory_uncalibrated_pathways" / "all_pathway_tests.csv.gz"
    b_tests = pd.read_csv(b_path)
    _require_columns(b_tests, ("period", "group", "term", "FDR_BH", "p_value", "n_hits", "hit_genes"), b_path)
    for col in ("FDR_BH", "p_value", "n_hits"):
        b_tests[col] = pd.to_numeric(b_tests[col], errors="coerce")
    if not (b_tests.period.eq("4_to_6") & b_tests.group.eq("den_only_down")).any():
        raise ValueError("Missing original EE–LE den_only_down ORA; run run_etracer_enrichment first.")
    f_tests = pd.read_csv(full / "all_raw_vs_deeptracing_ORA_tests.csv.gz")
    audit = pd.read_csv(full / "extra_pathway_audit" / "0_to_4_priority_new_hit_pathways.csv")
    # Validate against current matched candidate tables, not against the Top 20.
    if genes_by_period is None:
        genes_by_period = DEFAULT_GENES
    examples = []
    for period in periods:
        frame = genes[period]
        eligible = frame.loc[frame.discovery_category.eq("denoised_only") &
                             pd.to_numeric(frame.raw_sign_agreement_on_den_sig, errors="coerce").ge(support_cutoff)]
        requested = list(genes_by_period.get(period, ()))
        missing = set(requested) - (set(eligible.gene) & set(clones[period].gene))
        if missing:
            raise ValueError(f"{period}: {sorted(missing)} are not supported inferred-only examples with paired data. Remove the old genes_by_period argument or update it.")
        examples.append(eligible.set_index("gene").loc[requested].reset_index().assign(period=period))
    pd.concat(examples, ignore_index=True).to_csv(out / "displayed_genes_audit.csv", index=False)
    paths = {}
    paths["A"] = plot_candidate_counts(genes, out, support_cutoff, show=show)
    paths["B_EE_LE"], b_displayed = plot_pathways_ee_le(
        b_tests, out, q_cutoff=pathway_q_cutoff, max_n=5, show=show)
    paths["C"] = plot_clone_agreement(clones, out, genes_by_period=genes_by_period, show=show)
    figure_f = plot_figure5f(
        pathways=f_tests, output_dir=out, period="0_to_4", n_terms=5,
        q_cutoff=pathway_q_cutoff, min_hits=2, min_new_hits=2,
        upper_mode="additional_significant", audit_table=audit, panel_letter="f",
        file_stem="Figure5f_additional_pathways_vs_shared", show=show)
    paths["5f"] = figure_f["files"]
    print("Saved selected figures:", out.resolve())
    for panel, files in paths.items():
        print(f"  {panel}: {files['svg'].name}")
    return {"paths": paths, "B_displayed_pathways": b_displayed,
            "5f_displayed_pathways": figure_f["displayed_pathways"],
            "5f_upper": figure_f["upper"], "output_dir": out}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="./results_gene_analyse")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    plot_etracer_selected_figures(args.results_root, args.output_dir, show=not args.no_show)
