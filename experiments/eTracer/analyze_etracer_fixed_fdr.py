"""Compute matched clone-level statistics and cross-clone candidates (no figures)."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def _natural_key(value):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", str(value))]

def _safe_name(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value))[:90]

def _as_bool(series):
    return series.astype("string").str.lower().isin({"true", "1", "t", "yes"}).fillna(False)

def _read_summary(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run run_temporal_gene_analysis first")
    tab = pd.read_csv(path, dtype={"group": "string"})
    needed = {"group", "group_type", "time_from", "time_to", "n_from", "n_to"}
    if not needed.issubset(tab.columns):
        raise ValueError(f"{path} missing columns: {sorted(needed - set(tab.columns))}")
    return tab

def _eligible_clones(raw_summary, den_summary, t0, t1, min_cells):
    def select(s):
        mask = (
            s["group_type"].astype(str).eq("Lineage")
            & s["time_from"].eq(t0)
            & s["time_to"].eq(t1)
            & s["n_from"].ge(min_cells)
            & s["n_to"].ge(min_cells)
        )
        return set(s.loc[mask, "group"].dropna().astype(str))
    return sorted(select(raw_summary) & select(den_summary), key=_natural_key)

def _read_clone_gene_table(folder, clone, t0, t1):
    path = folder / "gene_tables" / f"Lineage__{_safe_name(clone)}__{t0}_to_{t1}.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing per-clone statistics: {path}")
    tab = pd.read_csv(path, usecols=["gene", "log2FC", "fdr", "tested"])
    if tab["gene"].duplicated().any():
        raise ValueError(f"Repeated gene identifiers in {path}")
    tab["gene"] = tab["gene"].astype(str)
    tab["tested"] = _as_bool(tab["tested"])
    for col in ("log2FC", "fdr"):
        tab[col] = pd.to_numeric(tab[col], errors="coerce")
    return tab

def _matched_stage(raw_folder, den_folder, clones, t0, t1):
    pieces, audits = [], []
    for clone in clones:
        raw = _read_clone_gene_table(raw_folder, clone, t0, t1)
        den = _read_clone_gene_table(den_folder, clone, t0, t1)
        merged = raw.merge(den, on="gene", how="inner", suffixes=("_raw", "_den"),
                           validate="one_to_one")
        ok = (merged["tested_raw"] & merged["tested_den"]
              & np.isfinite(merged["log2FC_raw"])
              & np.isfinite(merged["log2FC_den"])
              & np.isfinite(merged["fdr_raw"])
              & np.isfinite(merged["fdr_den"]))
        audits.append({
            "period": f"{t0}_to_{t1}", "clone": clone,
            "raw_genes": len(raw), "denoised_genes": len(den),
            "common_gene_names": len(merged), "matched_testable_genes": int(ok.sum()),
        })
        sub = merged.loc[ok, ["gene", "log2FC_raw", "fdr_raw",
                               "log2FC_den", "fdr_den"]].copy()
        sub["clone"] = clone
        pieces.append(sub)
    if not pieces:
        raise ValueError(f"No matched clone-gene comparisons in {t0}->{t1}")
    table = pd.concat(pieces, ignore_index=True)
    if table.empty:
        raise ValueError(f"No genes testable in both sources in {t0}->{t1}")
    return table, pd.DataFrame(audits)

def _summarize_genes(matched, q, min_abs_fc, min_tested_clones,
                     min_sig_clones, min_sig_fraction, min_direction_consistency):
    rows = []
    for gene, sub in matched.groupby("gene", sort=True):
        n = len(sub)
        raw = sub.log2FC_raw.to_numpy(dtype=float)
        den = sub.log2FC_den.to_numpy(dtype=float)
        sig_raw = (sub.fdr_raw.to_numpy() < q) & (np.abs(raw) >= min_abs_fc)
        sig_den = (sub.fdr_den.to_numpy() < q) & (np.abs(den) >= min_abs_fc)
        row = {"gene": gene, "n_matched_tested_clones": n}
        for label, values, mask in (("raw", raw, sig_raw), ("den", den, sig_den)):
            n_up = int(np.sum(mask & (values > 0)))
            n_down = int(np.sum(mask & (values < 0)))
            n_sig = n_up + n_down
            dom_n = max(n_up, n_down)
            dom_dir = "up" if n_up > n_down else "down" if n_down > n_up else "tie"
            sig_frac = n_sig / n
            consistency = dom_n / n_sig if n_sig else 0.0
            candidate = bool(
                n >= min_tested_clones and n_sig >= min_sig_clones
                and sig_frac >= min_sig_fraction
                and consistency >= min_direction_consistency
            )
            row.update({
                f"{label}_n_sig": n_sig,
                f"{label}_n_up": n_up,
                f"{label}_n_down": n_down,
                f"{label}_sig_fraction": sig_frac,
                f"{label}_direction_consistency": consistency,
                f"{label}_dominant_direction": dom_dir,
                f"{label}_median_signed_log2FC": float(np.median(values)),
                f"{label}_median_abs_log2FC": float(np.median(np.abs(values))),
                f"{label}_crossclone_candidate": candidate,
            })

        # An independent raw confirmation is NOT implied here: only the signs
        # of the already observed raw values are compared to decoder calls.
        if np.any(sig_den):
            direction = np.sign(den[sig_den])
            row["raw_sign_agreement_on_den_sig"] = float(
                np.mean(np.sign(raw[sig_den]) == direction)
            )
            row["raw_median_abs_fc_on_den_sig"] = float(np.median(np.abs(raw[sig_den])))
        else:
            row["raw_sign_agreement_on_den_sig"] = np.nan
            row["raw_median_abs_fc_on_den_sig"] = np.nan

        is_raw, is_den = row["raw_crossclone_candidate"], row["den_crossclone_candidate"]
        row["discovery_category"] = (
            "shared" if is_raw and is_den
            else "denoised_only" if is_den
            else "raw_only" if is_raw
            else "neither"
        )
        row["extra_den_sig_clones"] = row["den_n_sig"] - row["raw_n_sig"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["den_n_sig", "den_sig_fraction", "den_median_abs_log2FC", "gene"],
        ascending=[False, False, False, True], kind="stable"
    ).reset_index(drop=True)

def _overview(period, q, genes):
    valid = genes[genes.n_matched_tested_clones > 0]
    return {
        "period": period, "fdr_threshold": q,
        "n_matched_testable_genes": len(valid),
        "n_shared_candidates": int(valid.discovery_category.eq("shared").sum()),
        "n_denoised_only_candidates": int(valid.discovery_category.eq("denoised_only").sum()),
        "n_raw_only_candidates": int(valid.discovery_category.eq("raw_only").sum()),
        "n_raw_crossclone_candidates": int(valid.raw_crossclone_candidate.sum()),
        "n_den_crossclone_candidates": int(valid.den_crossclone_candidate.sum()),
        "n_genes_with_any_raw_sig_clone": int(valid.raw_n_sig.gt(0).sum()),
        "n_genes_with_any_den_sig_clone": int(valid.den_n_sig.gt(0).sum()),
    }

def analyze_etracer_fixed_fdr(
    results_root="./results_gene_analyse",
    output_dir=None,
    time_pairs=((0, 4), (4, 6)),
    fdr_threshold=0.05,
    fdr_sensitivity=(),
    fc_threshold=0.5,
    min_cells_per_time=10,
    min_tested_clones=5,
    min_sig_clones=3,
    min_sig_fraction=0.30,
    min_direction_consistency=0.80,
    min_raw_sign_support_for_prioritization=0.70,
):
    """Read saved per-clone FDR/FC results and produce matched comparisons.

    FDR here refers to *precomputed*, within-clone BH-corrected Welch p values.
    The across-clone candidate rule is descriptive; it has not been assigned
    its own gene-level FDR. Do not call candidate counts verified discoveries.
    """
    root = Path(results_root)
    raw_folder = root / "raw_temporal_DE"
    den_folder = root / "denoised_temporal_DE"
    out = Path(output_dir) if output_dir is not None else root / "fixed_fdr_clone_discoveries"
    out.mkdir(parents=True, exist_ok=True)
    if not (0 < fdr_threshold < 1):
        raise ValueError("fdr_threshold must be between 0 and 1")
    if not (0 <= min_sig_fraction <= 1 and 0 <= min_direction_consistency <= 1):
        raise ValueError("Support fractions must lie between 0 and 1")

    raw_summary = _read_summary(raw_folder / "all_comparison_summary.csv")
    den_summary = _read_summary(den_folder / "all_comparison_summary.csv")
    q_values = sorted(set([fdr_threshold, *fdr_sensitivity]))

    gene_results, clone_results, overview_rows, all_audits = {}, {}, [], []
    for t0, t1 in time_pairs:
        period = f"{t0}_to_{t1}"
        clones = _eligible_clones(raw_summary, den_summary, t0, t1, min_cells_per_time)
        if not clones:
            raise ValueError(f"No shared eligible Lineage clones for {period}")
        matched, audit = _matched_stage(raw_folder, den_folder, clones, t0, t1)
        all_audits.append(audit)
        matched.to_csv(out / f"{period}_matched_clone_gene_tests.csv.gz",
                       index=False, compression="gzip")
        period_genes = None
        for q in q_values:
            genes = _summarize_genes(
                matched, q, fc_threshold, min_tested_clones, min_sig_clones,
                min_sig_fraction, min_direction_consistency
            )
            overview_rows.append(_overview(period, q, genes))
            if np.isclose(q, fdr_threshold):
                period_genes = genes
        assert period_genes is not None
        period_genes["raw_supported_den_only"] = (
            period_genes.discovery_category.eq("denoised_only")
            & period_genes.raw_sign_agreement_on_den_sig.ge(
                min_raw_sign_support_for_prioritization)
        )
        period_genes.to_csv(out / f"{period}_all_gene_discoveries.csv", index=False)
        candidates = period_genes[period_genes.discovery_category.ne("neither")].copy()
        candidates.to_csv(out / f"{period}_crossclone_candidates.csv", index=False)
        prioritized = period_genes[period_genes.raw_supported_den_only].copy()
        prioritized = prioritized.sort_values(
            ["den_n_sig", "raw_sign_agreement_on_den_sig", "den_median_abs_log2FC"],
            ascending=False
        )
        prioritized.to_csv(out / f"{period}_denoised_only_raw_direction_supported.csv",
                           index=False)
        gene_results[period] = period_genes
        clone_results[period] = clones
        print(f"{period}: {len(clones)} shared eligible clones, {len(period_genes)} genes with matched tests")
        print("  candidate categories:",
              period_genes.discovery_category.value_counts().to_dict())
        print("  denoised-only with raw direction agreement >= "
              f"{min_raw_sign_support_for_prioritization:g}: {len(prioritized)}")

    overview = pd.DataFrame(overview_rows)
    overview.to_csv(out / "fixed_fdr_discovery_overview.csv", index=False)
    pd.concat(all_audits, ignore_index=True).to_csv(
        out / "matching_audit_by_clone.csv", index=False)

    warnings.warn(
        "These are nominal within-clone BH/FDR comparisons on the same cells; "
        "decoder predictions can reduce variance. Neither across-clone discovery "
        "counts nor temporal reversals have calibrated biological false-discovery "
        "rates. Raw sign agreement is descriptive, not independent validation.",
        UserWarning, stacklevel=2
    )
    print("Saved results in:", out.resolve())
    return {"genes_by_period": gene_results, "clones_by_period": clone_results,
            "overview": overview, "output_dir": out}

