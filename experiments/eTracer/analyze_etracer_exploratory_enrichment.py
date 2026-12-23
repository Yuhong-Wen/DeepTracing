"""Original exploratory ORA for Figure B, EE–LE only; no figures."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

def _bh(values):
    p = np.asarray(values, dtype=float)
    idx = np.argsort(p, kind="stable")
    q = p[idx] * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    result = np.empty(p.size)
    result[idx] = np.clip(q, 0, 1)
    return result

def _load_library(library, gmt_files, organism):
    if library in gmt_files:
        genesets = {}
        with Path(gmt_files[library]).open(encoding="utf-8") as stream:
            for line in stream:
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) >= 3:
                    genesets[fields[0]] = fields[2:]
        if not genesets:
            raise ValueError(f"Empty or invalid GMT: {gmt_files[library]}")
        return genesets
    try:
        import gseapy as gp
    except ImportError as exc:
        raise ImportError(
            "Install gseapy, or pass a local GMT via gmt_files."
        ) from exc
    try:
        return gp.get_library(name=library, organism=organism)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {library} for organism={organism}. "
            "Check gp.get_library_name(organism='Mouse') or use a local GMT."
        ) from exc

def _select_groups(table, min_tested_clones, min_raw_direction_support):
    required = [
        "gene", "n_matched_tested_clones", "discovery_category",
        "den_dominant_direction", "raw_sign_agreement_on_den_sig",
    ]
    missing = [name for name in required if name not in table]
    if missing:
        raise ValueError(f"Missing old fixed-FDR result columns: {missing}")
    t = table.loc[table.n_matched_tested_clones.ge(min_tested_clones)].copy()
    if t.gene.duplicated().any():
        raise ValueError("Duplicate gene symbols in prior results")
    background = set(t.gene.astype(str))
    supported = t.discovery_category.eq("denoised_only") & (
        t.raw_sign_agreement_on_den_sig.ge(min_raw_direction_support))
    direction = t.den_dominant_direction.astype(str)
    groups = {
        "den_only_supported": set(t.loc[supported, "gene"]),
        "den_only_up": set(t.loc[supported & direction.eq("up"), "gene"]),
        "den_only_down": set(t.loc[supported & direction.eq("down"), "gene"]),
        "shared": set(t.loc[t.discovery_category.eq("shared"), "gene"]),
        "raw_only": set(t.loc[t.discovery_category.eq("raw_only"), "gene"]),
    }
    return background, groups

def _ora(background, selected, libraries, period, group,
         min_set_size, max_set_size):
    # Normalize case for mouse gene-symbol matching; preserve original names.
    lookup = {name.upper(): name for name in background}
    if len(lookup) != len(background):
        raise ValueError("Case-insensitive duplicate symbols in background")
    universe = set(lookup)
    selected_upper = {g.upper() for g in selected} & universe
    N, n = len(universe), len(selected_upper)
    rows = []
    if n == 0:
        return rows
    for library, gene_sets in libraries.items():
        for term, genes in gene_sets.items():
            members = {str(g).upper() for g in genes} & universe
            K = len(members)
            if not min_set_size <= K <= max_set_size:
                continue
            hits = selected_upper & members
            k = len(hits)
            # IMPORTANT: zero-hit pathways also enter BH multiple testing.
            p = float(hypergeom.sf(k - 1, N, K, n)) if k else 1.0
            rows.append({
                "period": period, "group": group, "library": library,
                "term": str(term), "n_background": N, "n_selected": n,
                "pathway_size_in_background": K, "n_hits": k,
                "hit_genes": ";".join(sorted(lookup[g] for g in hits)),
                "enrichment_ratio": (k / n) / (K / N) if k else 0.0,
                "p_value": p,
            })
    return rows

def run_etracer_enrichment(
    results_root="./results_gene_analyse",
    output_dir=None,
    gene_libraries=("GO_Biological_Process_2025", "Reactome_2022"),
    gmt_files=None,
    organism="Mouse",
    min_tested_clones=5,
    min_raw_direction_support=.70,
    min_set_size=5,
    max_set_size=500,
    min_selected_genes=3,
):
    """Compute only original Figure B's EE–LE den_only_down ORA."""
    root = Path(results_root)
    out = Path(output_dir) if output_dir else root / "exploratory_uncalibrated_pathways"
    out.mkdir(parents=True, exist_ok=True)
    period, group = "4_to_6", "den_only_down"
    source = root / "fixed_fdr_clone_discoveries" / f"{period}_all_gene_discoveries.csv"
    table = pd.read_csv(source)
    background, groups = _select_groups(table, min_tested_clones, min_raw_direction_support)
    names = groups[group]
    if len(names) < min_selected_genes:
        raise ValueError(f"{period}: {group} has only {len(names)} genes.")
    libraries = {key: _load_library(key, gmt_files or {}, organism) for key in gene_libraries}
    rows = _ora(background, names, libraries, period, group, min_set_size, max_set_size)
    if not rows:
        raise ValueError("No pathways overlap the tested background within size limits.")
    result = pd.DataFrame(rows)
    # Original BH scope: all tested terms across both libraries, for this group.
    result["FDR_BH"] = _bh(result.p_value)
    stage = out / period
    stage.mkdir(exist_ok=True)
    (stage / "tested_gene_background.txt").write_text(
        "\n".join(sorted(background)) + "\n", encoding="utf-8")
    (stage / f"{group}_genes.txt").write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")
    result.to_csv(out / "all_pathway_tests.csv.gz", index=False, compression="gzip")
    result.loc[result.FDR_BH.le(.05) & result.n_hits.ge(2)].sort_values(
        ["FDR_BH", "p_value"]).to_csv(stage / "significant_pathways_q_le_0.05.csv", index=False)
    summary = pd.DataFrame([dict(period=period, group=group, n_genes=len(names),
                                 n_background=len(background))])
    summary.to_csv(out / "candidate_group_sizes.csv", index=False)
    print(summary.to_string(index=False))
    warnings.warn("Exploratory ORA; pathway BH q-values do not calibrate upstream gene selection.",
                  UserWarning, stacklevel=2)
    return {"pathways": result, "groups": summary, "output_dir": out}
