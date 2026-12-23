"""Fullset ORA for Figure 5f (BL–EE); original test engine, no figures."""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom


def _bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not p.size:
        return p.copy()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected valid finite p-values in [0, 1]")
    order = np.argsort(p, kind="mergesort")
    q_sorted = p[order] * len(p) / np.arange(1, len(p) + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    output = np.empty_like(q_sorted)
    output[order] = np.clip(q_sorted, 0, 1)
    return output


def _bool_col(s):
    return s.astype(str).str.lower().isin(("true", "1", "t", "yes"))


def _load_genesets(libraries, gmt_files, organism):
    result = {}
    gmt_files = {} if gmt_files is None else dict(gmt_files)
    for name in libraries:
        if name in gmt_files:
            terms = {}
            with Path(gmt_files[name]).open("r", encoding="utf-8") as handle:
                for line in handle:
                    fields = line.strip().split("\t")
                    if len(fields) >= 3:
                        terms[fields[0]] = fields[2:]
            if not terms:
                raise ValueError("GMT file is empty or invalid: " + str(gmt_files[name]))
        else:
            try:
                import gseapy as gp
            except ImportError as exc:
                raise ImportError("Install gseapy, or supply local GMT files") from exc
            try:
                terms = gp.get_library(name=name, organism=organism)
            except Exception as exc:
                raise RuntimeError(
                    "Unable to download library {!r} for {!r}; provide a local GMT. "
                    "Available libraries depend on the provider/version.".format(name, organism)
                ) from exc
        result[name] = terms
        print("Gene-set library {!r}: {} terms".format(name, len(terms)))
    return result


def _get_inputs(path, min_tested_clones):
    if not path.exists():
        raise FileNotFoundError("Expected prior gene table: " + str(path))
    df = pd.read_csv(path)
    required = {
        "gene", "n_matched_tested_clones", "raw_crossclone_candidate",
        "den_crossclone_candidate", "raw_dominant_direction",
        "den_dominant_direction", "discovery_category",
        "raw_sign_agreement_on_den_sig",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("{} is missing columns: {}".format(path, missing))
    df = df.loc[pd.to_numeric(df["n_matched_tested_clones"], errors="coerce")
    .ge(min_tested_clones)].copy()
    df["gene"] = df["gene"].astype(str)
    if df["gene"].duplicated().any():
        raise ValueError("Duplicated genes in " + str(path))
    # Gene-set databases generally use symbols; reject ambiguous symbols.
    uc = df.gene.str.upper()
    if uc.duplicated().any():
        raise ValueError("Duplicated gene symbols ignoring case in " + str(path))
    df["raw_flag"] = _bool_col(df["raw_crossclone_candidate"])
    df["den_flag"] = _bool_col(df["den_crossclone_candidate"])
    for source in ("raw", "den"):
        df[source + "_dir"] = df[source + "_dominant_direction"].astype(str).str.lower()
        bad = df[source + "_flag"] & ~df[source + "_dir"].isin(["up", "down"])
        if bad.any():
            raise ValueError("Candidate genes with no valid {} direction: {}".format(
                source, df.loc[bad, "gene"].head(12).tolist()))
    df["sign_support"] = pd.to_numeric(
        df["raw_sign_agreement_on_den_sig"], errors="coerce")
    return df


def _gene_groups(df, raw_direction_support):
    groups = {
        "raw_total": set(df.loc[df.raw_flag, "gene"]),
        "den_total": set(df.loc[df.den_flag, "gene"]),
        "shared": set(df.loc[df.raw_flag & df.den_flag, "gene"]),
        "raw_only": set(df.loc[df.raw_flag & ~df.den_flag, "gene"]),
        "den_only": set(df.loc[~df.raw_flag & df.den_flag, "gene"]),
        "den_only_raw_supported": set(df.loc[
                                          ~df.raw_flag & df.den_flag & df.sign_support.ge(
                                              raw_direction_support), "gene"]),
    }
    for source in ("raw", "den"):
        for direction in ("up", "down"):
            groups[source + "_" + direction] = set(df.loc[
                                                       df[source + "_flag"] & df[source + "_dir"].eq(
                                                           direction), "gene"])
            if source == "den":
                groups["den_only_" + direction] = set(df.loc[
                                                          df.den_flag & ~df.raw_flag & df.den_dir.eq(
                                                              direction), "gene"])
                groups["den_only_supported_" + direction] = set(df.loc[
                                                                    df.den_flag & ~df.raw_flag & df.den_dir.eq(
                                                                        direction) &
                                                                    df.sign_support.ge(raw_direction_support), "gene"])
    assert len(groups["raw_up"] | groups["raw_down"]) == len(groups["raw_total"])
    assert len(groups["den_up"] | groups["den_down"]) == len(groups["den_total"])
    return groups


class _ORAEngine:
    """Sparse pathway-by-gene membership matrix for reproducible ORA."""

    def __init__(self, genes, libraries, min_set_size, max_set_size):
        self.genes = sorted(set(genes), key=lambda x: x.upper())
        self.lookup = {g.upper(): g for g in self.genes}
        self.gene_index = {g.upper(): i for i, g in enumerate(self.genes)}
        self.N = len(self.genes)
        r, c, self.library, self.term, self.members = [], [], [], [], []
        for lib, pathways in libraries.items():
            for term, geneset in pathways.items():
                inds = sorted({self.gene_index[g.upper()] for g in geneset
                               if isinstance(g, str) and g.upper() in self.gene_index})
                if not (min_set_size <= len(inds) <= max_set_size):
                    continue
                k = len(self.term)
                self.library.append(str(lib))
                self.term.append(str(term))
                self.members.append(np.asarray(inds, dtype=int))
                r.extend([k] * len(inds))
                c.extend(inds)
        if not self.term:
            raise ValueError("No gene sets overlap the tested background after size filtering")
        self.M = sparse.csr_matrix(
            (np.ones(len(r), dtype=np.int8), (r, c)),
            shape=(len(self.term), self.N), dtype=np.int16)
        self.K = np.asarray([len(m) for m in self.members], dtype=int)

    def gene_vector(self, selected):
        mask = np.zeros(self.N, dtype=np.int16)
        missing = []
        for name in selected:
            i = self.gene_index.get(name.upper())
            if i is None:
                missing.append(name)
            else:
                mask[i] = 1
        if missing:
            raise ValueError("Candidate genes missing from background: " + str(missing[:10]))
        return mask

    def statistics(self, vec):
        n = int(vec.sum())
        k = np.asarray(self.M @ vec).reshape(-1).astype(int)
        if n <= 0:
            p = np.ones(len(self.term), dtype=float)
        else:
            p = hypergeom.sf(k - 1, self.N, self.K, n)
            p[k == 0] = 1.0
        q = _bh(p)  # across ALL tested terms/libraries for this gene group
        return n, k, p, q

    def results(self, period, group, selected):
        vec = self.gene_vector(selected)
        n, k, p, q = self.statistics(vec)
        rows = []
        for j, (library, term) in enumerate(zip(self.library, self.term)):
            hits = self.members[j][vec[self.members[j]] != 0]
            rows.append({
                "period": period, "group": group, "library": library, "term": term,
                "n_background": self.N, "n_selected": n,
                "pathway_size_in_background": int(self.K[j]), "n_hits": int(k[j]),
                "gene_ratio": (float(k[j]) / n) if n else 0.0,
                "background_ratio": float(self.K[j]) / self.N,
                "enrichment_ratio": ((float(k[j]) / n) /
                                     (float(self.K[j]) / self.N)) if n else 0.0,
                "p_value": float(p[j]), "FDR_BH": float(q[j]),
                "hit_genes": ";".join(self.genes[z] for z in hits),
            })
        return pd.DataFrame(rows)


def analyze_etracer_total_pathways(
        results_root="./results_gene_analyse",
        output_dir=None,
        gene_libraries=("GO_Biological_Process_2025", "Reactome_2022"),
        gmt_files=None,
        organism="Mouse",
        min_tested_clones=5,
        min_set_size=5,
        max_set_size=500,
        min_selected_genes=3,
        q_cutoff=.05,
):
    """Run the original fullset ORA for only the two Figure 5f groups."""
    root = Path(results_root)
    out = Path(output_dir) if output_dir is not None else root / "fullset_pathway_comparison"
    out.mkdir(parents=True, exist_ok=True)
    period = "0_to_4"
    df = _get_inputs(root / "fixed_fdr_clone_discoveries" /
                     f"{period}_all_gene_discoveries.csv", min_tested_clones)
    groups = _gene_groups(df, .70)
    bg = set(df.gene)
    libraries = _load_genesets(tuple(gene_libraries), gmt_files, organism)
    engine = _ORAEngine(bg, libraries, min_set_size, max_set_size)
    stage = out / period
    stage.mkdir(exist_ok=True)
    (stage / "common_tested_gene_background.txt").write_text(
        "\n".join(sorted(bg)) + "\n", encoding="utf-8")
    tests, sizes = [], []
    for group in ("den_total", "shared"):
        selected = groups[group]
        if len(selected) < min_selected_genes:
            raise ValueError(f"{period}: {group} has only {len(selected)} genes; cannot reproduce Figure 5f.")
        (stage / f"{group}_genes.txt").write_text(
            "\n".join(sorted(selected)) + "\n", encoding="utf-8")
        sizes.append(dict(period=period, group=group, n_genes=len(selected), n_background=len(bg)))
        tests.append(engine.results(period, group, selected))
    tests = pd.concat(tests, ignore_index=True)
    sizes = pd.DataFrame(sizes)
    tests.to_csv(out / "all_raw_vs_deeptracing_ORA_tests.csv.gz", index=False, compression="gzip")
    sizes.to_csv(out / "gene_set_group_sizes.csv", index=False)
    tests.loc[tests.FDR_BH.le(q_cutoff) & tests.n_hits.ge(2)].to_csv(
        stage / "significant_pathways.csv", index=False)
    print(sizes.to_string(index=False))
    warnings.warn("Exploratory ORA; pathway BH q-values do not calibrate upstream gene selection.",
                  UserWarning, stacklevel=2)
    return {"pathways": tests, "sizes": sizes, "output_dir": out}


def audit_additional_pathways(pathways, output_dir, period="0_to_4",
                              q_cutoff=.05, min_new_hits=2):
    """Reconstruct the Figure 5f additional-hit audit from the original ORA.

    Shared is a subset of den_total. New hits are den_total minus shared hits,
    not a new enrichment run. Keep the original group-level q-values.
    """
    if not isinstance(pathways, pd.DataFrame):
        pathways = pd.read_csv(pathways)
    cols = ["library", "term", "n_background", "n_selected",
            "pathway_size_in_background", "n_hits", "hit_genes", "FDR_BH"]
    den = pathways.loc[pathways.period.eq(period) & pathways.group.eq("den_total"), cols]
    shared = pathways.loc[pathways.period.eq(period) & pathways.group.eq("shared"), cols]
    if den.empty or shared.empty:
        raise ValueError("Both den_total and shared ORA results are required.")
    merged = den.merge(shared, on=["library", "term"], how="outer",
                       suffixes=("_den", "_shared"), validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("den_total and shared must use identical tested pathways.")
    for col in ("n_background", "pathway_size_in_background"):
        if not merged[col + "_den"].eq(merged[col + "_shared"]).all():
            raise ValueError(f"Different {col} across ORA groups.")
    if (merged.n_selected_shared > merged.n_selected_den).any():
        raise ValueError("Shared candidate set cannot be larger than den_total.")

    def hits(value):
        return set() if pd.isna(value) else {g.strip() for g in str(value).split(";") if g.strip()}

    rows = []
    for row in merged.itertuples(index=False):
        d, s = hits(row.hit_genes_den), hits(row.hit_genes_shared)
        if not s <= d or len(d) != row.n_hits_den or len(s) != row.n_hits_shared:
            raise ValueError(f"ORA hit membership/count mismatch for {row.term}")
        extra = d - s
        rows.append({"library": row.library, "term": row.term,
                     "den_q": row.FDR_BH_den, "shared_q": row.FDR_BH_shared,
                     "n_extra_hits": len(extra), "extra_hit_genes": ";".join(sorted(extra))})
    audit = pd.DataFrame(rows)
    priority = audit.loc[audit.den_q.le(q_cutoff) & audit.shared_q.gt(q_cutoff) &
                         audit.n_extra_hits.ge(min_new_hits)].copy()
    priority = priority.sort_values(["den_q", "n_extra_hits", "term"], ascending=[True, False, True])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / f"{period}_all_new_hit_pathways.csv", index=False)
    priority.to_csv(out / f"{period}_priority_new_hit_pathways.csv", index=False)
    print(f"{period}: {len(priority)} additional significant pathways with >= {min_new_hits} new hits.")
    return priority
