#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot embedding distances for spatial-lineage discordant cell pairs.

Analysis:
    1. Load Puck1_Layer1 spatial coordinates and lineage tree distances.
    2. Load four DeepTracing embeddings: UV, LV, SV, IV.
    3. Analyze Tumor-1 and Tumor-2 separately.
    4. Select same-cell-type cell pairs.
    5. Compare:
        A: Spatially close, lineage-distant
        B: Lineage-close, spatially distant
        NN: Spatially close, lineage-close (reference)
    6. Plot relative median embedding distances.

Outputs:
    embedding_conflict_balance.pdf
    embedding_conflict_balance.csv

No model retraining is required.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist, pdist

# 1. Configuration
ROOT = Path("/home/wenyuhong/DeepTracing110/KPspatial")
INPUT_DIR = ROOT / "data" / "prepared" / "Puck1_Layer1"
TRAIN_DIR = None
TRAIN_DIR_CANDIDATES = [ROOT / "results_Puck1_Layer1" / "train", ROOT.parent / "results_Puck1_Layer1" / "train", Path.cwd() / "results_Puck1_Layer1" / "train"]
OUT_DIR = ROOT / "results_spatial_lineage_discordance" / "Puck1_Layer1" / "embedding_followup"
LATENT_FILES = {"UV": "final_latent.txt", "LV": "gp_latent.txt", "SV": "gp_S_latent.txt", "IV": "gaussian_latent.txt"}
METHOD_ORDER = ["UV", "LV", "SV", "IV"]
METHOD_COLORS = {"DeepTracing_IV": "#C44E52", "DeepTracing_UV": "#ebdb00", "DeepTracing_LV": "#8172B2", "DeepTracing_SV": "#f4b0ca"}
METHOD_LABELS = {"UV": "DeepTracing-UV", "LV": "DeepTracing-LV", "SV": "DeepTracing-SV", "IV": "DeepTracing-IV"}
SPATIAL_NEAR_Q = 0.10
SPATIAL_FAR_Q = 0.75
LINEAGE_NEAR_Q = 0.25
LINEAGE_FAR_Q = 0.75
MIN_ROOT_BRANCH_SIZE = 5
MIN_GROUP_SIZE = 40
TUMOR_ORDER = ["Tumor-1", "Tumor-2", "Tumor-3"]

# 2. Find training directory
def find_training_dir():
    if TRAIN_DIR is not None:
        train_dir = Path(TRAIN_DIR)
        if not train_dir.is_dir(): raise FileNotFoundError(f"Training directory not found: {train_dir}")
        return train_dir
    for directory in TRAIN_DIR_CANDIDATES:
        if (directory / "final_latent.txt").is_file():
            print(f"Found training directory: {directory}")
            return directory
    raise FileNotFoundError("Cannot locate final_latent.txt.\nPlease specify TRAIN_DIR at the beginning of this script.")

# 3. Load AnnData, lineage distances and embeddings
def load_inputs():
    print("\nLoading prepared data...")
    adata_file = INPUT_DIR / "Puck1_Layer1_lineage_spatial.h5ad"
    lineage_file = INPUT_DIR / "lineage_distance.npy"
    id_file = INPUT_DIR / "cell_ids.csv"
    for filename in [adata_file, lineage_file, id_file]:
        if not filename.is_file(): raise FileNotFoundError(f"Missing input file: {filename}")
    adata = ad.read_h5ad(adata_file)
    print(f"AnnData: {adata.n_obs} cells, {adata.n_vars} genes")
    full_lineage_distance = np.load(lineage_file, mmap_mode="r")
    id_table = pd.read_csv(id_file).sort_values("lineage_index")
    required_id_columns = {"lineage_index", "cell_id"}
    if not required_id_columns.issubset(id_table.columns): raise ValueError("cell_ids.csv must contain lineage_index and cell_id.")
    if id_table["cell_id"].astype(str).duplicated().any(): raise ValueError("Duplicated cell IDs in cell_ids.csv.")
    ids = id_table["cell_id"].to_numpy(dtype=str)
    if not np.array_equal(ids, adata.obs_names.to_numpy(dtype=str)): raise ValueError("Cell IDs in AnnData and cell_ids.csv are not aligned.")
    global_indices = adata.obs["lineage_index"].to_numpy(dtype=int)
    if not np.array_equal(global_indices, id_table["lineage_index"].to_numpy(dtype=int)): raise ValueError("lineage_index does not match cell_ids.csv.")
    if full_lineage_distance.shape != (adata.n_obs, adata.n_obs): raise ValueError(f"Unexpected lineage distance matrix shape: {full_lineage_distance.shape}")
    xy = np.asarray(adata.obsm["spatial"], dtype=float)
    if xy.shape != (adata.n_obs, 2): raise ValueError(f"Invalid spatial coordinate shape: {xy.shape}")
    if not np.isfinite(xy).all(): raise ValueError("Spatial coordinates contain NaN or Inf.")
    train_dir = find_training_dir()
    latents = {}
    print("\nLoading DeepTracing embeddings...")
    for method, filename in LATENT_FILES.items():
        filepath = train_dir / filename
        if not filepath.is_file(): raise FileNotFoundError(f"Missing embedding: {filepath}")
        z = np.loadtxt(filepath, delimiter=",")
        if z.ndim == 1:
            if len(z) == adata.n_obs: z = z.reshape(-1, 1)
            else: raise ValueError(f"Unexpected shape for {method}: {z.shape}")
        if z.ndim != 2: raise ValueError(f"{method} must be a 2D matrix.")
        if z.shape[0] != adata.n_obs: raise ValueError(f"{method} contains {z.shape[0]} cells, but AnnData contains {adata.n_obs} cells.")
        if not np.isfinite(z).all(): raise ValueError(f"{method} contains NaN or Inf.")
        latents[method] = z
        print(f"{method}: {z.shape}")
    return adata, full_lineage_distance, global_indices, xy, latents

# 4. Select spatial-lineage discordant pairs
def get_pair_masks(d_space, d_lineage, cell_types):
    n = d_space.shape[0]
    upper = np.triu_indices(n, k=1)
    ds = d_space[upper]
    dl = d_lineage[upper]
    spatial_near_cutoff = np.quantile(ds, SPATIAL_NEAR_Q)
    spatial_far_cutoff = np.quantile(ds, SPATIAL_FAR_Q)
    lineage_near_cutoff = np.quantile(dl, LINEAGE_NEAR_Q)
    lineage_far_cutoff = np.quantile(dl, LINEAGE_FAR_Q)
    if spatial_near_cutoff >= spatial_far_cutoff: raise ValueError("Spatial near/far thresholds overlap.")
    if lineage_near_cutoff >= lineage_far_cutoff: raise ValueError("Lineage near/far thresholds overlap.")
    pair_masks = {"NN": ((ds <= spatial_near_cutoff) & (dl <= lineage_near_cutoff)), "A": ((ds <= spatial_near_cutoff) & (dl >= lineage_far_cutoff)), "B": ((ds >= spatial_far_cutoff) & (dl <= lineage_near_cutoff))}
    same_cell_type = cell_types[upper[0]] == cell_types[upper[1]]
    return pair_masks, same_cell_type, upper

# 5. Calculate embedding distances for one tumor
def analyze_one_tumor(tumor_name, indices, global_indices, xy, cell_types, full_lineage_distance, latents):
    n = len(indices)
    print(f"\nAnalyzing {tumor_name}: n={n}")
    d_space = cdist(xy[indices], xy[indices], metric="euclidean")
    tree_indices = global_indices[indices]
    d_lineage = np.asarray(full_lineage_distance[np.ix_(tree_indices, tree_indices)], dtype=float)
    if not np.isfinite(d_lineage).all(): raise ValueError(f"Invalid lineage distances in {tumor_name}.")
    local_cell_types = cell_types[indices]
    pair_masks, same_cell_type, upper = get_pair_masks(d_space, d_lineage, local_cell_types)
    nn_mask = pair_masks["NN"] & same_cell_type
    a_mask = pair_masks["A"] & same_cell_type
    b_mask = pair_masks["B"] & same_cell_type
    n_nn, n_a, n_b = int(nn_mask.sum()), int(a_mask.sum()), int(b_mask.sum())
    print(f"Same-cell-type pairs: NN={n_nn:,}, A={n_a:,}, B={n_b:,}")
    if min(n_nn, n_a, n_b) == 0:
        print(f"Skipping {tumor_name}: at least one pair category is empty.")
        return []
    records = []
    for method in METHOD_ORDER:
        z = latents[method][indices]
        d_embedding = pdist(z, metric="euclidean")
        median_nn = float(np.median(d_embedding[nn_mask]))
        if not np.isfinite(median_nn) or median_nn <= 0:
            print(f"Warning: invalid NN median for {tumor_name} / {method}.")
            continue
        median_a = float(np.median(d_embedding[a_mask]))
        median_b = float(np.median(d_embedding[b_mask]))
        a_over_nn, b_over_nn = median_a / median_nn, median_b / median_nn
        records.append({"tumor_id": tumor_name, "embedding": method, "median_NN": median_nn, "median_A": median_a, "median_B": median_b, "n_NN_pairs": n_nn, "n_A_pairs": n_a, "n_B_pairs": n_b, "A_over_NN": a_over_nn, "B_over_NN": b_over_nn, "joint_min_contrast": min(a_over_nn, b_over_nn)})
        print(f"  {method}: A/NN={a_over_nn:.3f}, B/NN={b_over_nn:.3f}")
    return records

# 6. Analyze all tumors
def analyze_all_tumors(adata, full_lineage_distance, global_indices, xy, latents):
    obs = adata.obs
    tumor_labels = obs["tumor_id"].astype(str).to_numpy(dtype=str)
    cell_types = obs["cell_type"].astype(str).to_numpy()
    root_branches = obs["root_branch"].astype(str)
    branch_sizes = root_branches.map(root_branches.value_counts()).to_numpy(dtype=int)
    valid = np.char.startswith(tumor_labels, "Tumor") & (branch_sizes >= MIN_ROOT_BRANCH_SIZE)
    print("\nEligible tumor cells:")
    for tumor_name in TUMOR_ORDER:
        count = int(np.sum(valid & (tumor_labels == tumor_name)))
        print(f"{tumor_name}: {count}")
    all_records = []
    for tumor_name in TUMOR_ORDER:
        indices = np.flatnonzero(valid & (tumor_labels == tumor_name))
        if len(indices) < MIN_GROUP_SIZE:
            print(f"\nSkipping {tumor_name}: only {len(indices)} eligible cells.")
            continue
        records = analyze_one_tumor(tumor_name, indices, global_indices, xy, cell_types, full_lineage_distance, latents)
        all_records.extend(records)
    if not all_records: raise RuntimeError("No valid embedding comparison results.")
    return pd.DataFrame(all_records)

# 7. Plot the final figure
def plot_embedding_conflict_balance(scores, output_file):
    output_file = Path(output_file)
    available_tumors = [tumor for tumor in TUMOR_ORDER if tumor in scores["tumor_id"].unique()]
    fig, axes = plt.subplots(1, len(available_tumors), figsize=(11.5, 4.8), squeeze=False)
    axes = axes.ravel()
    x = [0, 1]
    x_labels = ["Space near\nLineage far", "Lineage near\nSpace far"]
    for ax, tumor_name in zip(axes, available_tumors):
        sub = scores[scores["tumor_id"] == tumor_name]
        for method in METHOD_ORDER:
            record = sub[sub["embedding"] == method]
            if record.empty: continue
            row = record.iloc[0]
            y = [row["A_over_NN"], row["B_over_NN"]]
            color = METHOD_COLORS[METHOD_LABELS[method].replace("-", "_")]
            ax.plot(x, y, marker="o", markersize=6, linewidth=2.2, color=color, label=METHOD_LABELS[method])
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=12)
        ax.set_ylabel("Relative median\nembedding distance", fontsize=13)
        ax.set_title(f"{tumor_name.replace('-', '')}: same cell-type pairs", fontsize=16, pad=10)
        ax.tick_params(axis="both", labelsize=11)
        ax.set_xlim(-0.05, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.text(0.015, 0.97, "C", fontsize=23, fontweight="bold", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, fontsize=12, bbox_to_anchor=(0.5, 0.015))
    plt.tight_layout(rect=[0.02, 0.13, 1.0, 0.94])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"\nFigure saved: {output_file}")

# 8. Main function
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adata, full_lineage_distance, global_indices, xy, latents = load_inputs()
    scores = analyze_all_tumors(adata, full_lineage_distance, global_indices, xy, latents)
    csv_file = OUT_DIR / "embedding_conflict_balance.csv"
    scores.to_csv(csv_file, index=False)
    print(f"\nNumerical results saved: {csv_file}")
    pdf_file = OUT_DIR / "embedding_conflict_balance.pdf"
    plot_embedding_conflict_balance(scores, pdf_file)
    print("\nAll analyses completed.")

# 9. Run
if __name__ == "__main__":
    main()