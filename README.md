# DeepTracing: Lineage-aware generative representation learning for single-cell lineage tracing data

`DeepTracing` is a PyTorch-based deep generative framework for integrating single-cell RNA sequencing (scRNA-seq) and lineage-tracing information. Built on a variational autoencoder (VAE), DeepTracing uses distance-informed Gaussian-process (GP) priors to model lineage-associated variation and can incorporate additional temporal or spatial measurements. The framework learns representations of transcriptional and lineage-associated variation and reconstructs gene expression through a probabilistic decoder.

---


## Introduction

![DeepTracing framework](figs/DeepTracing.png)

**Overview of DeepTracing.**  
**(A)** Overall framework integrating gene expression with lineage-derived distances and optional temporal or spatial measurements through a probabilistic generative model.  
**(B)** Basic model configuration. Intrinsic variables (IV) follow a standard Gaussian prior, whereas the encoder means and variances for lineage variables (LV) parameterize Gaussian factors that are combined with a sparse Gaussian-process prior using a lineage-distance kernel. The combined latent variables are sampled from the resulting distributions and used to reconstruct gene expression.  
**(C)** Downstream applications, including unified representation learning, characterization of metastatic organization, gene expression analysis, temporal gene discovery, and spatial–lineage discordance analysis. The organ schematics in the Metastatic Organization panel are sourced from the Generic Diagramming Platform (GDP) (Jiang et al., 2025).

**Figure reference:** Jiang, S., Li, H., Zhang, L., et al. (2025). Generic Diagramming Platform (GDP): a comprehensive database of high-quality biomedical graphics. *Nucleic Acids Research*, **53**(D1), D1670–D1676.

---

## Documentation and Tutorials

Documentation and tutorials are available at https://deeptracing.readthedocs.io/en/latest/, with more tutorials coming soon.


## Installation and Usage

**1. Clone this repository**

```bash
git clone https://github.com/Yuhong-Wen/DeepTracing.git
cd DeepTracing
```

The repository includes source code in `src/`, a runnable example in `example/`, and dataset-specific analyses in `experiments/`.

**2. Create the Conda environment**

An `environment.yml` file is provided in the repository root. Create the environment with:

```bash
conda env create -f environment.yml
```

**3. Activate the environment**

```bash
conda activate DeepTracing
```

**4. Run the example**

The `example/` directory provides an example of running DeepTracing on simulated lineage-tracing data:

```bash
cd example
python run_DeepTracing_TedSim.py
```

---

## Experiments

The `experiments/` directory contains dataset-specific implementations and analyses:

| Directory | Description |
| --- | --- |
| [`experiments/TedSim/`](experiments/TedSim/) | Representation learning and evaluation on simulated lineage-tracing data. |
| [`experiments/Tumor/`](experiments/Tumor/) | Analysis of tumor lineage-tracing datasets. |
| [`experiments/eTracer/`](experiments/eTracer/) | Temporal analysis of tumor evolution and immune evasion using lineage-tracing and scRNA-seq data. |
| [`experiments/KPspatial/`](experiments/KPspatial/) | Integration and analysis of spatial measurements with lineage-tracing and transcriptional data. |

Each directory contains code for the corresponding dataset and analysis. Please refer to the scripts in each directory for dataset-specific processing and execution steps.