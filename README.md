# FAIRyMAGs

**A FAIR Galaxy Metagenome-Assembled Genomes (MAGs) Workflow**

![FAIRyMAGs Overview](docs/img/fairymags_overview_v2.png)

## Introduction

This repository provides a step-by-step guide for generating high-quality metagenome-assembled genomes (MAGs) using Galaxy.

The workflows can be executed on any major Galaxy server, including usegalaxy.eu, usegalaxy.org, usegalaxy.org.au, and usegalaxy.fr. Simply import the workflows from their IWC page and run them with your own data. The default parameters provide a good starting point and have been shown to recover high-quality MAGs across diverse metagenomic datasets, with performance comparable to leading approaches in the CAMI benchmark. Nevertheless, we recommend carefully reviewing the results of the quality control and host decontamination steps before proceeding to subsequent workflows to ensure that trimming and filtering parameters are appropriate for your dataset.

The workflows take paired-end short-read metagenomes and can add Nanopore and/or PacBio long reads (used by metaSPAdes for hybrid assembly). The short-read path is the most thoroughly validated; long-read support is available in MAGs generation 1.0 but has not yet been evaluated as extensively.

The suite is modular. After quality control and host removal, one **MAGs generation** workflow does the sample grouping, assembly, binning, bin refinement, dereplication and quality assessment; its embedded assembly and binning workflows are also available on their own. The dereplicated MAGs are then annotated by three independent workflows (taxonomy, genome annotation and functional annotation) that can run in parallel.

This repository also includes the scripts and step-by-step instructions required to reproduce all analyses presented in the accompanying manuscript:

* [Benchmark](bin/README.md#reproduce-the-benchmark): comparison of different MAGs workflows on the CAMI II plant dataset
* [Use cases](bin/README.md#reproduce-the-use-cases): the 4 investigated real-world datasets

The workflows were developed by the [FAIRyMAGs project](https://elixir-europe.org/how-we-work/scientific-programme/science/bfsp/fairymags) under the [ELIXIR Scientific Programme 2024–28](https://elixir-europe.org/how-we-work/scientific-programme).

### Related Project: MetaSPAdes Memory Prediction

We developed a machine learning framework to predict memory requirements for MetaSPAdes assembly jobs based on k-mer statistics, biome metadata, and input file size. This work reduces retry-driven failures and wasted compute resources in production metagenomics workflows. The preprint is available at [doi:10.64898/2026.05.12.724571](https://doi.org/10.64898/2026.05.12.724571) and the code at [usegalaxy-eu/metaspades-memory-prediction](https://github.com/usegalaxy-eu/metaspades-memory-prediction).

---

## Project Members

* Paul Zierep (Project lead) - University of Freiburg, ELIXIR Germany
* Bérénice Batut (Project lead) - LMGE, Université Clermont Auvergne / IFB, ELIXIR France
* Martin Beracochea - EMBL-EBI, EMBL-EBI
* Santiago Sanchez Fragoso - EMBL-EBI, EMBL-EBI
* Giuseppe Defazio - University of Bari Aldo Moro, ELIXIR Italy
* Bruno Fosso - University of Bari Aldo Moro, ELIXIR Italy

## Step-by-step MAGs Generation Guideline

### Input

* Paired short reads (e.g., [Zenodo dataset](https://zenodo.org/records/15089018))
* Optional: long reads (Nanopore and/or PacBio) of the same samples, one dataset per sample, named like the short-read samples. MAGs generation passes them to metaSPAdes for hybrid assembly; MEGAHIT ignores them.
  * Test data: the IWC MAGs test set ([Zenodo 19235149](https://zenodo.org/records/19235149)) has a small mock gut sample with both paired short reads (`test_minigut_R1/R2.fastq.gz`) and Nanopore reads (`minigut_reads.fastq.gz`).

---

### Main Workflows and Tools

1. **Upload your data to Galaxy**

   * [Galaxy data upload guide](https://training.galaxyproject.org/training-material/faqs/galaxy/#data%20upload)
   * *Note:* Only [usegalaxy.eu](https://usegalaxy.eu) currently supports all tools and databases.
   * Optionally, use dedicated fetch tools for published data: [SRA fastq_dump](https://usegalaxy.eu/root?tool_id=toolshed.g2.bx.psu.edu/repos/iuc/sra_tools/fastq_dump/3.1.1+galaxy1)

2. **Group your data**

   * Create a [paired collection](https://training.galaxyproject.org/training-material/faqs/galaxy/collections_build_list_paired.html) of the short reads
   * Optional: create a [list collection](https://training.galaxyproject.org/training-material/faqs/galaxy/collections_build_list.html) of the long reads, one per platform (Nanopore, PacBio), with the same sample names as the short reads

3. **Run quality control (QC) workflow**

   * Short reads: [Short-read quality control and trimming](https://iwc.galaxyproject.org/workflow/short-read-qc-trimming-main/)
   * Optional, Nanopore reads: [Nanopore Preprocessing](https://iwc.galaxyproject.org/workflow/nanopore-pre-processing-main/): Porechop and fastp trimming, NanoPlot/FastQC/MultiQC reports, and host removal (minimap2 against the chosen host genome plus Kraken2 with the Kalamari database). Use its `collection_of_preprocessed_samples` output. There is no IWC QC workflow for PacBio reads yet.

4. **Optional: Remove host contamination**

   * Short reads: [Host or contamination removal on short reads](https://iwc.galaxyproject.org/workflow/host-contamination-removal-short-reads-main/)
   * Long reads: [Host or contamination removal on long reads](https://iwc.galaxyproject.org/workflow/host-contamination-removal-long-reads-main/) (minimap2 against any host or contaminant genome, unmapped reads kept). Nanopore Preprocessing already removes the host; use this workflow for PacBio reads or for a reference it does not offer.

5. **Run the MAGs generation workflow**

   * [MAGs generation workflow](https://iwc.galaxyproject.org/workflow/mags-building-main/) (release 1.0), with the trimmed, host-free reads as input: the short reads, plus the long reads as `Trimmed nanopore reads` and/or `Trimmed PacBio reads` if you have them. Main choices:
     * **Sample grouping**: assemble and bin every sample on its own (default), merge the samples of each group defined in a metadata table (grouped/co-assembly), or both.
     * **Assembler**: MEGAHIT (default), metaSPAdes (also uses long reads) or your own assemblies.
     * **Binning strategy**: single-coverage (each assembly binned with its own reads, default), multi-coverage (coverage from all samples) or both.
     * **Binners and refinement**: COMEBin, SemiBin2, CONCOCT, MetaBAT2 and MaxBin2, each optional; bins refined with Binette (default), DAS Tool or both.
   * Output: dereplicated MAGs (`Dereplicated Bins`) with CheckM2, CheckM, QUAST, CoverM abundance and a MultiQC report.

6. **Annotate the MAGs** (on `Dereplicated Bins`; the three workflows are independent and can run in parallel)

   * [MAGs taxonomy annotation](https://iwc.galaxyproject.org/workflow/mags-taxonomy-annotation-main/): GTDB-Tk and kMetaShot, with NCBI names and taxIDs.
   * [MAG genome annotation](https://iwc.galaxyproject.org/workflow/mag-genome-annotation-parallel-main/): Bakta, IntegronFinder, PlasmidFinder and ISEScan.
   * [Functional annotation of sequences](https://iwc.galaxyproject.org/workflow/functional-annotation-of-sequences-main/): eggNOG-mapper and InterProScan, with KEGG pathway completeness and eggNOG abundance tables.

---

### Potential Downstream Tools or Workflows

#### Further annotation

* [AMR Gene Detection](https://iwc.galaxyproject.org/workflow/amr_gene_detection-main/)

#### Differential Abundance Analysis

* [MaAsLin 2 Differential Analysis](https://usegalaxy.eu/?tool_id=toolshed.g2.bx.psu.edu%2Frepos%2Fiuc%2Fmaaslin2%2Fmaaslin2%2F1.18.0%2Bgalaxy0&version=latest)
* [MaAsLin 3 Differential Analysis](https://usegalaxy.eu/?tool_id=toolshed.g2.bx.psu.edu%2Frepos%2Fiuc%2Fmaaslin3%2Fmaaslin3%2F0.99.16%2Bgalaxy0&version=latest)

---

## Workflow Summary

| Workflow | Release | Description | Link |
|----------|---------|-------------|------|
| **QC & Preprocessing** | | | |
| Short-read quality control and trimming | 0.7 | Quality control, adapter trimming and filtering of paired-end reads | [IWC](https://iwc.galaxyproject.org/workflow/short-read-qc-trimming-main/) |
| Nanopore Preprocessing | 0.4 | Long-read QC and host removal: Porechop, fastp, NanoPlot/FastQC/MultiQC, minimap2 + Kraken2 host filtering | [IWC](https://iwc.galaxyproject.org/workflow/nanopore-pre-processing-main/) |
| Host or contamination removal on short reads | 0.7 | Remove host reads from short-read metagenomes | [IWC](https://iwc.galaxyproject.org/workflow/host-contamination-removal-short-reads-main/) |
| Host or contamination removal on long reads | 0.6 | Remove host reads from long-read metagenomes | [IWC](https://iwc.galaxyproject.org/workflow/host-contamination-removal-long-reads-main/) |
| **MAGs generation** | | | |
| MAGs generation | 1.0 | Sample grouping, assembly, binning (five binners), refinement (Binette/DAS Tool), dereplication, quality and abundance of MAGs | [IWC](https://iwc.galaxyproject.org/workflow/mags-building-main/) |
| ↳ Metagenomic assembly | 1.2 | MEGAHIT or metaSPAdes assembly (embedded in MAGs generation, also standalone) | [IWC](https://iwc.galaxyproject.org/workflow/metagenomic-assembly-main/) |
| ↳ Single-sample binning | 1.2 | Binning with the coverage of each sample's own reads (embedded, also standalone) | [IWC](https://iwc.galaxyproject.org/workflow/single-sample-binning-main/) |
| ↳ Multi-sample binning | 1.2 | Binning with the coverage of all samples (embedded, also standalone) | [IWC](https://iwc.galaxyproject.org/workflow/multi-sample-binning-main/) |
| **Annotation** | | | |
| MAGs taxonomy annotation | 0.6 | GTDB-Tk and kMetaShot taxonomy, with NCBI names and taxIDs | [IWC](https://iwc.galaxyproject.org/workflow/mags-taxonomy-annotation-main/) |
| MAG genome annotation parallel | 0.7 | Bakta, IntegronFinder, PlasmidFinder and ISEScan | [IWC](https://iwc.galaxyproject.org/workflow/mag-genome-annotation-parallel-main/) |
| Functional annotation of sequences | 0.5 | eggNOG-mapper and InterProScan functional annotation | [IWC](https://iwc.galaxyproject.org/workflow/functional-annotation-of-sequences-main/) |
| AMR gene detection | | Antimicrobial resistance gene identification | [IWC](https://iwc.galaxyproject.org/workflow/amr_gene_detection-main/) |
| **Analysis** | | | |
| MaAsLin 2 | | Multivariable associations with linear models | [UseGalaxy.eu](https://usegalaxy.eu/?tool_id=toolshed.g2.bx.psu.edu%2Frepos%2Fiuc%2Fmaaslin2%2Fmaaslin2%2F1.18.0%2Bgalaxy0&version=latest) |
| MaAsLin 3 | | Multivariable associations with linear models (v3) | [UseGalaxy.eu](https://usegalaxy.eu/?tool_id=toolshed.g2.bx.psu.edu%2Frepos%2Fiuc%2Fmaaslin3%2Fmaaslin3%2F0.99.16%2Bgalaxy0&version=latest) |

Releases as on [IWC](https://github.com/galaxyproject/iwc) `main` of 2026-12-10. The read grouping that earlier versions needed as a separate tool is now part of MAGs generation.

---

## Reproduce Analyses

### Requirements

This project uses Python 3 and the packages listed in [`requirements.txt`](requirements.txt).

Install in a conda environment:

1. **Install conda**

   * [Conda installation guide](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html)

2. **Install dependencies**

   ```bash
   conda create -n fairymags -c conda-forge -c bioconda --file requirements.txt -y
   conda activate fairymags
   # mags-visualization 0.2.0, which draws the use-case plots, is not on bioconda yet
   # (bioconda/bioconda-recipes#73166); until then install it from its release:
   pip install --no-deps "git+https://github.com/usegalaxy-eu/MAGs-visualization@v0.2.0"
   ```

3. **Add Galaxy API key**

   Add the API key to `.env` like `GALAXY_API=<key>`

---

### Benchmarking

* Follow the steps in [bin/README.md](bin/README.md#reproduce-the-benchmark)

### Use cases

Four real-world datasets were analysed with short-read quality control and trimming 0.6, host or contamination removal on short reads 0.6, MAGs generation 1.0, MAGs taxonomy annotation 0.6, MAG genome annotation parallel 0.7 and functional annotation of sequences 0.5, in one or two setups each:

| Use case | Setups | Tables | Plots |
|---|---|---|---|
| Macroalgal epiphytic microbiome | single-coverage binning | [`data/use-cases/macroalgal-epiphytic-microbiome/`](data/use-cases/macroalgal-epiphytic-microbiome) | [`results/use-cases/macroalgal-epiphytic-microbiome/`](results/use-cases/macroalgal-epiphytic-microbiome) |
| Bee gut microbiome | single- vs multi-coverage binning | [`data/use-cases/bee-gut-microbiome/`](data/use-cases/bee-gut-microbiome) | [`results/use-cases/bee-gut-microbiome/`](results/use-cases/bee-gut-microbiome) |
| Termite head microbiome | individual assembly vs grouped co-assembly | [`data/use-cases/termite-head-microbiome/`](data/use-cases/termite-head-microbiome) | [`results/use-cases/termite-head-microbiome/`](results/use-cases/termite-head-microbiome) |
| Aeromicrobiome | MEGAHIT vs metaSPAdes assembly | [`data/use-cases/aeromicrobiome/`](data/use-cases/aeromicrobiome) | [`results/use-cases/aeromicrobiome/`](results/use-cases/aeromicrobiome) |

Each setup has its own folder (`<use case>/<setup>/`). Each use case has a README (in its `data/use-cases/` folder) with its Galaxy histories and the steps to reproduce it; the plots are made with [MAGs-visualization](https://github.com/usegalaxy-eu/MAGs-visualization) by [`bin/make_use_case_plots.sh`](bin/make_use_case_plots.sh), and the scripts and notebooks are described in [bin/README.md](bin/README.md). Tables of the earlier runs are kept in [`archive/use-cases/`](archive/use-cases).

---

## Project Deliverables

1. [Workflow available on UseGalaxy Europe and UseGalaxy France servers](https://zenodo.org/records/20490822)
2. [Tutorial hosted on the Galaxy Training Network and visible on ELIXIR's TeSS](https://zenodo.org/records/20491034)
3. [Blogpost summarising the hackathon outcomes](https://zenodo.org/records/20491762)
4. [Prototype and metadata of Galaxy workflow](https://zenodo.org/records/20492418)
5. [Recovered MAGs for selection of three real-world datasets](https://zenodo.org/records/20492676)
6. [Data from MGnify with computational resources used for metagenomics assembly](https://zenodo.org/records/20492964)
7. [Hackathon in Freiburg](https://zenodo.org/records/20493091)
8. [Blog post: Exploring Microbial Dark Matter: Outcomes of the FAIRyMAGs Hackathon](https://galaxyproject.org/news/2025-10-21-fairymags-hackathon-outcome)
9. [FAIRyMAGs Hybrid Hackathon 2025: Event overview and objectives](https://galaxyproject.org/events/2025-10-06-fairy-mags-hackathon)
10. [Training material: Galaxy Training Network: Metagenome-Assembled Genomes (MAGs)](https://galaxyproject.github.io/training-material/learning-pathways/mags.html)
11. [Preprint: Machine learning-based prediction of memory requirements for metagenomics assembly](https://doi.org/10.64898/2026.05.12.724571)

We aim to improve this workflows continuously ! 

![FAIRyMAGs graffiti](docs/img/graffiti.png)