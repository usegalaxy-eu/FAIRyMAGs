# Scripts and notebooks

The scripts and notebooks that reproduce the use cases and the benchmark of the manuscript.
Run them from the repository root, in the `fairymags` conda env (see
[Requirements](../README.md) in the main README).

## Reproduce the use cases

Each use case has a README with its Galaxy histories and every step to reproduce it: run the
workflows on Galaxy, download the tables, draw the plots and run its notebook.

- [Macroalgal epiphytic microbiome](../data/use-cases/macroalgal-epiphytic-microbiome/README.md)
- [Bee gut microbiome](../data/use-cases/bee-gut-microbiome/README.md)
- [Termite head microbiome](../data/use-cases/termite-head-microbiome/README.md)
- [Aeromicrobiome](../data/use-cases/aeromicrobiome/README.md)

Once all four are done, compare them:

```bash
jupyter nbconvert --to notebook --execute --inplace bin/compare_use-cases.ipynb
```

## Reproduce the benchmark

The benchmark compares the MAGs of several workflows on the CAMI II plant-associated short
reads. Its tables in `data/benchmark/` come from the
[dRep benchmark history](https://usegalaxy.eu/u/paulzierep/h/drep-fairymags-benchmark-results-v8-checkm2-filtered-iwc-mags-1-0-1)
on usegalaxy.eu:
`cdb_clusters_95.tsv` and `cdb_clusters_90.tsv` are the dRep clusters at 95% and 90% ANI, and
`checkm2.tsv` is the CheckM2 report of all genomes. `cami_reference_depth.tsv` is computed from
the CAMI simulation setup with `cami_reference_depth.py` (see below). Then:

```bash
jupyter nbconvert --to notebook --execute --inplace bin/pipeline-benchmark.ipynb
```

The figures go to `results/benchmark/`.

## Script reference

### `run_workflows.py`

Runs every step of a use case on Galaxy from `data/use-cases/<use case>/workflow.yaml`, each
step into a new history. It tags each history with `execution.history_tag` of
`workflow.yaml`, `use-case-<use case>` and the step name. It and `download_datasets.py` take
`--dry-run` and read the Galaxy API key from the line `GALAXY_API=<key>` in the `.env` file
at the repository root.

### `download_datasets.py`

Downloads the tables of a use case from the Galaxy histories of its steps, found by
tags, into `data/use-cases/<use case>/<setup>/` (or `--out`), each with a
`.provenance.json`.

| | |
|---|---|
| Input | `../data/use-cases/{use-case}/workflow.yaml` |
| Output | `../data/use-cases/{use-case}/{setup}/*.tsv` |

It finds the history of every step by its tags: `execution.history_tag` of `workflow.yaml`
(`fairymags-reproduction` unless you change it, or `--tag`, e.g. `--tag fairymags-publication`
for the published histories), `use-case-<use case>` and the step name. In each history it
picks every table listed under `tables` in `workflow.yaml` by the Galaxy tag the workflow puts
on that output. When several outputs carry the same tag:

- `name:` keeps those whose name contains that text,
- `concat: true` prefers a collection and concatenates its elements, keeping the
  header once,
- `pick: last` keeps the one with the highest history number (CheckM2 runs on the
  pooled bins and later, under the same name, on the dereplicated MAGs).

Existing files are kept unless `--overwrite` is given. A collection that still has
pending elements is skipped, so an unfinished run never writes a half-filled table;
with `--allow-error` a collection with failed elements is written without them.

### `make_use_case_plots.sh`

Draws the use-case plots with [mags-visualization](https://github.com/usegalaxy-eu/MAGs-visualization)
from the downloaded tables into `results/use-cases/<use case>/<setup>/`.

### `plot_single_vs_multi_coverage.py`

Compares two setups of one use case (default: bee gut, single- vs multi-coverage binning):
high- and medium-quality MAGs, their completeness and contamination, and the GTDB genera and
species each setup recovers. Writes `<out>.png` and `<out>.svg`; see `--help` for the options.

### `explore-<use case>-use-case.ipynb`

One notebook per use case. It runs the same analysis for every setup of the use case, one
after the other, each under its own heading: quality classes (MIMAG), taxonomy, relative
abundance and annotation of the species-level clusters. The bee gut notebook also draws PCA
plots and compares the MAGs with the expert evaluation of the original study.

| | |
|---|---|
| Input | `data/use-cases/<use case>/<setup>/` (tables), `data/use-cases/<use case>/metadata.tsv`; bee gut also `expert_evaluation.xlsx` |
| Output | `results/use-cases/<use case>/<setup>/reps.tsv`; bee gut also the PCA figures |

#### Columns of `reps.tsv`

`reps.tsv` has one row per species-level cluster (its representative MAG) and roughly 350 columns from several annotation sources.

| Category | Typical columns |
|----------|-----------------|
| Base | MAG, Domain, Phylum, Class, Order, Family, Genus, Species, Cluster members, Completeness, Contamination |
| QUAST | `# N's per 100 kbp`, `# contigs`, `# contigs (>= 1000 bp)`, `GC (%)`, `L50`, `L90`, `Largest contig`, `N50`, `N90`, `Total length`, `auN` |
| Bakta | `bakta_CDSs`, `bakta_CRISPR arrays`, `bakta_hypotheticals`, `bakta_ncRNA regions`, `bakta_rRNAs`, `bakta_sig_peptides`, `bakta_tmRNAs`, `bakta_tRNAs` |
| CheckM v1 | `Strain heterogeneity`, `# markers`, `# marker sets` |
| CoverM | mean coverage across samples |
| KEGG | one column per pathway completion value, prefixed with `kegg_` |

### `compare_use-cases.ipynb`

Compares all use cases and setups: MAG quality distributions (completeness and contamination)
as stacked bar plots, and summary tables (MAGs, species-level clusters at 95% ANI, CheckM2
quality, GTDB phyla and the 30 most frequent taxa).

| | |
|---|---|
| Input | `data/use-cases/<use case>/<setup>/`: `checkm2.tsv`, `drep.tsv`, `gtdb.tsv`, for every setup of every use case |
| Output | `results/use-cases/summary.tsv`, `results/use-cases/taxa_phyla.tsv`, `results/use-cases/combined_bar_plot.{png,svg}` |

### `pipeline-benchmark.ipynb`

Compares MAG recovery across workflows on CAMI II plant: completeness and contamination,
species-level overlap (heatmap and UpSet plot), and how many true genomes any workflow found
by their sequencing depth.

| | |
|---|---|
| Input | `data/benchmark/`: `cdb_clusters_95.tsv`, `checkm2.tsv`, `cami_reference_depth.tsv` |
| Output | `results/benchmark/benchmark_figure.{png,svg}` (manuscript figure), `benchmark_figure_hq90.*`, `benchmark_figure_c75_cont5.*`, `heatmap_mags_benchmark.*`, `upset_mags_benchmark.*`, `mags_grouped_bar_with_values.*` |

### `cami_reference_depth.py`

Expected sequencing depth of every CAMI II plant reference genome per sample, from the CAMI
simulation setup (`rhimgCAMI2_setup.tar.gz` on
[frl.publisso.de](https://frl.publisso.de/data/frl:6425521/plant_associated/short_read/)):

```bash
python3 bin/cami_reference_depth.py <simulation_short_read dir> \
    data/benchmark/checkm2.tsv data/benchmark/cami_reference_depth.tsv
```

### `helpers.py`

Functions shared by the notebooks:
- data loading (`load_dfs`, `resolve_uc_path`)
- quality summaries (`compute_print_stats`, `explore_species_level_clusters_all`)
- taxonomy summaries (`compute_taxo_classification_summary`, `get_all_taxo_levels`)
- relative abundance summaries (`get_relative_abund_taxo_levels`)
- functional summaries (`get_bakta_annot_df`, `get_kegg_path_df`)

#### Import pattern used in notebooks

```python
from pathlib import Path
import sys

sys.path.insert(0, str((Path.cwd() / "bin").resolve()))
sys.path.insert(0, str(Path.cwd().resolve()))

from helpers import ...
```
