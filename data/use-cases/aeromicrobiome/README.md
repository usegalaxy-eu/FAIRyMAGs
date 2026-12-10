# Aeromicrobiome use case

## Histories

Input: [Aeromicrobiome | Input](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-input), tag `fairymags-input-aeromicrobiome`. It holds
  the paired reads of PRJEB54740, filtered to raw DNA reads (14 samples). The reads come
  from https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-prjeb54740.

Shared preprocessing:
* Quality control of raw data: [Aeromicrobiome | Shared | Short-read QC and trimming v0.6](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-shared-short-read-qc-and-trimming-v0-6)
* Host and contaminant read removal: [Aeromicrobiome | Shared | Host removal v0.6](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-shared-host-removal-v0-6)

MEGAHIT assembly (`megahit/`):
* MAGs building and quality control: [Aeromicrobiome | MEGAHIT | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-megahit-mags-generation-v1-0-1-1-2-1-1-1)
* Taxonomy classification: [Aeromicrobiome | MEGAHIT | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-megahit-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Aeromicrobiome | MEGAHIT | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-megahit-mag-genome-annotation-v0-7-1)
* Functional annotation: [Aeromicrobiome | MEGAHIT | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-megahit-functional-annotation-v0-5)

metaSPAdes assembly (`metaspades/`):
* Sample exclusion (ERR9966622): [Aeromicrobiome | metaSPAdes | Sample exclusion (ERR9966622) v1](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-metaspades-sample-exclusion-err9966622-v1)
* MAGs building and quality control: [Aeromicrobiome | metaSPAdes | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-metaspades-mags-generation-v1-0-1-1-2-1)
* Taxonomy classification: [Aeromicrobiome | metaSPAdes | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-metaspades-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Aeromicrobiome | metaSPAdes | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-metaspades-mag-genome-annotation-v0-7-1-1-1-1-1-1-1)
* Functional annotation: [Aeromicrobiome | metaSPAdes | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-metaspades-functional-annotation-v0-5-1-1-1-1-1-1-1)

## Changes needed to finish the workflows

* Input: the raw-read collection was filtered to the raw DNA reads only (from the original setup).
* metaSPAdes: sample ERR9966622 was excluded before assembly (leaving 13 samples; history *Sample exclusion (ERR9966622)* above). Assembling it with metaSPAdes needs more memory than the Galaxy compute nodes provide; MEGAHIT uses all 14 samples.
* metaSPAdes genome annotation: bin `ERR9966620_binette_bin1` (34,018 contigs, 63.4 Mb) was removed from the dereplicated bins, because it crashed the Bakta circular plot and IntegronFinder refuses more than 10,000 sequences. The filtered collection *Dereplicated Bins without oversized bin ERR9966620_binette_bin1* is in the metaSPAdes MAGs history; taxonomy and functional annotation still include this bin.
* MEGAHIT functional annotation: 70 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation.
* metaSPAdes functional annotation: 53 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation.

Failed stages were otherwise resubmitted unchanged into a new history (job cache on); only the final histories are listed above.

## Reproduce

`workflow.yaml` holds everything needed: the input history (found by its tag), the IWC
workflows (by name and version), the parameters of every step, the samples and bins removed
above, and the outputs that are saved as tables. Run the commands below from the repository
root in its conda environment (see Requirements in the [main README](../../../README.md)):

```bash
conda activate fairymags
```

### 1. Run the workflows

Import the input history into your account: open https://usegalaxy.eu/u/paulzierep/h/aeromicrobiome-input and click
"Import this history". Then

```bash
# find the workflows and the inputs and check them, run nothing
python3 bin/run_workflows.py data/use-cases/aeromicrobiome/workflow.yaml --dry-run

# run all 11 steps
python3 bin/run_workflows.py data/use-cases/aeromicrobiome/workflow.yaml
```

The runner finds the input history by its tag `fairymags-input-aeromicrobiome` and each input in it by a
tag equal to the input's name (e.g. `raw_reads`). It fetches the IWC workflows (from
Dockstore, by name and version), imports them into your account, and runs the steps in order,
each into a new history tagged with `history_tag` (set under `execution` in `workflow.yaml`,
`fairymags-reproduction` by default), `use-case-aeromicrobiome` and the step name. Each
step waits for the previous one; the MAGs and annotation steps take days. With the job cache
on, starting it again after an interruption reuses the jobs that already finished.

Assembly and binning are not fully deterministic, so a rerun gives very similar, not
identical, MAGs. On another Galaxy server, the reference databases named in the parameters
must be installed there.

### 2. Download the tables

Move the current tables and plots into the archive, then download the tables of your run
into their place:

```bash
A=archive/use-cases/$(date +%F)-before-reproduction/aeromicrobiome
mkdir -p $A/tables
mv data/use-cases/aeromicrobiome/megahit data/use-cases/aeromicrobiome/metaspades $A/tables/
mv results/use-cases/aeromicrobiome $A/plots

python3 bin/download_datasets.py data/use-cases/aeromicrobiome/workflow.yaml
```

This finds the history of each step by its tags and saves the tables listed under `tables` in
`workflow.yaml` into `megahit/`, `metaspades/`, each with a `.provenance.json` naming the history and
dataset it came from. `--dry-run` shows what would be saved. The published tables were
downloaded the same way from the published histories (`--tag fairymags-publication`, which
works only in the account that owns them). `metadata.tsv` (the sample table the plots use) is not a download and stays.

### 3. Make the plots

```bash
bin/make_use_case_plots.sh aeromicrobiome/megahit aeromicrobiome/metaspades
python3 bin/plot_single_vs_multi_coverage.py --data-dir data/use-cases/aeromicrobiome \
    --setups megahit metaspades --labels MEGAHIT metaSPAdes \
    --out results/use-cases/aeromicrobiome/megahit_vs_metaspades \
    --title "Aeromicrobiome (14 samples) · IWC MAGs generation v1.0 · MEGAHIT vs metaSPAdes assembly"
```

The plots go to `results/use-cases/aeromicrobiome/`; `git diff --stat` then shows what changed
compared with the published results.

### 4. Explore the MAGs

```bash
jupyter nbconvert --to notebook --execute --inplace bin/explore-aeromicrobiome-use-case.ipynb
```

`bin/explore-aeromicrobiome-use-case.ipynb` summarises the MAGs: quality classes (MIMAG), taxonomy, abundance and
annotation of the species-level clusters. The notebook analyses one setup at a time: set `setup` in its first code cell to `megahit` (the default, whose run is saved in the notebook) or `metaspades`. It reads the tables of step 2 and
writes `reps.tsv` (one row per species-level cluster) to `results/use-cases/aeromicrobiome/<setup>/`.
