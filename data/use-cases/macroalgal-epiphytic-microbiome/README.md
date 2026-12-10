# Macroalgal epiphytic microbiome use case

## Histories

Input: [Macroalgal epiphytic microbiome | Input](https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-input), tag `fairymags-input-macroalgal-epiphytic-microbiome`. It holds
  the paired reads of PRJNA915238 (3 samples). The reads come from
  https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-prjna915238.

Single-sample binning (`single/`):
* Quality control of raw data: [Macroalgal Epiphytic Microbiome | Shared | Short-read QC and trimming v0.6](https://usegalaxy.eu/u/paulzierep/h/fairymags-iwc-20261021-macroalgal-epiphytic-macroalgal-epiphytic-quality-control-short-read-quality-control-and-trimming-v0-6)
* Host and contaminant read removal: [Macroalgal Epiphytic Microbiome | Shared | Host removal v0.6](https://usegalaxy.eu/u/paulzierep/h/fairymags-iwc-20261021-macroalgal-epiphytic-macroalgal-epiphytic-contamination-removal-host-or-contamination-removal-on-short-reads-v0-6)
* MAGs building and quality control: [Macroalgal Epiphytic Microbiome | Single | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-single-mags-generation-v1-0)
* Taxonomy classification: [Macroalgal Epiphytic Microbiome | Single | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-single-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Macroalgal Epiphytic Microbiome | Single | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-single-mag-genome-annotation-v0-7-1)
* Functional annotation: [Macroalgal Epiphytic Microbiome | Single | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-single-functional-annotation-v0-5)

## Changes needed to finish the workflows

* Functional annotation: 57 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation; 4 text-processing (awk) jobs hit an object-store fault on usegalaxy.eu and could not be rerun either.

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

Import the input history into your account: open https://usegalaxy.eu/u/paulzierep/h/macroalgal-epiphytic-microbiome-input and click
"Import this history". Then

```bash
# find the workflows and the inputs and check them, run nothing
python3 bin/run_workflows.py data/use-cases/macroalgal-epiphytic-microbiome/workflow.yaml --dry-run

# run all 6 steps
python3 bin/run_workflows.py data/use-cases/macroalgal-epiphytic-microbiome/workflow.yaml
```

The runner finds the input history by its tag `fairymags-input-macroalgal-epiphytic-microbiome` and each input in it by a
tag equal to the input's name (e.g. `raw_reads`). It fetches the IWC workflows (from
Dockstore, by name and version), imports them into your account, and runs the steps in order,
each into a new history tagged with `history_tag` (set under `execution` in `workflow.yaml`,
`fairymags-reproduction` by default), `use-case-macroalgal-epiphytic-microbiome` and the step name. Each
step waits for the previous one; the MAGs and annotation steps take days. With the job cache
on, starting it again after an interruption reuses the jobs that already finished.

Assembly and binning are not fully deterministic, so a rerun gives very similar, not
identical, MAGs. On another Galaxy server, the reference databases named in the parameters
must be installed there.

### 2. Download the tables

Move the current tables and plots into the archive, then download the tables of your run
into their place:

```bash
A=archive/use-cases/$(date +%F)-before-reproduction/macroalgal-epiphytic-microbiome
mkdir -p $A/tables
mv data/use-cases/macroalgal-epiphytic-microbiome/single $A/tables/
mv results/use-cases/macroalgal-epiphytic-microbiome $A/plots

python3 bin/download_datasets.py data/use-cases/macroalgal-epiphytic-microbiome/workflow.yaml
```

This finds the history of each step by its tags and saves the tables listed under `tables` in
`workflow.yaml` into `single/`, each with a `.provenance.json` naming the history and
dataset it came from. `--dry-run` shows what would be saved. The published tables were
downloaded the same way from the published histories (`--tag fairymags-publication`, which
works only in the account that owns them). `metadata.tsv` (the sample table the plots use) is not a download and stays.

### 3. Make the plots

```bash
bin/make_use_case_plots.sh macroalgal-epiphytic-microbiome/single
```

The plots go to `results/use-cases/macroalgal-epiphytic-microbiome/`; `git diff --stat` then shows what changed
compared with the published results.

### 4. Explore the MAGs

```bash
jupyter nbconvert --to notebook --execute --inplace bin/explore-macroalgal-epiphytic-microbiome-use-case.ipynb
```

`bin/explore-macroalgal-epiphytic-microbiome-use-case.ipynb` summarises the MAGs: quality classes (MIMAG), taxonomy, abundance and
annotation of the species-level clusters. It analyses the `single` setup. It reads the tables of step 2 and
writes `reps.tsv` (one row per species-level cluster) to `results/use-cases/macroalgal-epiphytic-microbiome/<setup>/`.
