# Bee gut microbiome use case

## Histories

Input: [Bee gut microbiome | Input](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-input), tag `fairymags-input-bee-gut-microbiome`. It holds
  the paired reads of PRJNA977416 (21 samples). The reads come from
  https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-prjna977416.

Shared preprocessing:
* Quality control of raw data: [Bee Gut Microbiome | Shared | Short-read QC and trimming v0.6](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-shared-short-read-qc-and-trimming-v0-6)
* Host and contaminant read removal: [Bee Gut Microbiome | Shared | Host removal v0.6](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-shared-host-removal-v0-6)

Single-coverage binning (`single/`):
* MAGs building and quality control: [Bee Gut Microbiome | Single-coverage | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-single-coverage-mags-generation-v1-0)
* Taxonomy classification: [Bee Gut Microbiome | Single-coverage | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-single-coverage-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Bee Gut Microbiome | Single-coverage | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-single-coverage-mag-genome-annotation-v0-7-1-1-1-2-1-1-1-1)
* Functional annotation: [Bee Gut Microbiome | Single-coverage | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-single-coverage-functional-annotation-v0-5)

Multi-coverage binning (`multi/`):
* MAGs building and quality control: [Bee Gut Microbiome | Multi-coverage | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-multi-coverage-mags-generation-v1-0-1-1-1-1-1-1-1-1-1)
* Taxonomy classification: [Bee Gut Microbiome | Multi-coverage | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-multi-coverage-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Bee Gut Microbiome | Multi-coverage | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-multi-coverage-mag-genome-annotation-v0-7-1-2-1-1-1-1-1)
* Functional annotation: [Bee Gut Microbiome | Multi-coverage | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-multi-coverage-functional-annotation-v0-5-1-1-1-1-1-1)

## Changes needed to finish the workflows

* Single-coverage functional annotation: 75 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation; 3 text-processing (awk) jobs hit an object-store fault on usegalaxy.eu and could not be rerun either.
* Multi-coverage functional annotation: 55 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation.

Failed stages were otherwise resubmitted unchanged into a new history (job cache on); only the final histories are listed above.

## Reproduce

`workflow.yaml` holds everything needed: the input history (found by its tag), the IWC
workflows (by name and version), the parameters of every step, the samples and bins removed
above, and the outputs that are saved as tables. You need an account on usegalaxy.eu and its
API key (User > Preferences > Manage API Key). Put the key into a file `.env` at the root of
the repository (it is ignored by git); both scripts read it from there:

```bash
pip install bioblend pyyaml
echo "GALAXY_API=<your usegalaxy.eu API key>" >> .env
```

### 1. Run the workflows

Import the input history into your account: open https://usegalaxy.eu/u/paulzierep/h/bee-gut-microbiome-input and click
"Import this history". Then

```bash
# find the workflows and the inputs and check them, run nothing
python3 bin/run_workflows.py data/use-cases/bee-gut-microbiome/workflow.yaml --dry-run

# run all 10 steps
python3 bin/run_workflows.py data/use-cases/bee-gut-microbiome/workflow.yaml
```

The runner finds the input history by its tag `fairymags-input-bee-gut-microbiome` and each input in it by a
tag equal to the input's name (e.g. `raw_reads`). It fetches the IWC workflows (from
Dockstore, by name and version), imports them into your account, and runs the steps in order,
each into a new history tagged with `history_tag` (set under `execution` in `workflow.yaml`,
`fairymags-reproduction` by default), `use-case-bee-gut-microbiome` and the step name. Each
step waits for the previous one; the MAGs and annotation steps take days. With the job cache
on, starting it again after an interruption reuses the jobs that already finished.

Assembly and binning are not fully deterministic, so a rerun gives very similar, not
identical, MAGs. On another Galaxy server, the reference databases named in the parameters
must be installed there.

### 2. Download the tables

Move the current tables and plots into the archive, then download the tables of your run
into their place:

```bash
A=archive/use-cases/$(date +%F)-before-reproduction/bee-gut-microbiome
mkdir -p $A/tables
mv data/use-cases/bee-gut-microbiome/single data/use-cases/bee-gut-microbiome/multi $A/tables/
mv results/use-cases/bee-gut-microbiome $A/plots

python3 bin/download_datasets.py data/use-cases/bee-gut-microbiome/workflow.yaml
```

This finds the history of each step by its tags and saves the tables listed under `tables` in
`workflow.yaml` into `single/`, `multi/`, each with a `.provenance.json` naming the history and
dataset it came from. `--dry-run` shows what would be saved. The published tables were
downloaded the same way from the published histories (`--tag fairymags-publication`, which
works only in the account that owns them). `metadata.tsv` (the curated sample table the plots use) is not a download and stays. The
tables from before the 2026-11 rerun are in `archive/use-cases/2026-11-22-before-rerun/bee-gut/`.

### 3. Make the plots

Install mags-visualization (https://github.com/usegalaxy-eu/MAGs-visualization), then

```bash
MAGS_VIS=$(which mags-visualization) bin/make_use_case_plots.sh bee-gut-microbiome/single bee-gut-microbiome/multi
python3 bin/plot_single_vs_multi_coverage.py   # single- vs multi-coverage, bee gut defaults
```

The plots go to `results/use-cases/bee-gut-microbiome/`; `git diff --stat` then shows what changed
compared with the published results.
