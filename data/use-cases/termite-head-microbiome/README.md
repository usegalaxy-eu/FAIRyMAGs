# Termite head microbiome use case

## Histories

* Input: [Termite head microbiome | Input](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-input), tag `fairymags-input-termite-head-microbiome`. It holds
  the paired reads (28 samples), the two host reference genomes (*Cryptotermes secundus*,
  *C. domesticus*) and the sample grouping table of the grouped setup (`group_mapping.tsv`,
  8 groups). The reads come from https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome.

Shared preprocessing:
* Quality control of raw data: [Termite Head Microbiome | Shared | Short-read QC and trimming v0.6](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-shared-short-read-qc-and-trimming-v0-6)
* Host read removal, step 1 (Cryptotermes secundus): [Termite Head Microbiome | Cryptotermes removal | Host removal v0.6](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-cryptotermes-removal-host-removal-v0-6)
* Host read removal, step 2 (Cdom): [Termite Head Microbiome | Cdom removal | Host removal v0.6](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-cdom-removal-host-removal-v0-6)

Individual assembly (`individual/`):
* MAGs building and quality control: [Termite Head Microbiome | Individual | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-individual-mags-generation-v1-0-1-1)
* Taxonomy classification: [Termite Head Microbiome | Individual | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-individual-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Termite Head Microbiome | Individual | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-individual-mag-genome-annotation-v0-7)
* Functional annotation: [Termite Head Microbiome | Individual | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-individual-functional-annotation-v0-5)

Grouped co-assembly (`grouped/`):
* MAGs building and quality control: [Termite Head Microbiome | Grouped | MAGs generation v1.0](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-grouped-mags-generation-v1-0)
* Taxonomy classification: [Termite Head Microbiome | Grouped | MAGs taxonomy annotation v0.6](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-grouped-mags-taxonomy-annotation-v0-6)
* Genome annotation: [Termite Head Microbiome | Grouped | MAG genome annotation v0.7](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-grouped-mag-genome-annotation-v0-7-2-1-1-1-2-1-1)
* Functional annotation: [Termite Head Microbiome | Grouped | Functional annotation v0.5](https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-grouped-functional-annotation-v0-5)

## Changes needed to finish the workflows

* Grouped MAGs: COMEBin was switched off (`Run COMEBin?: false`) after a COMEBin job was killed after ~43 h without an exit code; the stage was rerun in a new history with the job cache.
* Individual genome annotation: bin `DE85NGSUKBD140738Dm_binette_bin1` (31,390 contigs, 41.6 Mb) was removed from the dereplicated bins, because it crashed the Bakta circular plot and IntegronFinder refuses more than 10,000 sequences. The filtered collection is in the individual MAGs history; taxonomy and functional annotation still include this bin.
* Grouped genome annotation: bin `4_binette_bin149` (52 kb, 42 contigs, CA/CATG repeats, likely host) was removed (379 of 380 bins kept), because Bakta's PILER-CR step segfaulted on it. The filtered collection is in the grouped MAGs history; taxonomy and functional annotation still include this bin.
* Individual functional annotation: 24 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation.
* Grouped functional annotation: 41 InterProScan jobs failed and were not rerun (mostly the NullPointerException from InterProScan's `ps -p` fork check in the busybox container; fix proposed in tools-iuc #9071 and bioconda-recipes #72233), so the functional annotation history is "complete with errors" and the affected bins have no or partial InterProScan annotation.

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

Import the input history into your account: open https://usegalaxy.eu/u/paulzierep/h/termite-head-microbiome-input and click
"Import this history". Then

```bash
# find the workflows and the inputs and check them, run nothing
python3 bin/run_workflows.py data/use-cases/termite-head-microbiome/workflow.yaml --dry-run

# run all 11 steps
python3 bin/run_workflows.py data/use-cases/termite-head-microbiome/workflow.yaml
```

The runner finds the input history by its tag `fairymags-input-termite-head-microbiome` and each input in it by a
tag equal to the input's name (e.g. `raw_reads`). It fetches the IWC workflows (from
Dockstore, by name and version), imports them into your account, and runs the steps in order,
each into a new history tagged with `history_tag` (set under `execution` in `workflow.yaml`,
`fairymags-reproduction` by default), `use-case-termite-head-microbiome` and the step name. Each
step waits for the previous one; the MAGs and annotation steps take days. With the job cache
on, starting it again after an interruption reuses the jobs that already finished.

Assembly and binning are not fully deterministic, so a rerun gives very similar, not
identical, MAGs. On another Galaxy server, the reference databases named in the parameters
must be installed there.

### 2. Download the tables

Move the current tables and plots into the archive, then download the tables of your run
into their place:

```bash
A=archive/use-cases/$(date +%F)-before-reproduction/termite-head-microbiome
mkdir -p $A/tables
mv data/use-cases/termite-head-microbiome/individual data/use-cases/termite-head-microbiome/grouped $A/tables/
mv results/use-cases/termite-head-microbiome $A/plots

python3 bin/download_datasets.py data/use-cases/termite-head-microbiome/workflow.yaml
```

This finds the history of each step by its tags and saves the tables listed under `tables` in
`workflow.yaml` into `individual/`, `grouped/`, each with a `.provenance.json` naming the history and
dataset it came from. `--dry-run` shows what would be saved. The published tables were
downloaded the same way from the published histories (`--tag fairymags-publication`, which
works only in the account that owns them). `metadata.tsv` (the sample table the plots use) is not a download and stays.

### 3. Make the plots

```bash
bin/make_use_case_plots.sh termite-head-microbiome/individual termite-head-microbiome/grouped
python3 bin/plot_single_vs_multi_coverage.py --data-dir data/use-cases/termite-head-microbiome \
    --setups individual grouped --labels "Individual assembly" "Grouped co-assembly" \
    --out results/use-cases/termite-head-microbiome/individual_vs_grouped \
    --title "Termite head microbiome (28 samples) · IWC MAGs generation v1.0 · individual assembly vs grouped co-assembly (8 groups)"
```

The plots go to `results/use-cases/termite-head-microbiome/`; `git diff --stat` then shows what changed
compared with the published results.

### 4. Explore the MAGs

```bash
jupyter nbconvert --to notebook --execute --inplace bin/explore-termite-head-microbiome-use-case.ipynb
```

`bin/explore-termite-head-microbiome-use-case.ipynb` summarises the MAGs: quality classes (MIMAG), taxonomy, abundance and
annotation of the species-level clusters. The notebook analyses one setup at a time: set `setup` in its first code cell to `individual` (the default, whose run is saved in the notebook) or `grouped`. It reads the tables of step 2 and
writes `reps.tsv` (one row per species-level cluster) to `results/use-cases/termite-head-microbiome/<setup>/`.
