# Methods: use-case analyses

*Draft written 2026-12-05. Galaxy history links for every stage, and the workflow versions and
parameters of every run, are in the use-case READMEs and `workflow.yaml` files in
`data/use-cases/`.*

## Overview

We analysed four public shotgun metagenomic datasets with the FAIRyMAGs workflows on the
European Galaxy server (usegalaxy.eu). Each dataset went through six workflows in order:
short-read quality control, host or contaminant read removal, MAG generation, MAG taxonomy
annotation, MAG genome annotation and functional annotation. All workflows were taken from the
Intergalactic Workflow Commission (IWC) repository at fixed commits (Table 1). Workflows were
submitted and monitored through the Galaxy API by a scheduler script (`bin/run_workflows.py`).
A stage started only once all of its upstream stages had finished. Galaxy's job cache was on, so
when a stage was resubmitted, jobs that had already finished with identical inputs and
parameters were reused rather than run again. Every stage wrote to its own Galaxy history. Each
history was tagged with the workflow name and release, the use case and the analysis setup.

**Table 1. Workflows used.**

| Workflow (IWC) | Release | IWC commit | Stage |
|---|---|---|---|
| Short-read quality control and trimming | 0.6 | `29126830551c` | Read preprocessing |
| Host or Contamination Removal on Short-Reads | 0.6 | `29126830551c` | Read preprocessing |
| Metagenome-Assembled Genomes (MAGs) generation | 1.0 | `f900efcbd518` | MAG generation |
| MAGs taxonomy annotation | 0.6 | `f900efcbd518` | Annotation |
| MAG Genome Annotation Parallel | 0.7 | `f900efcbd518` | Annotation |
| Functional annotation of sequences | 0.5 | `f900efcbd518` | Annotation |

The two preprocessing workflows were run in October 2026. Their
outputs were reused unchanged as the inputs for MAG generation. MAG generation and all annotation
workflows were run from 22 November to 5 December 2026.

## Datasets and setups

| Use case | Sequencing reads | Host or contaminant reference | Setups |
|---|---|---|---|
| Aeromicrobiome | ENA PRJEB54740, 14 paired-end air samples (DNA reads only) | Human, hg38 (built-in Bowtie2 index) | MEGAHIT (14 samples); metaSPAdes (13 samples) |
| Macroalgal Epiphytic Microbiome | NCBI PRJNA915238, 3 paired-end samples | Human, hg38 (built-in Bowtie2 index) | Single-coverage binning |
| Bee Gut Microbiome | NCBI PRJNA977416, paired-end samples | Honey bee, *Apis mellifera* apiMel3 (built-in Bowtie2 index) | Single-coverage binning; multi-coverage binning |
| Termite Head Microbiome | 28 paired-end head samples from *Cryptotermes domesticus* and *C. secundus* (14 per species: king, queen and 5 workers from each of two colonies) | *Cryptotermes secundus* genome, then a *C. domesticus* genome (both supplied as FASTA) | Grouped co-assembly (28 samples in 8 groups); individual assembly |

The termite reads were cleaned in two steps: reads mapping to *C. secundus* were removed first,
then reads mapping to *C. domesticus*. Both termite setups started from the output of the second
step. For the grouped setup, a sample-to-group table (column `group`) told the MAG generation
workflow which samples to merge, so 28 samples were co-assembled as 8 groups.

## Read preprocessing

Reads were quality-filtered and trimmed with fastp 1.3.7 (Galaxy wrapper `+galaxy0`), with
qualified quality score 15 and minimum read length 15. Adapters were detected automatically, not
supplied. Host or contaminant reads were removed by mapping to the reference with Bowtie2 2.5.5
and keeping the unmapped pairs. MultiQC 1.35 summarised the QC and mapping reports.

## MAG generation

The MAG generation workflow assembled each sample, or each sample group, with MEGAHIT 1.2.9 by
default. The Aeromicrobiome metaSPAdes setup used metaSPAdes 4.3.0 instead. Contigs shorter than
200 bp were discarded; for both termite setups the cutoff was 500 bp. Reads were mapped back to
the contigs with Bowtie2 2.5.5 and sorted with SAMtools to calculate contig coverage.

Five binners were run: MetaBAT2 2.18.23, MaxBin2 2.2.7, CONCOCT 1.1.0, SemiBin2 2.5.0 (built-in
`global` environment model) and COMEBin 1.1.0. COMEBin was not run for termite grouped (see
*Deviations*). In the single-coverage setups, each assembly was binned using coverage from its
own reads. In the Bee Gut multi-coverage setup, each assembly was binned using coverage from all
samples. Binette 1.2.1 refined the bins from all binners, with contamination weight 2. Refined
bins were dereplicated with dRep 3.7.1 at 95% average nucleotide identity. No completeness or
contamination filters were applied before dereplication (minimum completeness 0%, maximum
contamination 100%), but bins shorter than 50 kb were dropped. Completeness and contamination
were estimated with CheckM2 1.1.0 (database 1.0.2) and CheckM 1.2.5. Assembly and MAG statistics
were computed with QUAST 5.3.0 and SeqKit 2.8.1, and MAG abundance with CoverM 0.8.0.

## MAG annotation

The dereplicated MAGs of each setup were the input to three annotation workflows, which ran
independently of each other.

**Taxonomy.** MAGs were classified with GTDB-Tk 2.5.2 against GTDB release 226 (database
downloaded 2026-02-25). GTDB lineages were mapped to NCBI taxonomy with gtdb_to_taxdump 0.1.9
and TaxonKit name2taxid 0.20.0. MAGs were also classified with kMetaShot 2.0 (database
2025-05-22, ass2ref threshold 0.0).

**Genome annotation.** MAGs were annotated with Bakta 1.9.4 (database 5.1, 2024-01-19; AMR genes
with the AMRFinderPlus database 3.12, 2024-05-02.2). Plasmid replicons were detected with
PlasmidFinder 2.1.6 (database 81c11f4, 2023-12-04), integrons with IntegronFinder 2.0.5 and
insertion sequences with ISEScan 1.7.3. The optional ToolDistillator summary was turned off
(`Run ToolDistillator: false`).

**Functional annotation.** Proteins were annotated with eggNOG-mapper 2.1.13 in metagenome mode
and with InterProScan 5.59-91.0, both on nucleotide input. KEGG module completeness was
calculated from the eggNOG KEGG Orthology assignments with kegg-pathways-completeness 1.3.0.
eggNOG annotation abundance tables were also generated.

## Workflow parameters

All parameters not listed below were left at the workflow defaults.

| Parameter | Value |
|---|---|
| Assembler | MEGAHIT (all setups except Aeromicrobiome metaSPAdes) |
| Minimum contig length | 200 bp; 500 bp for termite |
| Binners | MetaBAT2, MaxBin2, CONCOCT, SemiBin2 (`global`), COMEBin (off for termite grouped) |
| Bin refinement | Binette, contamination weight 2 |
| Minimum MAG length | 50,000 bp |
| Completeness / contamination filter | 0% / 100% (no filter) |
| Dereplication ANI | 0.95 |
| CheckM2 database | 1.0.2 |
| GTDB-Tk database | release 226 (downloaded 2026-02-25) |
| kMetaShot database / ass2ref | 2025-05-22 / 0.0 |
| Bakta database | 5.1 (2024-01-19) |
| AMRFinderPlus database | 3.12 (2024-05-02.2) |
| PlasmidFinder database | 81c11f4 (2023-12-04) |
| ToolDistillator | off |
| eggNOG-mapper mode | metagenome |
| InterProScan input | DNA/RNA |

## Deviations from the standard workflow runs

1. **One Aeromicrobiome sample excluded from metaSPAdes.** Assembling sample ERR9966622 with
   metaSPAdes needed more memory than the Galaxy compute nodes provide. The sample was removed
   from the read collection with Galaxy's Apply Rules tool, so the metaSPAdes setup used 13
   samples; the MEGAHIT setup used all 14.
2. **COMEBin turned off for termite grouped.** In the first run of this setup, COMEBin on one
   sample group was killed after about 43 hours without an exit code. The setup was resubmitted
   with COMEBin turned off. Through the job cache it reused every job that had already finished,
   so its MAGs come from four binners (MetaBAT2, MaxBin2, CONCOCT and SemiBin2). All other setups
   used all five binners.
3. **Three MAGs removed before genome annotation.** In each of three setups, one MAG made a tool
   in the genome annotation workflow fail, and that failure stopped the whole workflow run. That
   MAG was removed from the input collection, and the genome annotation workflow was rerun on
   the rest, with the job cache on. Taxonomy and functional annotation still used the full MAG
   set.

   | Setup | Removed MAG | Size | Reason |
   |---|---|---|---|
   | Termite individual | `DE85NGSUKBD140738Dm_binette_bin1` | 41.6 Mb, 31,390 contigs | Oversized bin: Bakta failed while drawing its plot, and IntegronFinder refuses inputs with more than 10,000 sequences |
   | Aeromicrobiome metaSPAdes | `ERR9966620_binette_bin1` | 63.4 Mb, 34,018 contigs | Oversized bin: same Bakta and IntegronFinder failures as above |
   | Termite grouped | `4_binette_bin149` | 52 kb, 42 contigs | Bakta's CRISPR search (PILER-CR) crashed (segmentation fault). The bin is mostly simple CA/CATG repeats and is probably host DNA. |

   Genome annotation for these setups therefore covers 219 of 220, 497 of 498 and 379 of 380
   MAGs.
4. **InterProScan failures were not rerun.** Some InterProScan jobs failed in every setup. Most
   failures come from a bug in the tool's container: InterProScan checks on its worker processes
   with `ps -p`, which the minimal `ps` in the container does not support, and the tool then
   crashes. The fix was made in the tool rather than by rerunning jobs: tools-iuc PR #9071 and
   bioconda-recipes PR #72233. MAGs whose InterProScan job failed have no InterProScan
   annotation; their eggNOG-mapper and KEGG annotations are unaffected. Failed InterProScan jobs
   per setup:

   | Setup | Failed InterProScan jobs |
   |---|---|
   | Macroalgal single | 57 |
   | Bee Gut single | 75 |
   | Bee Gut multi | 55 |
   | Termite grouped | 41 |
   | Termite individual | 24 |
   | Aeromicrobiome MEGAHIT | 70 |
   | Aeromicrobiome metaSPAdes | 53 |

5. **Infrastructure failures rerun by hand.** Jobs that failed because of the Galaxy server rather
   than the tool were rerun with Galaxy's rerun-and-replace function, which puts the new output
   in the place of the failed one inside its collection. Examples are a container or
   object-store fault that hit 73 text-processing (awk) jobs in the Macroalgal and Bee Gut single
   functional annotation runs. Tool errors were never rerun.
6. **Workflow scheduling errors.** Three genome annotation runs stopped while Galaxy was
   scheduling them (`expression_evaluation_failed` on a conditional step): Bee Gut single,
   Macroalgal single and Aeromicrobiome metaSPAdes. No job had failed. Each run was resubmitted
   unchanged into a new history, with the job cache on.

Resubmitted runs always went into a new Galaxy history. The superseded runs and their histories
were kept, because the job cache depends on them.

## Output

**Table 2. Dereplicated MAGs per setup** (from the CheckM2 tables in `data/use-cases/`).

| Use case | Setup | Dereplicated MAGs |
|---|---|---|
| Aeromicrobiome | MEGAHIT | 706 |
| Aeromicrobiome | metaSPAdes | 498 |
| Macroalgal Epiphytic Microbiome | Single | 564 |
| Bee Gut Microbiome | Single-coverage | 660 |
| Bee Gut Microbiome | Multi-coverage | 439 |
| Termite Head Microbiome | Grouped | 380 |
| Termite Head Microbiome | Individual | 220 |

Result tables were downloaded from the Galaxy histories with `bin/download_datasets.py` into
`data/use-cases/<use case>/<setup>/`. Each table has a `.provenance.json` file that records its
source history, dataset ID and SHA-256 checksum.
