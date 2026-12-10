# Data

## Use cases

Each use case has a folder `data/use-cases/<use case>/` with

- `README.md`: the Galaxy histories of the published results, the changes that were
  needed to finish the workflows, and how to reproduce everything,
- `workflow.yaml`: the input history (found by its tag), the IWC workflows (by name
  and version), the parameters of every step, and the tables to download,
- one folder per setup (e.g. `megahit/`, `single/`) with the downloaded tables, each
  with a `.provenance.json` naming the history and dataset it came from,
- `metadata.tsv`: the sample table used for the plots.

Reproducing a use case takes three steps (exact commands in the use-case READMEs):

```bash
python3 bin/run_workflows.py data/use-cases/<use case>/workflow.yaml     # 1. run all steps on Galaxy
# 2. move data/use-cases/<use case>/<setup>/ and results/use-cases/<use case>/ to archive/, then
python3 bin/download_datasets.py data/use-cases/<use case>/workflow.yaml # download the tables
bin/make_use_case_plots.sh <use case>/<setup> ...                        # 3. draw the plots
```

Both Python scripts take `--dry-run` and read the Galaxy API key from the line
`GALAXY_API=<key>` in the `.env` file at the repository root.

### How tables are found

`bin/run_workflows.py` tags each history it makes with `execution.history_tag` of
`workflow.yaml` (`fairymags-reproduction` unless you change it), `use-case-<use case>`
and the step name; the published histories carry
`fairymags-publication`, `use-case-<use case>` and the step name.
`bin/download_datasets.py` finds the history of every step by these tags (`--tag`
overrides `execution.history_tag`, e.g. `--tag fairymags-publication` for the published
histories) and picks each
table listed under `tables` in `workflow.yaml` by the Galaxy tag the workflow puts on
that output. When several outputs carry the same tag:

- `name:` keeps those whose name contains that text,
- `concat: true` prefers a collection and concatenates its elements, keeping the
  header once,
- `pick: last` keeps the one with the highest history number (CheckM2 runs on the
  pooled bins and later, under the same name, on the dereplicated MAGs).

Existing files are kept unless `--overwrite` is given. A collection that still has
pending elements is skipped, so an unfinished run never writes a half-filled table;
with `--allow-error` a collection with failed elements is written without them.
