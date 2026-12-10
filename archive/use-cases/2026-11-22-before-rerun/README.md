# Use-case tables before the 2026-11 rerun

Snapshot of `data/use-cases/` taken on 2026-11-22, right before the use-case
folders were renamed to their full slugs and the rerun (IWC MAGs
generation 1.0, SemiBin 2.5.0, MaxBin2 +galaxy7) started. Folder names are the
old ones:

| Old folder | New folder |
|---|---|
| `air` | `aeromicrobiome` |
| `bee-gut` | `bee-gut-microbiome` |
| `macroalgal-epiphytic` | `macroalgal-epiphytic-microbiome` |
| `termite-head` | `termite-head-microbiome` |

## Plots of these tables

`plots/` next to the tables holds the mags-visualization plots of this
snapshot, made on 2026-11-23 with `bin/make_use_case_plots.sh` (mags-visualization
0.1.0, branch `fairymags-gallery`) to test the plotting before the rerun data
arrived:

```bash
# DATA_ROOT links <use case>/<setup> to the folders here
DATA_ROOT=<links> OUT_ROOT=<out> bin/make_use_case_plots.sh --force <use case>/<setup> ...
```

| Folder | Plotted as | Notes |
|---|---|---|
| `macroalgal-epiphytic/plots` | `macroalgal-epiphytic-microbiome/single` | |
| `bee-gut/single/plots` | `bee-gut-microbiome/single` | |
| `termite-head/plots` | `termite-head-microbiome/grouped` | `gtdb.tsv` here holds only the species rank in `classification` (full lineage in `pplacer_taxonomy`), so the classic Sankey is missing and the taxonomy panels are mostly unclassified |
| `air/megahit/plots` | `aeromicrobiome/megahit` | |

`air/metaspades` has no `bakta.tsv` and was not plotted.
