#!/usr/bin/env python3
"""Compare two setups of one use case (default: single- vs multi-coverage binning).

Panel A: high- and medium-quality MAGs after dereplication per setup.
Panel B: CheckM2 completeness vs contamination of those MAGs.
Panel C: medium- and high-quality MAGs per GTDB genus.
Panel D: GTDB species recovered by one or both setups.
Panels C and D are drawn only when both setups have gtdb.tsv.

Reads <data_dir>/{single,multi}/checkm2.tsv and gtdb.tsv (CheckM2 quality and
GTDB-Tk classification of the dereplicated MAGs)
and writes <out>.png and <out>.svg.

    python bin/plot_single_vs_multi_coverage.py                   # bee gut defaults
    python bin/plot_single_vs_multi_coverage.py --data-dir data/use-cases/<case> \
        --out results/use-cases/<case>/single_vs_multi_coverage --title "<case>"
    python bin/plot_single_vs_multi_coverage.py --data-dir data/use-cases/aeromicrobiome \
        --setups megahit metaspades --labels MEGAHIT metaSPAdes \
        --out results/use-cases/aeromicrobiome/megahit_vs_metaspades --title "..."
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
HQC, MQC = "#1c5cab", "#86b6ef"
SETUP_COLORS = ["#2a78d6", "#eb6834"]
COLORS = {}


def load(data_dir, setups=("single", "multi"), labels=("Single-coverage", "Multi-coverage")):
    import os
    data = {}
    COLORS.clear()
    COLORS.update(zip(labels, SETUP_COLORS))
    for label, setup in zip(labels, setups):
        ck = pd.read_csv(f"{data_dir}/{setup}/checkm2.tsv", sep="\t")
        hq = (ck.Completeness >= 90) & (ck.Contamination <= 5)
        mq = (ck.Completeness >= 50) & (ck.Contamination <= 10) & ~hq
        gtdb = f"{data_dir}/{setup}/gtdb.tsv"
        if not os.path.exists(gtdb):
            data[label] = dict(hq=int(hq.sum()), mq=int(mq.sum()), n=len(ck), good=ck[hq | mq], taxonomy=False)
            continue
        gt = pd.read_csv(gtdb, sep="\t")
        ck = ck.merge(gt[["user_genome", "classification"]], left_on="Name", right_on="user_genome", how="left")
        ranks = ck.classification.fillna("").str.split(";", expand=True).reindex(columns=range(7))
        for i, rank in enumerate(["domain", "phylum", "class", "order", "family", "genus", "species"]):
            ck[rank] = ranks[i].fillna("").str.replace(r"^[a-z]__", "", regex=True)
        # GTDB-Tk writes "Unclassified [Bacteria|Archaea]" when it cannot place a
        # genome (no or too few marker genes); those are not novel taxa.
        ck["placed"] = ck.classification.fillna("").str.startswith("d__")
        data[label] = dict(hq=int(hq.sum()), mq=int(mq.sum()), n=len(ck), good=ck[hq | mq], taxonomy=True)
    return data


def plot(data, out, title):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6})
    taxonomy = all(d["taxonomy"] for d in data.values())
    if taxonomy:
        fig = plt.figure(figsize=(9, 9.6), facecolor=SURF)
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[3.6, 5.6], wspace=0.42, hspace=0.62)
        a, b, c, dd = (fig.add_subplot(gs[i]) for i in range(4))
    else:
        fig = plt.figure(figsize=(9, 3.6), facecolor=SURF)
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.42)
        a, b = (fig.add_subplot(gs[i]) for i in range(2))
    for ax in fig.axes:
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)

    labels = list(data)
    y = np.array([1, 0])
    xmax = max(d["hq"] + d["mq"] for d in data.values())
    for yi, label in zip(y, labels):
        d = data[label]
        a.barh(yi, d["hq"], height=0.42, color=HQC, edgecolor=SURF, linewidth=2)
        a.barh(yi, d["mq"], left=d["hq"], height=0.42, color=MQC, edgecolor=SURF, linewidth=2)
        wide = xmax * 1.6 * 0.06  # narrower segments get their count in the total label
        if d["hq"] >= wide:
            a.text(d["hq"] / 2, yi, str(d["hq"]), ha="center", va="center", color="white", fontweight="bold")
        if d["mq"] >= wide:
            a.text(d["hq"] + d["mq"] / 2, yi, str(d["mq"]), ha="center", va="center", color=INK)
        detail = ", ".join(f"{d[k]} {k.upper()}" for k in ("hq", "mq") if d[k] < wide)
        a.text(d["hq"] + d["mq"] + xmax * 0.02, yi,
               f"{d['hq'] + d['mq']}  ({detail + ', ' if detail else ''}of {d['n']} MAGs)",
               va="center", color=INK2, fontsize=8)
    a.set_yticks(y, labels)
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.55, 1.55)
    a.set_xlim(0, xmax * 1.6)
    a.set_xlabel("MAGs after dereplication")
    a.xaxis.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines["left"].set_visible(False)
    a.legend([Patch(color=HQC), Patch(color=MQC)],
             ["High quality (≥90% compl., ≤5% contam.)", "Medium quality (≥50%, ≤10%)"],
             frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    a.set_title("A  Quality of recovered MAGs", loc="left", fontsize=10, fontweight="bold", color=INK)

    b.axvspan(90, 101.5, ymax=(5 + 0.3) / 10.6, color="#eef4fc", lw=0, zorder=0)
    b.text(90.6, 5.25, "HQ", fontsize=7.5, color=HQC, fontweight="bold", va="bottom")
    for label, marker in zip(labels, ["o", "s"]):
        g = data[label]["good"]
        b.scatter(g.Completeness, g.Contamination, s=34, marker=marker, color=COLORS[label], alpha=0.85,
                  edgecolor=SURF, linewidth=1, clip_on=False, zorder=3,
                  label=f"{label} (median {g.Completeness.median():.1f}%)")
    b.set_xlim(49, 101.5)
    b.set_ylim(-0.3, 10.3)
    b.set_xlabel("Completeness (%)")
    b.set_ylabel("Contamination (%)")
    b.grid(True, color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22),
             title="Medium + high quality MAGs", title_fontsize=7.5)
    b.set_title("B  CheckM2 estimates", loc="left", fontsize=10, fontweight="bold", color=INK)

    if taxonomy:
        taxonomy_panels(c, dd, data, labels)
    fig.suptitle(title, x=0.02, ha="left", fontsize=9, color=INK2, y=0.93 if taxonomy else 1.02)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", facecolor=SURF)


def taxonomy_panels(c, d, data, labels):
    """C: MAGs per genus (grouped bars). D: species overlap."""
    good = {label: data[label]["good"] for label in labels}
    def genus_label(g):
        return g.genus.where(g.genus != "", "Unclassified genus").where(g.placed, "Not placed by GTDB-Tk")
    genus = pd.DataFrame({label: genus_label(g).value_counts() for label, g in good.items()})
    genus = genus.fillna(0).astype(int)
    genus = genus.assign(total=genus.sum(axis=1)).sort_values(["total"] + labels, ascending=False).drop(columns="total")
    y = np.arange(len(genus))[::-1]
    for label, off in zip(labels, [0.19, -0.19]):
        c.barh(y + off, genus[label], height=0.38, color=COLORS[label], edgecolor=SURF, linewidth=0.8, label=label)
    c.set_yticks(y, genus.index, fontsize=7, style="italic")
    c.tick_params(axis="y", length=0)
    c.set_ylim(-0.6, len(genus) - 0.4)
    c.set_xlim(0, genus.values.max() + 0.5)
    c.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    c.set_xlabel("Medium + high quality MAGs")
    c.xaxis.grid(True, color=GRID, lw=0.6)
    c.set_axisbelow(True)
    c.spines["left"].set_visible(False)
    c.legend(frameon=False, fontsize=7.5, loc="lower right")
    c.set_title("C  MAGs per GTDB genus", loc="left", fontsize=10, fontweight="bold", color=INK)

    sp = {label: set(g.species) - {""} for label, g in good.items()}
    novel = {label: int((g.placed & (g.species == "")).sum()) for label, g in good.items()}
    unplaced = {label: int((~g.placed).sum()) for label, g in good.items()}
    only = {label: sp[label] - sp[other] for label, other in zip(labels, labels[::-1])}
    shared = sp[labels[0]] & sp[labels[1]]
    def short(label):
        return label.removesuffix("-coverage").lower() if label.endswith("-coverage") else label

    rows = [(f"Only {short(labels[0])}", len(only[labels[0]]), COLORS[labels[0]]),
            ("Both setups", len(shared), INK2),
            (f"Only {short(labels[1])}", len(only[labels[1]]), COLORS[labels[1]])]
    yy = np.arange(len(rows))[::-1] + 2.2
    for yi, (name, n, col) in zip(yy, rows):
        d.barh(yi, n, height=0.6, color=col, edgecolor=SURF, linewidth=2)
        d.text(n + 0.6, yi, str(n), va="center", color=INK, fontsize=8)
    for yi, label in zip([1, 0], labels):
        d.barh(yi, novel[label], height=0.6, color="white", edgecolor=COLORS[label], linewidth=1.2, hatch="////")
        d.barh(yi, unplaced[label], left=novel[label], height=0.6, color="#d9d8d4", edgecolor=SURF, linewidth=1.2)
        n_all = novel[label] + unplaced[label]
        d.text(n_all + 0.6, yi, f"{novel[label]} novel + {unplaced[label]} not placed" if unplaced[label] else str(n_all),
               va="center", color=INK, fontsize=8)
    d.set_yticks(list(yy) + [1, 0], [r[0] for r in rows] + [f"{label}" for label in labels], fontsize=8)
    d.tick_params(axis="y", length=0)
    d.axhline(1.6, color=GRID, lw=0.8)
    d.text(1.0, 4.75, "Named GTDB species", transform=d.get_yaxis_transform(), ha="right",
           va="bottom", fontsize=7.5, color=INK2)
    d.text(1.0, 1.45, "MAGs without a GTDB species", transform=d.get_yaxis_transform(), ha="right",
           va="bottom", fontsize=7.5, color=INK2)
    d.set_ylim(-0.6, 5.0)
    d.set_xlim(0, max(len(shared), *(novel[k] + unplaced[k] for k in labels)) * 1.25)
    if any(unplaced.values()):
        d.legend([Patch(facecolor="white", edgecolor=INK2, hatch="////"), Patch(color="#d9d8d4")],
                 ["Placed, no named species (novel)", "Not placed by GTDB-Tk (no/too few markers)"],
                 frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    d.set_xlabel("Species / MAGs")
    d.xaxis.grid(True, color=GRID, lw=0.6)
    d.set_axisbelow(True)
    d.spines["left"].set_visible(False)
    extra = sorted(only[labels[1]]) or sorted(only[labels[0]])
    who = labels[1] if only[labels[1]] else labels[0]
    if extra:
        # below the novel/not-placed legend when there is one, so the two do not overlap
        d.text(0.0, -0.27 if any(unplaced.values()) else -0.13, f"Species only in {short(who)}:\n" + "\n".join(extra), transform=d.transAxes,
               va="top", ha="left", fontsize=7, style="italic", color=INK2, linespacing=1.35)
    d.set_title("D  GTDB species recovered", loc="left", fontsize=10, fontweight="bold", color=INK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/use-cases/bee-gut-microbiome")
    parser.add_argument("--setups", nargs=2, default=["single", "multi"], help="setup folders under --data-dir")
    parser.add_argument("--labels", nargs=2, default=["Single-coverage", "Multi-coverage"])
    parser.add_argument("--out", default="results/use-cases/bee-gut-microbiome/single_vs_multi_coverage")
    parser.add_argument("--title", default="Bee gut microbiome (21 samples) · IWC MAGs generation v1.0 · "
                                           "single- vs multi-coverage binning")
    args = parser.parse_args()
    plot(load(args.data_dir, args.setups, args.labels), args.out, args.title)
