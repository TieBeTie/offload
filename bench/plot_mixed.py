"""bench/results/mixed-2.jsonl -> bench/results/three-models.png and a Markdown table on stdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent / "results"
rows = [json.loads(line) for line in open(here / "mixed-2.jsonl", encoding="utf-8")]
rows = [r for r in rows if not r["began_with_history"]]
names = dict(cuda="all on the card", resident="model offload, two models resident", model="model offload", leaf="leaf group offload")
ours = sorted((r for r in rows if r["mode"] == "offload"), key=lambda r: r["peak_gib"])
theirs = [r for r in rows if r["mode"] != "offload"]
INK, MUTED, OURS, THEIRS = "#191919", "#666666", "#257de0", "#f47230"

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c8c8c8", "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
ax.plot([r["peak_gib"] for r in ours], [r["median_s"] for r in ours], "-o", color=OURS, lw=2, ms=7, mec="white", mew=1.5,
        label="predictive-offloading, by budget", zorder=3)
ax.scatter([r["peak_gib"] for r in theirs], [r["median_s"] for r in theirs], s=64, color=THEIRS, edgecolor="white", linewidth=1.5,
           label="Diffusers", zorder=3)
side = dict(cuda=(-8, 8, "right"), resident=(8, 6, "left"), model=(8, 6, "left"), leaf=(8, 6, "left"))
for r in theirs:
    dx, dy, ha = side[r["mode"]]
    ax.annotate(names[r["mode"]], (r["peak_gib"], r["median_s"]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9.5, color=INK)
ax.set_xlabel("peak video memory, GiB")
ax.set_ylabel("median latency of a request, s")
ax.set_xlim(0, 4.3)
ax.set_ylim(0, 1.15)
ax.grid(color="#e8e8e8", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.legend(frameon=False, loc="lower left", labelcolor=INK)
ax.set_title("SD-Turbo + Whisper small + BLIP base on one card", loc="left", fontsize=12, color=INK, pad=22)
ax.text(0, 1.03, "fp16, 60 requests in a random order, RTX 4060 Laptop 8 GB", transform=ax.transAxes, fontsize=9.5, color=MUTED)
fig.tight_layout()
fig.savefig(here / "three-models.png", facecolor="white")

print("| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
for r in theirs + ours:
    name = f"Diffusers: {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, budget {r['budget_gib']} GiB"
    k = r["by_kind_s"]
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {k['image']:.2f} | {k['speech']:.2f} | {k['caption']:.2f} |")
