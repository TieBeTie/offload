"""bench/results/results.jsonl -> bench/results/latency-vs-vram.png and a Markdown table on stdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent / "results"
rows = [json.loads(line) for line in open(here / "results.jsonl", encoding="utf-8") if '"median_s"' in line]
names = dict(cuda="everything on the card", model="model offload", sequential="sequential offload",
             block="group offload, block", leaf="group offload, leaf")
ours = sorted((r for r in rows if r["mode"] == "offload"), key=lambda r: r["peak_gib"])
theirs = [r for r in rows if r["mode"] != "offload"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
ax.plot([r["peak_gib"] for r in ours], [r["median_s"] for r in ours], "-o", color="#d9480f", lw=2, label="predictive-offloading, by VRAM budget", zorder=3)
ax.scatter([r["peak_gib"] for r in theirs], [r["median_s"] for r in theirs], color="#495057", zorder=3, label="Diffusers")
for r in theirs:
    ax.annotate(names[r["mode"]], (r["peak_gib"], r["median_s"]), textcoords="offset points", xytext=(6, 6), fontsize=9, color="#495057")
ax.set_xlabel("peak VRAM, GiB")
ax.set_ylabel("median latency of a request, s")
ax.set_ylim(bottom=0)
ax.set_xlim(left=0)
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="upper right")
ax.set_title("SD-Turbo, 512×512, 1 step, RTX 4060 Laptop 8 GB", fontsize=11)
fig.tight_layout()
fig.savefig(here / "latency-vs-vram.png")

print("| Memory manager | Peak VRAM, GiB | Median latency, s | p90, s |\n| :--- | ---: | ---: | ---: |")
for r in theirs + ours:
    name = f"Diffusers: {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, budget {r['budget_gib']} GiB"
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {r['p90_s']:.2f} |")
