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
                     "axes.spines.left": False, "axes.spines.bottom": False, "xtick.color": MUTED, "ytick.color": INK})
panels = [("image", "An image", "SD-Turbo, 512×512, 1 step"), ("speech", "A transcription", "Whisper small, 10 s of speech"),
          ("caption", "A caption", "BLIP base")]
short = dict(cuda="Diffusers: all on the card", resident="Diffusers: model offload, other two resident",
             model="Diffusers: model offload", leaf="Diffusers: leaf group offload")
order = sorted(rows, key=lambda r: r["peak_gib"])  # least memory at the top
label = [f"{short[r['mode']] if r['mode'] != 'offload' else 'predictive-offloading'}   {r['peak_gib']:.2f} GiB" for r in order]
color = [OURS if r["mode"] == "offload" else THEIRS for r in order]
y = list(range(len(order)))
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=200, sharey=True)
for ax, (kind, title, sub) in zip(axes, panels):
    values = [r["by_kind_s"][kind] for r in order]
    ax.barh(y, values, height=0.62, color=color, zorder=3)
    for yi, v in zip(y, values):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=9.5, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.set_xlabel("median latency, s", color=MUTED)
    ax.set_xlim(0, 2.3)
    ax.grid(axis="x", color="#e8e8e8", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
axes[0].set_yticks(y, label)
axes[0].invert_yaxis()
fig.suptitle("Three models share one card (RTX 4060 Laptop 8 GB): peak video memory and the latency of each kind of request",
             x=0.012, ha="left", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(here / "three-models.png", facecolor="white")

print("| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
for r in theirs + ours:
    name = f"Diffusers: {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, budget {r['budget_gib']} GiB"
    k = r["by_kind_s"]
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {k['image']:.2f} | {k['speech']:.2f} | {k['caption']:.2f} |")
