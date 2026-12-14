"""Render separately scaled H100 measurements from proof.json."""

import json
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parent
PAPER, INK, BLUE, RED, MUTED = "#f7efe0", "#25211d", "#1746a4", "#a73520", "#575047"
RULE = "#d7cbbc"
georgia = Path("/System/Library/Fonts/Supplemental/Georgia.ttf")
if georgia.exists():
    font_manager.fontManager.addfont(georgia)
    serif = "Georgia"
else:
    serif = "DejaVu Serif"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": PAPER})
DATA = json.loads((ROOT / "proof.json").read_text())

fig = plt.figure(figsize=(12.3, 11.4), facecolor=PAPER)
fig.text(.065, .953, "NEMOTRON 3.5 LIGHTNING  /  SINGLE H100", color=BLUE,
         fontsize=12, weight="medium")
fig.text(.061, .906, "Preference training and scoring", color=INK, fontsize=32, fontfamily=serif)
fig.add_artist(plt.Line2D([.065, .935], [.981, .981], transform=fig.transFigure, color=RED))
fig.add_artist(plt.Line2D([.065, .935], [.88, .88], transform=fig.transFigure, color=BLUE))

def panel(top, height, title, subtitle, values, labels, colors, limit, ticks, format_value):
    fig.text(.065, top, title, fontsize=22, color=INK, fontfamily=serif)
    fig.text(.065, top - .029, subtitle, fontsize=12.5, color=MUTED)
    ax = fig.add_axes((.28, top - .06 - height, .48, height), facecolor=PAPER)
    ax.barh(range(len(labels)), values, height=.58, color=colors, zorder=4)
    ax.set(yticks=list(range(len(labels))), yticklabels=labels, xlim=(0,limit), xticks=ticks)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="both", labelsize=11.5, length=0, pad=8, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linewidth=.7)
    for i, val in enumerate(values):
        ax.annotate(format_value(val), (val, i), xytext=(7,0), textcoords="offset points",
                    va="center", ha="left", fontsize=13, color=INK, fontfamily=serif)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "left")
        spine.set_color(RULE)

runs = DATA["grpo"]["runs"]
rate = [runs[k]["steady_input_tokens_per_second"] for k in
        ("stock-checkpointed","stock-retained","compound-retained")]
panel(.831, .118, "Offline GRPO",
      "Full trainer · 128 updates · H100 PCIe · input tokens/s, higher is faster",
      rate, ("Stock / checkpointed", "Stock / retained", "Fused Mamba / retained"),
      (MUTED, RED, BLUE), 2_850, [0,500,1000,1500,2000,2500], lambda v: f"{v:,.0f}")

windows = DATA["head"]["smpo"]["windows"]
smpo = [stats.median(w[arm]) for w in windows for arm in ("stock_wall_ms","candidate_wall_ms")]
panel(.604, .127, "SMPO",
      "Output head and objective only · H100 SXM · median ms, lower is faster",
      smpo, ("Window 0 / stock", "Window 0 / selected", "Window 216 / stock", "Window 216 / selected"),
      (RED, BLUE, RED, BLUE), 100, [0,20,40,60,80,100], lambda v: f"{v:.2f}")

arms = DATA["head"]["dpo"]["arms"]
dpo = [stats.median(arms[arm]["wall_ms"]) for arm in ("stock","ordered_sparse")]
panel(.367, .089, "DPO",
      "Output head and objective only · H100 SXM · median ms, lower is faster",
      dpo, ("Stock", "Selected + sparse adjoint"), (RED,BLUE), 135,
      [0,25,50,75,100,125], lambda v: f"{v:.2f}")

fig.add_artist(plt.Line2D([.065, .935], [.16, .16], transform=fig.transFigure, color=BLUE))
fig.text(.065, .12, "GRPO runs a full training update. SMPO and DPO time isolated scoring and gradients.",
         color=MUTED, fontsize=12.5)
fig.text(.065, .088, "Each panel uses its own scale and control. These experiments are separate from SFT.",
         color=MUTED, fontsize=12.5)
fig.savefig(ROOT / "preference-h100.png", dpi=200)
plt.close(fig)
