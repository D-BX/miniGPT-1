"""Reproduce MiniGPT-1's four blog figures from recorded experimental data."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figure_data"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2764A5"
ORANGE = "#C46C28"
INK = "#182B3D"
MUTED = "#536579"
GRID = "#DFE5EB"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": True, "axes.edgecolor": GRID,
    "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.fonttype": "none",
})

def read(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))

def col(rows, key):
    return np.array([float(r[key]) for r in rows])

def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=7)

def heading(fig, title, subtitle):
    fig.text(.105, .955, title, fontsize=19, weight="bold", va="top")
    fig.text(.105, .884, subtitle, fontsize=10.5, color=MUTED, va="top")

def save(fig, name, note):
    fig.text(.105, .035, note, fontsize=9, color=MUTED, va="bottom")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)

def base(title, subtitle):
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    fig.subplots_adjust(left=.105, right=.94, bottom=.20, top=.76)
    heading(fig, title, subtitle)
    style(ax)
    return fig, ax

def loss():
    rows = read("language_loss.csv")
    x = col(rows, "epoch")
    fig, ax = base("Language model convergence",
                   "938,752 parameters · Tiny Shakespeare · 15 epochs")
    for key, label, color in [("train_loss", "Training", BLUE),
                              ("validation_loss", "Validation", ORANGE)]:
        y = col(rows, key)
        ax.plot(x, y, color=color, label=label, linewidth=2.5,
                marker="o", markersize=3.4)
        ax.annotate(f"{y[-1]:.4f}", (x[-1], y[-1]),
                    xytext=(8, 0), textcoords="offset points", color=color,
                    va="center", fontsize=10, weight="bold")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss",
           xlim=(-.2, 16.6), ylim=(2, 6.8), xticks=[0,3,6,9,12,15])
    ax.legend(loc="upper right", ncol=2)
    save(fig, "01_language_convergence",
         "Recorded losses; validation and training evaluated without dropout.")

def bars(rows, key, names, keys, title, subtitle, xlabel, ylabel,
         filename, note, formatter, ylim, label_format):
    fig, ax = base(title, subtitle)
    x = np.arange(len(rows))
    for j, (name, column, color) in enumerate(zip(names, keys, [BLUE, ORANGE])):
        vals = col(rows, column)
        b = ax.bar(x + (j-.5)*.34, vals, width=.30, color=color, label=name)
        ax.bar_label(b, labels=[label_format(v) for v in vals], padding=4,
                     fontsize=9, color=INK)
    ax.set(xticks=x, xticklabels=[r[key] for r in rows],
           xlabel=xlabel, ylabel=ylabel, ylim=ylim)
    ax.yaxis.set_major_formatter(formatter)
    ax.legend(loc="upper left", ncol=2)
    save(fig, filename, note)

def throughput():
    bars(read("training_throughput.csv"), "context_length",
         ["CPU", "MPS"], ["cpu_tokens_per_second", "mps_tokens_per_second"],
         "CPU vs. MPS training throughput", "Apple M4 · FP32 · batch size 8 · four layers",
         "Context length (tokens)", "Training tokens / second", "02_training_throughput",
         "Initial exploratory run; these measurements are not repeated-run medians.",
         FuncFormatter(lambda v, _: f"{v/1000:.0f}k"), (0, 112000),
         lambda v: f"{v/1000:.1f}k")

def kv_cache():
    bars(read("kv_speedup.csv"), "prompt_length",
         ["CPU", "MPS"], ["cpu_median_paired_speedup", "mps_median_paired_speedup"],
         "Dynamic KV cache speedup", "Median paired speedup · five repeats · 32 new tokens · batch size 1",
         "Prompt length (tokens)", "Speedup over uncached generation", "03_kv_cache_speedup",
         "Context limit: 128 tokens. The 112-token prompt triggers cache rebuilding.",
         FuncFormatter(lambda v, _: f"{v:g}×"), (0, 5.5),
         lambda v: f"{v:.2f}×")

def arithmetic():
    rows = read("arithmetic_learning.csv")
    gen = read("arithmetic_generalization.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios":[1.08,1]})
    fig.subplots_adjust(left=.085, right=.965, bottom=.20, top=.73, wspace=.32)
    fig.text(.085,.955,"Arithmetic learning and generalization",fontsize=19,weight="bold",va="top")
    fig.text(.085,.895,"796,928 parameters per model · trained only on two-digit addition",fontsize=10.5,color=MUTED,va="top")
    for ax in (a,b):
        style(ax)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylim(0,118)
        ax.set_yticks([0,25,50,75,100])
    a.set_title("A  |  Variable-width learning", loc="left", fontsize=12, weight="bold", pad=9)
    x=col(rows,"epoch")
    for key,label,color in [("normal_accuracy_pct","Normal",BLUE),("reversed_accuracy_pct","Reversed",ORANGE)]:
        y=col(rows,key)
        a.plot(x,y,color=color,label=label,linewidth=2.2,marker="o",markersize=2.8)
    for ep,color,offset in [(6,ORANGE,(-8,12)),(14,BLUE,(7,-21))]:
        a.scatter([ep],[100],s=55,color=color,zorder=4,edgecolor="white",linewidth=1)
        a.annotate(f"Epoch {ep}",(ep,100),xytext=offset,textcoords="offset points",color=color,fontsize=9,weight="bold")
    a.set(xlabel="Epoch",ylabel="Validation exact-answer accuracy",xlim=(-.4,30.5),
          xticks=[0,5,10,15,20,25,30])
    a.legend(loc="lower right", fontsize=9)
    b.set_title("B  |  Fixed-width test results", loc="left", fontsize=12, weight="bold", pad=9)
    xx=np.arange(len(gen))
    for j,(key,label,color) in enumerate([("normal_correct","Normal",BLUE),("reversed_correct","Reversed",ORANGE)]):
        vals=100*col(gen,key)/col(gen,"total")
        bars=b.bar(xx+(j-.5)*.34,vals,width=.30,color=color,label=label)
        b.bar_label(bars,labels=[f"{v:g}%" for v in vals],padding=4,fontsize=9)
    b.set(xticks=xx,xticklabels=["Two-digit\ntest","Three-digit\ntest","Truncated\naddition"],
          ylabel="Exact-match accuracy")
    b.legend(loc="upper center", bbox_to_anchor=(.5,1.01), ncol=2, fontsize=9)
    fig.text(.085,.052,"Truncated addition checks (a mod 100) + (b mod 100), not the true three-digit sum.",fontsize=9,color=MUTED)
    fig.text(.085,.028,"One training run per representation; 813 two-digit and 1,000 three-digit test examples.",fontsize=9,color=MUTED)
    for ext in ("png","svg"):
        fig.savefig(OUT/f"04_arithmetic_generalization.{ext}",dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    loss()
    throughput()
    kv_cache()
    arithmetic()
    print(f"Saved 4 figures in PNG and SVG to {OUT}")
