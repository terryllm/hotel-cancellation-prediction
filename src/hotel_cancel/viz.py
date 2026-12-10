"""Shared matplotlib style: clean axes, light grid, direct labels (Tufte / Kosslyn)."""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.titlecolor": C.INK, "axes.labelcolor": C.INK,
        "xtick.color": C.INK, "ytick.color": C.INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#dcdcd4",
        "axes.grid": True, "grid.color": "#e6e6de", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
        "ytick.major.size": 0, "xtick.major.size": 0,
    })


def save(fig, name):
    C.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")


def pct(ax, axis="y"):
    f = mpl.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def update_results(section: str, values: dict):
    """Collect headline numbers in results/metrics.json so README numbers are traceable."""
    C.RESULTS_DIR.mkdir(exist_ok=True)
    path = C.RESULTS_DIR / "metrics.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = values
    path.write_text(json.dumps(data, indent=2, default=float))
