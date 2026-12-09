"""Turn results into markdown tables and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import drawdown  # noqa: E402

PCT = {"CAGR", "Gross CAGR", "Volatility", "Max drawdown", "Cost drag / yr", "Avg invested", "test_return"}
TIMES = {"Turnover / yr"}
INTS = {"days", "missing_after_listing", "non_positive", "big_jumps"}


def _fmt(col: str, v) -> str:
    if isinstance(v, str):
        return v
    if v is None or v != v:
        return "n/a"
    if col in INTS:
        return str(int(v))
    if col in PCT or col == "move":
        return f"{v:.1%}"
    if col in TIMES:
        return f"{v:.1f}x"
    if isinstance(v, int | float):
        return f"{v:.2f}"
    return str(v)


def to_markdown(df: pd.DataFrame, index_name: str = "") -> str:
    """A small markdown table writer, so the project doesn't need the ``tabulate`` package."""
    cols = list(df.columns)
    head = "| " + " | ".join([index_name, *cols]) + " |"
    sep = "|---" + "|---:" * len(cols) + "|"
    rows = ["| " + " | ".join([str(idx), *(_fmt(c, row[c]) for c in cols)]) + " |" for idx, row in df.iterrows()]
    return "\n".join([head, sep, *rows])


def plot_equity(curves: dict[str, pd.Series], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, r in curves.items():
        ax.plot((1 + r).cumprod(), label=name, linewidth=1.3)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("Growth of 1 rupee (log scale)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_drawdowns(curves: dict[str, pd.Series], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, r in curves.items():
        ax.plot(drawdown(r) * 100, label=name, linewidth=1.1)
    ax.set_title(title)
    ax.set_ylabel("Below previous peak (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
