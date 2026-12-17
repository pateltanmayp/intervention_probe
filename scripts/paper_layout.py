"""Fixed-size paper figures: the page keeps its size and the white margins around what is drawn keep theirs, whatever
the fonts, so the crops in the paper's LaTeX stay valid when a figure is regenerated."""
import subprocess
import tempfile

import matplotlib.pyplot as plt
import numpy as np


def fit(fig, place, page, ink):
    """Lays the axes out with place(left, right, top, bottom) (pt from the page's top-left corner), moving those
    edges until the drawn (non-white) part of the saved PDF, as poppler renders it, leaves the white margins ink
    (l, r, t, b pt)."""
    target = np.array([ink[0], page[0] - ink[1], ink[2], page[1] - ink[3]])
    edges = target + [30, -30, 30, -30]   # start inside the margins: nothing drawn off the page, so measured fully
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(10):
            place(*edges)
            fig.savefig(f"{tmp}/f.pdf")
            subprocess.run(["pdftoppm", "-r", "600", "-gray", "-singlefile", f"{tmp}/f.pdf", f"{tmp}/f"], check=True)
            y, x = np.where(plt.imread(f"{tmp}/f.pgm") < 250)
            got = np.array([x.min(), x.max() + 1, y.min(), y.max() + 1]) * 72 / 600
            edges += target - got
    assert np.abs(target - got).max() < 0.15, got


def rect(page, left, right, top, bottom):
    """Figure-fraction [left, bottom, width, height] of a box given in pt from the page's top-left corner."""
    return [left / page[0], 1 - bottom / page[1], (right - left) / page[0], (bottom - top) / page[1]]


def page_figure(page):
    """Figure of page = (w, h) pt with one axes, to be laid out by fit."""
    fig = plt.figure(figsize=(page[0] / 72, page[1] / 72))
    return fig, fig.add_axes([0, 0, 1, 1])


def paper_axes(page, left, right, top, bottom):
    """Figure of page = (w, h) pt with one axes whose edges are at fixed pt from the page's top-left corner, top and
    right spines hidden."""
    fig = plt.figure(figsize=(page[0] / 72, page[1] / 72))
    ax = fig.add_axes(rect(page, left, right, top, bottom))
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax
