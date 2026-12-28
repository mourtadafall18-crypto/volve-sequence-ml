"""Planches de diagraphies interpretees (S8-S9)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KIND_COLORS = {"SB": "#D85A30", "TS": "#888780", "MFS": "#534AB7"}
TRACT_COLORS = {"LST": "#EF9F27", "TST": "#5DCAA5", "HST": "#85B7EB"}


def well_panel(df: pd.DataFrame, surfaces: pd.DataFrame | None = None,
               tracts: pd.DataFrame | None = None, facies_col: str | None = None,
               title: str = "", path: str | None = None):
    tracks = ["GR", "TREND", "INPEFA"] + ([facies_col] if facies_col else []) + ["CORTEGES"]
    fig, axes = plt.subplots(1, len(tracks), figsize=(2.2 * len(tracks), 9), sharey=True)
    z = df.index.values
    gr = df["GR_N"] if "GR_N" in df else df["GR"]

    axes[0].plot(gr, z, color="#BA7517", lw=0.8)
    axes[0].set_xlabel("GR (API)")
    if "TREND" in df:
        axes[1].plot(df["TREND"], z, color="k", lw=0.8)
        axes[1].axvline(0, color="grey", lw=0.5)
    axes[1].set_xlabel("Tendance (+ cloche)")
    if "INPEFA" in df:
        axes[2].plot(df["INPEFA"], z, color="#534AB7", lw=0.8)
    axes[2].set_xlabel("INPEFA")

    if facies_col:
        ax = axes[3]
        codes = pd.Categorical(df[facies_col])
        cmap = plt.get_cmap("tab10", len(codes.categories))
        ax.imshow(codes.codes[:, None], aspect="auto", cmap=cmap, interpolation="nearest",
                  extent=[0, 1, z.max(), z.min()])
        ax.set_xticks([])
        ax.set_xlabel(facies_col)

    ax = axes[-1]
    if tracts is not None:
        for _, t in tracts.iterrows():
            ax.axhspan(t.depth_top, t.depth_base,
                       color=TRACT_COLORS.get(t.tract.rstrip("?"), "#eee"), alpha=0.6)
            ax.text(0.5, (t.depth_top + t.depth_base) / 2, t.tract, ha="center", va="center", fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel("Corteges")

    if surfaces is not None:
        for _, s in surfaces.iterrows():
            for a in axes:
                a.axhline(s.depth, color=KIND_COLORS.get(s.kind, "k"), lw=0.9, ls="--",
                          alpha=0.4 + 0.6 * float(s.get("confidence", 1)))
            axes[0].text(axes[0].get_xlim()[1], s.depth, f" {s.kind}", fontsize=7,
                         color=KIND_COLORS.get(s.kind, "k"), va="center")

    axes[0].set_ylim(z.max(), z.min())  # profondeur croissante vers le bas
    axes[0].set_ylabel("Profondeur (m)")
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def confusion_heatmap(cm: pd.DataFrame, path: str | None = None):
    norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set_xlabel("Predit")
    ax.set_ylabel("Reel")
    fig.colorbar(im, label="Proportion par classe reelle")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
