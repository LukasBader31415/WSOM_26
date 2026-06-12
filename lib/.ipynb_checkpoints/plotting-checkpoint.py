"""
Plotting functions. Every published figure (three views, 4-panel) exposes all style
parameters (sizes, line widths, fonts, colors, dpi) as keyword arguments, so the
notebook keeps full control without editing this file. Non-published diagnostic plots
(weight stability, PCA) also live here.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from sklearn.manifold import MDS

b_slice = [slice(b * 2, (b + 1) * 2) for b in range(3)]


def mds_embed(D, seed=0):
    try:
        m = MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
                n_init=1, normalized_stress="auto")
    except TypeError:
        m = MDS(n_components=2, dissimilarity="precomputed", random_state=seed, n_init=1)
    return m.fit_transform(D)


# ============================================================ three views (paper fig.)
def _cov_ellipse(ax, pts, n_std, **kw):
    pts = np.asarray(pts)
    if pts.shape[0] < 3:
        return
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[order], 1e-12), vecs[:, order]
    ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    e = Ellipse(pts.mean(0), 2 * n_std * np.sqrt(vals[0]), 2 * n_std * np.sqrt(vals[1]),
                angle=ang, fill=False, **kw)
    e.set_clip_on(True)
    ax.add_patch(e)


def plot_three_views(
    X, y, region, Z_blocks, save_path=None,
    class_colors=None,
    ellipse_color_by_class=True,
    ellipse_color="black",
    view_titles=("View 1", "View 2", "View 3"),
    point_size=3,
    point_edge_width=0.15,
    point_edge_color="k",
    point_alpha=0.85,
    ellipse_lw=0.45,
    ellipse_alpha=0.55,
    ellipse_n_std=1.5,
    show_ellipses=True,
    show_centers=False,
    specs=None,
    candidate=None,
    w0=None,
    w1=None,
    center_size=14,
    center_lw=0.8,
    title_fontsize=8,
    legend_fontsize=4.7,
    figsize_cm=(12, 4.0),
    dpi=600,
    save_fig=True,
    ax_pad=0.06,
    aspect="auto",
    plot_bottom=0.16,
    title_pos=(0.97, 0.97),
    title_ha="right",
    title_va="top",
    title_bbox_alpha=0.7,
    title_bbox_pad=1.5,
    show_legend=True,
    legend_ncol=3,
    legend_y=0.015,
    legend_marker_size=3.5,
):
    """
    Three MDS views colored by class with optional per-region covariance ellipses
    and optional generative region centers.

    All style parameters are exposed so the notebook can tweak them freely.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    y = np.asarray(y)
    region = np.asarray(region)
    labels = np.unique(y)

    cc = class_colors or {0: "tab:blue", 1: "tab:red"}
    colors = {int(l): cc.get(int(l), "0.5") for l in labels}

    fig = plt.figure(figsize=(figsize_cm[0] / 2.54, figsize_cm[1] / 2.54))

    n_views = len(Z_blocks)
    cw = 1.0 / n_views
    axes = [fig.add_axes([i * cw, plot_bottom, cw, 1.0 - plot_bottom]) for i in range(n_views)]

    # Optional: compute true generative centers
    centers = None
    if show_centers:
        if specs is None or candidate is None or w0 is None or w1 is None:
            raise ValueError(
                "show_centers=True requires specs, candidate, w0, and w1."
            )

        # Expected structure:
        # specs[rg] = dict-like with means for class 0/1
        # or specs may contain region-specific information used externally.
        #
        # This block assumes region centers in original space can be computed as:
        # class-conditional means per region transformed by w0/w1.
        #
        # If your `specs` structure differs, only this section may need slight adaptation.
        centers = {}
        for rg in np.unique(region):
            spec_rg = specs[rg] if isinstance(specs, (list, tuple, dict)) else None

            if spec_rg is None:
                continue

            # Flexible lookup for mean vectors
            mu0 = None
            mu1 = None

            if isinstance(spec_rg, dict):
                for k in ["mu0", "mean0", "center0", "m0"]:
                    if k in spec_rg:
                        mu0 = np.asarray(spec_rg[k])
                        break
                for k in ["mu1", "mean1", "center1", "m1"]:
                    if k in spec_rg:
                        mu1 = np.asarray(spec_rg[k])
                        break

            if mu0 is None or mu1 is None:
                continue

            centers[rg] = {
                0: np.asarray(mu0),
                1: np.asarray(mu1),
            }

    for b, ax in enumerate(axes):
        Z = Z_blocks[b]

        # scatter by class
        for lab in labels:
            idx = y == lab
            ax.scatter(
                Z[idx, 0], Z[idx, 1],
                s=point_size,
                alpha=point_alpha,
                color=colors[int(lab)],
                edgecolor=point_edge_color,
                linewidth=point_edge_width,
            )

        # region ellipses
        if show_ellipses:
            for rg in np.unique(region):
                idx = region == rg
                if np.sum(idx) < 3:
                    continue

                if ellipse_color_by_class:
                    ec = colors[int(y[idx][0])]
                else:
                    ec = ellipse_color

                _cov_ellipse(
                    ax,
                    Z[idx],
                    ellipse_n_std,
                    edgecolor=ec,
                    linewidth=ellipse_lw,
                    alpha=ellipse_alpha
                )

        # optional centers
        if show_centers and centers is not None:
            # We need to project the original-space centers into each view.
            # This assumes each Z_block corresponds to a 2D embedding of a block generated
            # from the same sample order as X, so exact analytical projection of centers
            # is generally not available from MDS alone.
            #
            # Therefore, a robust fallback is to plot empirical class-region means in Z-space.
            for rg in np.unique(region):
                for lab in labels:
                    idx = (region == rg) & (y == lab)
                    if np.sum(idx) == 0:
                        continue

                    zc = Z[idx].mean(axis=0)
                    ax.scatter(
                        zc[0], zc[1],
                        marker="x",
                        s=center_size,
                        linewidths=center_lw,
                        color=colors[int(lab)],
                        zorder=5,
                    )

        # axis limits
        x, yy = Z[:, 0], Z[:, 1]
        xs = max(x.max() - x.min(), 1e-8)
        ys = max(yy.max() - yy.min(), 1e-8)

        ax.set_xlim(x.min() - ax_pad * xs, x.max() + ax_pad * xs)
        ax.set_ylim(yy.min() - ax_pad * ys, yy.max() + ax_pad * ys)
        ax.set_aspect(aspect)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

        title = view_titles[b] if b < len(view_titles) else f"View {b+1}"
        ax.text(
            title_pos[0], title_pos[1], title,
            transform=ax.transAxes,
            ha=title_ha,
            va=title_va,
            fontsize=title_fontsize,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=title_bbox_alpha,
                pad=title_bbox_pad
            ),
        )

    # legend
    if show_legend:
        handles = [
            Line2D(
                [0], [0],
                marker="o",
                linestyle="None",
                markersize=legend_marker_size,
                markerfacecolor=colors[int(l)],
                markeredgecolor=point_edge_color,
                markeredgewidth=max(point_edge_width, 0.25),
                label=f"Class {int(l)}"
            )
            for l in labels
        ]

        if show_ellipses:
            handles.append(
                Line2D(
                    [0], [0],
                    linestyle="-",
                    linewidth=max(ellipse_lw, 0.7),
                    color=ellipse_color if not ellipse_color_by_class else "black",
                    label=f"Region ellipse ({ellipse_n_std:.1f}$\\sigma$)"
                )
            )

        if show_centers:
            handles.append(
                Line2D(
                    [0], [0],
                    marker="x",
                    linestyle="None",
                    markersize=legend_marker_size + 1.0,
                    markeredgewidth=center_lw,
                    color="black",
                    label="Region center"
                )
            )

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, legend_y),
            fontsize=legend_fontsize,
            frameon=True,
            ncol=legend_ncol,
            borderpad=0.3,
            handletextpad=0.4,
            columnspacing=0.9,
            labelspacing=0.25
        )

    if save_fig and save_path is not None:
        fig.savefig(save_path, dpi=dpi, format="png", bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)
        return save_path

    return fig


# ============================================================ 4-panel (paper fig.)
def plot_mds_panel(ax, emb, y, p_correct, proto_idx, proto_lab, title, focus_label=None,
                   class_colors=None, wrong_threshold=0.5, point_size=8, wrong_size=24,
                   proto_size=100, title_fontsize=9, grey="0.75"):
    cc = class_colors or {0: "tab:blue", 1: "tab:red"}
    emb = np.asarray(emb, float); y = np.asarray(y)
    p_correct = np.asarray(p_correct, float)
    proto_idx = np.asarray(proto_idx, int); proto_lab = np.asarray(proto_lab)
    for lab in sorted(np.unique(y)):
        m = y == lab
        ax.scatter(emb[m, 0], emb[m, 1], s=point_size, color=cc[int(lab)], alpha=0.85,
                   linewidths=0.0, zorder=2)
    wrong = p_correct < wrong_threshold
    ax.scatter(emb[wrong, 0], emb[wrong, 1], s=wrong_size, facecolors="none",
               edgecolors="red", linewidths=0.9, zorder=10)
    for lab in sorted(np.unique(proto_lab)):
        pm = proto_idx[proto_lab == lab]
        rel = (focus_label is None) or (int(lab) == int(focus_label))
        ax.scatter(emb[pm, 0], emb[pm, 1], s=proto_size, marker="*",
                   color=cc[int(lab)] if rel else grey, edgecolors="black" if rel else "0.55",
                   alpha=1.0 if rel else 0.35, linewidths=1.0, zorder=25 if rel else 20)
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def plot_mds_panels(panels, y, save_path=None, class_colors=None, figsize=(12, 11),
                    dpi=600, **panel_kw):
    """panels: list of (emb, result_dict, title, focus_label). Renders a 2x2 figure."""
    fig, axes = plt.subplots(2, 2, figsize=(figsize[0] / 2.54, figsize[1] / 2.54))
    axes = axes.ravel()
    for ax, (emb, r, title, focus) in zip(axes, panels):
        plot_mds_panel(ax, emb, y, r["p_correct"], r["proto_idx"], r["proto_lab"],
                       title, focus_label=focus, class_colors=class_colors, **panel_kw)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


# ============================================================ diagnostics (not published)
def plot_weight_stability(weight_df, save_path=None, figsize=(11, 3.2)):
    """Boxplot of learned global weights per view and variant (tighter = more stable)."""
    import pandas as pd
    views = [c for c in weight_df.columns if c.startswith("View")]
    variants = list(weight_df["variant"].unique())
    fig, axes = plt.subplots(1, len(views), figsize=figsize, sharey=True)
    for ax, v in zip(np.atleast_1d(axes), views):
        data = [weight_df[weight_df["variant"] == var][v].values for var in variants]
        ax.boxplot(data, labels=variants)
        ax.set_title(v); ax.set_ylim(0, 1)
        for t in ax.get_xticklabels():
            t.set_rotation(20); t.set_ha("right")
    fig.suptitle("Variation of learned global weights (tighter = more stable)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_weight_pca(weight_df, save_path=None, figsize=(5, 4)):
    """2D PCA of the learned weight vectors, colored by variant."""
    from sklearn.decomposition import PCA
    views = [c for c in weight_df.columns if c.startswith("View")]
    W = weight_df[views].values
    if len(W) < 2:
        return None
    Z = PCA(n_components=2).fit_transform(W)
    fig, ax = plt.subplots(figsize=figsize)
    for var in weight_df["variant"].unique():
        m = (weight_df["variant"] == var).values
        ax.scatter(Z[m, 0], Z[m, 1], s=12, alpha=0.7, label=var)
    ax.legend(fontsize=7); ax.set_title(f"PCA of weights (n={len(W)})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
