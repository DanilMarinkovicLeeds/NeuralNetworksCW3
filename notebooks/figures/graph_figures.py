"""Small graph pictures used in notebook_three.ipynb, drawn in the style of gnn_training_animation.py.

Run from this folder:  python graph_figures.py
Writes train_graph.png (the first training graph of the animation) and path_graph.png (the 3-node graph
of the Softmask steps) and lookup_graph.png (the graph of the attention interactive).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

CLASS_COL = ["#8E44AD", "#2E9E4F"]  # class A purple, class B green (as in the animation)
NEUTRAL = "#3B6FB6"
QUERY_COL = "#D9822B"
EDGE = "#6f6f6f"
GLOW = "#F0B800"   # "look here" colour of the animation
MUTED = "#3a3a3a"


def draw(path, pos, edges, node_cols, r=0.2, pad=0.12, labels=None, fontsize=11, scale=1.25,
         edge_style=None, highlight=(), row_labels=(), pad_left=0.0):
    """Draw a graph. edge_style overrides the look of the plain edges; highlight edges are drawn on top in GLOW."""
    pos = np.asarray(pos, dtype=float)
    labels = labels or [str(n + 1) for n in range(len(pos))]
    edge_style = edge_style or dict(color=EDGE, lw=2.2)
    x0, y0 = pos.min(0) - r - pad
    x1, y1 = pos.max(0) + r + pad
    x0 -= pad_left
    fig = plt.figure(figsize=((x1 - x0) * scale, (y1 - y0) * scale), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    for i, j in edges:
        ax.plot(*pos[[i, j]].T, zorder=1, solid_capstyle="round", **edge_style)
    for i, j in highlight:
        ax.plot(*pos[[i, j]].T, color=GLOW, lw=3.2, zorder=2, solid_capstyle="round")
    for n, (x, y) in enumerate(pos):
        ax.add_patch(Circle((x, y), r, fc=node_cols[n], ec="white", lw=1.5, zorder=3))
        ax.text(x, y, labels[n], ha="center", va="center", color="white", weight="bold", fontsize=fontsize, zorder=4)
    for y, s in row_labels:
        ax.text(x0 + 0.05, y, s, ha="left", va="center", color=MUTED, fontsize=fontsize, weight="bold")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# First training graph of the animation (same layout and classes as TRAIN in gnn_training_animation.py).
draw("train_graph.png",
     pos=[[-1.0, 0.55], [-1.0, -0.55], [-0.35, 0.0], [0.35, 0.0], [1.0, 0.55], [1.0, -0.55]],
     edges=[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)],
     node_cols=[CLASS_COL[c] for c in (0, 0, 0, 1, 1, 1)])

# 3-node graph for the Softmask steps: node 2 is connected to nodes 1 and 3.
draw("path_graph.png",
     pos=[[0.0, 0.0], [0.8, 0.0], [1.6, 0.0]],
     edges=[(0, 1), (1, 2)],
     node_cols=[NEUTRAL] * 3)

# Graph of the attention interactive (DictionaryLookup of Brody et al.): 10 keys on top, 10 queries below.
# Every query is connected to every key (thin grey). The key each query should attend to is highlighted.
K, DX, DY = 10, 0.62, 1.4
draw("lookup_graph.png",
     pos=[[DX * i, DY] for i in range(K)] + [[DX * i, 0.0] for i in range(K)],
     edges=[(q, k) for q in range(K, 2 * K) for k in range(K)],
     node_cols=[NEUTRAL] * K + [QUERY_COL] * K,
     labels=[f"$k_{{{i}}}$" for i in range(K)] + [f"$q_{{{i}}}$" for i in range(K)],
     fontsize=10, scale=0.8, r=0.22,
     edge_style=dict(color="#b5b5b5", lw=0.8),
     highlight=[(K + i, i) for i in range(K)],
     row_labels=[(DY, "Keys"), (0.0, "Queries")], pad_left=1.15)
