"""Animated GIF showing how node embeddings change while a GCN is trained.

The story told by the animation:
  1. The task: node classification (is each node class A or class B?).
  2. What a node embedding is. A vector of numbers describing the node (here: which class it
     is) that becomes a column of colours, then the matrix H_0.
  3. The GCN as a machine with learnable weights Omega_0, Omega_1. The training graph goes in and
     each epoch does a forward pass (h_0 -> h_1 -> h_2, UDL notation), computes the loss and updates
     the weights of both layers, so the colours of h_1 and h_2 change. The first time,
     the animation zooms into layer 1 to show what "mixing neighbours" means for one node.
  4. With the weights frozen, an unseen test graph goes in and one forward pass
     activates its embeddings and classifies its nodes.

All numbers shown are real. A tiny 2-layer GCN (as in UDL 13.4) is trained with plain
gradient descent in numpy on a training set of four small toy graphs.

Usage:
    python notebooks/figures/gnn_training_animation.py                   # writes the GIF
    python notebooks/figures/gnn_training_animation.py --embed           # + puts it in notebook_three (own cell)
    python notebooks/figures/gnn_training_animation.py --preview 10 200  # saves single frames as PNG
"""

import argparse
import base64
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colormaps, colors  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
GIF_PATH = HERE / "gnn_training_animation.gif"
NOTEBOOK = HERE.parent / "notebook_three.ipynb"
CELL_ID = "c4a54339"  # the "First we start by defining a graph neural network" cell
GIF_CELL_ID = "gnn-train-anim"
OLD_VIDEO_CELL_ID = "gnn-train-video"  # removed if present (the animation was briefly a video)
ATTACHMENT_NAME = "gnn_training_animation.gif"

FPS = 10

# ----------------------------------------------------------------------------- style
# Every role has its own colour, so no colour means two things.
CLASS_COL = [colors.to_rgba("#8E44AD"), colors.to_rgba("#2E9E4F")]  # class A purple, class B green
CMAP = colors.LinearSegmentedColormap.from_list(                    # embedding values: light -> dark blue
    "emb", colormaps["Blues"](np.linspace(0.12, 0.92, 256)))
WCMAP = colormaps["RdBu_r"]                                          # weights (negative blue, positive red)
GREY = colors.to_rgba("#bdbdbd")      # embedding cell that has not been computed yet
UNKNOWN = colors.to_rgba("#7f7f7f")   # node whose label is unknown
GLOW = "#F0B800"                      # "look here" (active layer, highlighted node, loss arrow)
HL_BG = "#FFE58A"                     # highlighter behind changed numbers
UPDATE_COL = "#D81B60"                # weight update (backprop)
LOCK_COL = "#546E7A"                  # frozen weights
EMPH = "#C62828"                      # key message words
INK = "#111111"
MUTED = "#3a3a3a"
EDGE = "#6f6f6f"
MACHINE_BG = "#E9EDF3"                # a light "glass box": we can look inside the model
MACHINE_EC = "#A9B3C1"
LAYER_BG = "#30333b"                  # layer boxes; the layer-1 close-up uses the same background

FS_TITLE, FS_CAP, FS_LABEL, FS_SMALL = 25, 17, 15, 13

# ----------------------------------------------------------------------------- toy data + model
rng = np.random.default_rng(7)

D0, D1, D2 = 5, 4, 2  # input features, hidden size, number of classes

MU = np.array([[1.0, 0.7, -0.5, 0.3, -0.8],
               [-0.7, -0.3, 0.8, -0.5, 0.7]])

TRAIN = dict(
    edges=[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)],
    y=np.array([0, 0, 0, 1, 1, 1]),
    pos=np.array([[-1.0, 0.55], [-1.0, -0.55], [-0.35, 0.0], [0.35, 0.0], [1.0, 0.55], [1.0, -0.55]]),
)
TEST = dict(
    edges=[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)],
    y=np.array([0, 0, 0, 1, 1]),  # hidden from the model, used only to check the toy works
    pos=np.array([[-1.05, 0.5], [-1.05, -0.5], [-0.35, 0.0], [0.4, 0.0], [1.2, 0.0]]),
)
for g in (TRAIN, TEST):
    g["n"] = len(g["y"])
    g["X"] = MU[g["y"]] + 0.6 * rng.standard_normal((g["n"], D0))
    A = np.eye(g["n"])  # A + I (self loops)
    for i, j in g["edges"]:
        A[i, j] = A[j, i] = 1.0
    d = A.sum(1) ** -0.5
    g["A_hat"] = d[:, None] * A * d[None, :]  # D^-1/2 (A+I) D^-1/2


# More training graphs: the GCN learns from a training set, not from one graph.
# Separate random generator, so TRAIN, TEST and the initial weights stay as they were.
_rng_set = np.random.default_rng(11)
EXTRA = [
    dict(edges=[(0, 1), (1, 2), (2, 3), (2, 4), (3, 4)],
         y=np.array([0, 0, 1, 1, 1]),
         pos=np.array([[-1.1, 0.0], [-0.4, 0.0], [0.3, 0.0], [1.0, 0.5], [1.0, -0.5]])),
    dict(edges=[(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (3, 4), (4, 5)],
         y=np.array([0, 0, 0, 0, 1, 1]),
         pos=np.array([[-1.1, 0.5], [-1.1, -0.5], [-0.4, -0.5], [-0.4, 0.5], [0.35, 0.0], [1.1, 0.0]])),
    dict(edges=[(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 5)],
         y=np.array([1, 1, 1, 0, 0, 0]),
         pos=np.array([[-1.1, 0.0], [-0.5, 0.5], [-0.5, -0.5], [0.2, 0.0], [0.9, 0.5], [0.9, -0.5]])),
]
for g in EXTRA:
    g["n"] = len(g["y"])
    g["X"] = MU[g["y"]] + 0.6 * _rng_set.standard_normal((g["n"], D0))
    A = np.eye(g["n"])
    for i, j in g["edges"]:
        A[i, j] = A[j, i] = 1.0
    d = A.sum(1) ** -0.5
    g["A_hat"] = d[:, None] * A * d[None, :]
GRAPHS = [TRAIN] + EXTRA            # the training set
N_SET = sum(g["n"] for g in GRAPHS)


def forward(g, W1, W2):
    Z1 = g["A_hat"] @ g["X"] @ W1
    H1 = np.maximum(Z1, 0.0)
    Z2 = g["A_hat"] @ H1 @ W2
    P = np.exp(Z2 - Z2.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return Z1, H1, P


def loss_and_grads(g, W1, W2):
    Z1, H1, P = forward(g, W1, W2)
    Y = np.eye(D2)[g["y"]]
    loss = -np.mean(np.log(P[np.arange(g["n"]), g["y"]]))
    dZ2 = (P - Y) / g["n"]
    AH1 = g["A_hat"] @ H1
    dW2 = AH1.T @ dZ2
    dH1 = g["A_hat"].T @ dZ2 @ W2.T
    dZ1 = dH1 * (Z1 > 0)
    dW1 = (g["A_hat"] @ g["X"]).T @ dZ1
    return loss, dW1, dW2


W1 = 0.6 * rng.standard_normal((D0, D1))
W2 = 0.6 * rng.standard_normal((D1, D2))
LR = 0.25
SNAP_EPOCHS = [0, 1, 5, 15, 40, 100, 250]
snaps = []
for epoch in range(SNAP_EPOCHS[-1] + 1):
    if epoch in SNAP_EPOCHS:
        per = [forward(g, W1, W2)[1:] for g in GRAPHS]                       # (H1, P) of every graph
        losses = [loss_and_grads(g, W1, W2)[0] for g in GRAPHS]
        accs = [int((P.argmax(1) == g["y"]).sum()) for (_, P), g in zip(per, GRAPHS)]
        snaps.append(dict(epoch=epoch, W1=W1.copy(), W2=W2.copy(), per=per,
                          H1=per[0][0], P=per[0][1], loss=losses[0], acc=accs[0],           # graph 1 only
                          set_loss=sum(l * g["n"] for l, g in zip(losses, GRAPHS)) / N_SET,  # whole set
                          set_acc=sum(accs)))
    # one epoch = one gradient step on the whole training set (every node of every graph)
    dW1 = np.zeros_like(W1)
    dW2 = np.zeros_like(W2)
    for g in GRAPHS:
        _, g1, g2 = loss_and_grads(g, W1, W2)
        dW1 += g1 * g["n"] / N_SET
        dW2 += g2 * g["n"] / N_SET
    W1 -= LR * dW1
    W2 -= LR * dW2

W1_final, W2_final = snaps[-1]["W1"], snaps[-1]["W2"]
_, TEST_H1, TEST_P = forward(TEST, W1_final, W2_final)

# colour scales (fixed for the whole animation, so a colour change is a real value change)
x_all = np.concatenate([g["X"] for g in GRAPHS] + [TEST["X"]])
NORM_X = colors.Normalize(x_all.min(), x_all.max())
NORM_H1 = colors.Normalize(0.0, max(max(h.max() for s in snaps for h, _ in s["per"]), TEST_H1.max()))
NORM_P = colors.Normalize(0.0, 1.0)
wmax = max(max(np.abs(s["W1"]).max(), np.abs(s["W2"]).max()) for s in snaps)
NORM_W = colors.Normalize(-wmax, wmax)


def cols(values, cmap, norm):
    """values (N, D) -> RGBA (N, D, 4)."""
    return cmap(norm(values))


def grey_like(n, d):
    return np.broadcast_to(np.array(GREY), (n, d, 4)).copy()


def lerp(a, b, p):
    return (1 - p) * np.asarray(a) + p * np.asarray(b)


def ease(p):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0, 1))


def plateau(p, edge=0.15):
    """0 -> 1 quickly, stays at 1, back to 0 at the end."""
    return float(np.clip(min(p / edge, (1 - p) / edge), 0, 1))


def pred_colour(P):
    """Grey when unsure, the class colour when confident."""
    out = []
    for p in P:
        k = int(p.argmax())
        conf = abs(p[0] - p[1])
        out.append(lerp(GREY, CLASS_COL[k], conf))
    return np.array(out)


def luminance(c):
    r, g, b = colors.to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# ----------------------------------------------------------------------------- drawing helpers
FIG_W, FIG_H = 16.0, 9.4  # data units
PX = 60                   # pixels per data unit (960 x 564 px)
fig = plt.figure(figsize=(12.8, 7.52), dpi=75)
ax = fig.add_axes([0, 0, 1, 1])


def setup_axes():
    ax.clear()
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")


def text(x, y, s, size=FS_LABEL, alpha=1.0, color=INK, **kw):
    if alpha <= 0.01:
        return None
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=size, color=color, alpha=alpha, **kw)


def text_width(s, size, weight="normal"):
    t = ax.text(0, 0, s, fontsize=size, weight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / PX
    t.remove()
    return w


_MARK = re.compile(r"(\*\*.+?\*\*|!!.+?!!)")


_space_w = {}


def space_width(size):
    if size not in _space_w:
        _space_w[size] = text_width("a a", size) - text_width("aa", size)
    return _space_w[size]


def rich(x, y, s, size=FS_CAP, alpha=1.0, color=MUTED, ha="center", emph=EMPH, strong=None):
    """One line of text with **bold** and !!bold, emphasised!! parts. `s` may also be a list of
    (text, colour, weight) parts. y is the vertical centre of the line."""
    if alpha <= 0.01:
        return
    if strong is None:
        strong = INK if color in (MUTED, INK) else color
    if isinstance(s, str):
        parts = []
        for tok in _MARK.split(s):
            if not tok:
                continue
            if tok.startswith("**"):
                parts.append((tok[2:-2], strong, "bold"))
            elif tok.startswith("!!"):
                parts.append((tok[2:-2], emph, "bold"))
            else:
                parts.append((tok, color, "normal"))
    else:
        parts = s
    renderer = fig.canvas.get_renderer()
    y_base = y - 0.0075 * size
    sp = space_width(size)
    objs, widths = [], []
    for t, c, w in parts:
        # matplotlib ignores leading/trailing spaces when measuring, so count them by hand
        lead, trail = len(t) - len(t.lstrip(" ")), len(t) - len(t.rstrip(" "))
        core = t.strip(" ")
        o = ax.text(0, y_base, core, fontsize=size, color=c, weight=w, alpha=alpha, ha="left", va="baseline",
                    zorder=6) if core else None
        cw = o.get_window_extent(renderer).width / PX if core else 0.0
        objs.append((o, lead * sp))
        widths.append(lead * sp + cw + trail * sp)
    x0 = x - sum(widths) / 2 if ha == "center" else x
    for (o, lead), w in zip(objs, widths):
        if o is not None:
            o.set_x(x0 + lead)
        x0 += w


def draw_graph(g, cx, cy, scale, node_cols, alpha=1.0, r=0.22, labels=True, qmarks=False,
               highlight=None, label_size=None, edge_col=EDGE, node_ec="white"):
    pos = g["pos"] * scale + np.array([cx, cy])
    if alpha <= 0.01:
        return pos
    for i, j in g["edges"]:
        ax.plot(*pos[[i, j]].T, color=edge_col, lw=2.2, alpha=alpha, zorder=1)
    for n, (x, y) in enumerate(pos):
        if highlight is not None and n == highlight[0] and highlight[1] > 0.01:
            ax.add_patch(Circle((x, y), r * 1.55, fc="none", ec=GLOW, lw=4, alpha=alpha * highlight[1], zorder=2))
        ax.add_patch(Circle((x, y), r, fc=node_cols[n], ec=node_ec, lw=1.5, alpha=alpha, zorder=3))
        if labels:
            label = "?" if qmarks else str(n + 1)
            tc = INK if luminance(node_cols[n]) > 0.6 else "white"
            text(x, y, label, size=label_size or max(9, 40 * r), alpha=alpha, color=tc, weight="bold", zorder=4)
    return pos


def draw_graph_clipped(clip, *args, **kw):
    """draw_graph, but only the part inside clip = (x0, y0, x1, y1) is visible.
    Used to make a graph slide into / out of the GCN box as if it passes through its wall."""
    before = set(ax.get_children())
    draw_graph(*args, **kw)
    x0, y0, x1, y1 = clip
    box = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData)
    for a in ax.get_children():
        if a not in before:
            a.set_clip_on(True)
            a.set_clip_path(box)


def draw_matrix(x0, y_top, C, cell, gap=0.1, alpha=1.0, numbers=None, num_alpha=0.0, col_alpha=None,
                ec="white", lw=1.2):
    """C: (N, D, 4) colours. Column n is node n, drawn top to bottom. Returns column centres."""
    n_nodes, dim = C.shape[:2]
    centres = []
    for n in range(n_nodes):
        a_col = alpha * (1.0 if col_alpha is None else col_alpha[n])
        x = x0 + n * (cell + gap)
        centres.append(x + cell / 2)
        if a_col <= 0.01:
            continue
        for d in range(dim):
            y = y_top - (d + 1) * cell
            ax.add_patch(Rectangle((x, y), cell, cell, fc=C[n, d], ec=ec, lw=lw, alpha=a_col, zorder=3))
            if numbers is not None and num_alpha > 0.01:
                text(x + cell / 2, y + cell / 2, f"{numbers[n, d]:+.1f}", size=FS_SMALL + 1,
                     alpha=a_col * num_alpha, color=INK, zorder=4)
    return np.array(centres)


def matrix_width(n_nodes, cell, gap=0.1):
    return n_nodes * cell + (n_nodes - 1) * gap


def arrow(x0, y0, x1, y1, color=MUTED, lw=2.0, alpha=1.0, ms=18):
    """Always a straight arrow."""
    if alpha <= 0.01:
        return
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                 color=color, alpha=alpha, shrinkA=0, shrinkB=0, zorder=6))


def colourbar(x0, y0, w, h, alpha=1.0):
    if alpha <= 0.01:
        return
    steps = 40
    for i in range(steps):
        ax.add_patch(Rectangle((x0 + i * w / steps, y0), w / steps + 0.002, h, fc=CMAP(i / (steps - 1)),
                               ec="none", alpha=alpha, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec="#9a9a9a", lw=1, alpha=alpha, zorder=3))
    text(x0 - 0.12, y0 + h / 2, "Low", size=FS_SMALL, alpha=alpha, color=MUTED, ha="right")
    text(x0 + w + 0.12, y0 + h / 2, "High", size=FS_SMALL, alpha=alpha, color=MUTED, ha="left")
    text(x0 + w / 2, y0 + h + 0.25, "Embedding value", size=FS_SMALL, alpha=alpha, color=MUTED)


# the info box (epoch / loss / accuracy) has one fixed size that fits everything it ever shows
INFO_SETS = []
INFO_LINE_H, INFO_PAD = 0.55, 0.25
_info_w = None


def info_box(lines, x_right, y_top, alpha=1.0, hl=None):
    global _info_w
    if alpha <= 0.01:
        return None
    if _info_w is None:
        _info_w = max(text_width(l, FS_LABEL, "bold" if i == 0 else "normal")
                      for s in INFO_SETS for i, l in enumerate(s)) + 2 * INFO_PAD
    bw, bh = _info_w, 3 * INFO_LINE_H + INFO_PAD
    left, bottom = x_right - bw, y_top - bh
    ys = [y_top - INFO_PAD / 2 - INFO_LINE_H / 2 - i * INFO_LINE_H for i in range(3)]
    ax.add_patch(FancyBboxPatch((left, bottom), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f3f3f6", ec="#9a9aa8", lw=1.2, alpha=alpha, zorder=1))
    for i, (line, y) in enumerate(zip(lines, ys)):
        if hl is not None and hl[i] > 0.01:
            ax.add_patch(FancyBboxPatch((left + 0.08, y - INFO_LINE_H / 2 + 0.04), bw - 0.16, INFO_LINE_H - 0.08,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=HL_BG, ec="none",
                                        alpha=alpha * hl[i], zorder=2))
        text(left + INFO_PAD, y, line, size=FS_LABEL, alpha=alpha, ha="left", weight="bold" if i == 0 else "normal",
             zorder=4)
    return dict(left=left, right=x_right, top=y_top, bottom=bottom, ys=ys)


# ----------------------------------------------------------------------------- scene 1: the task
def render_task(alpha, p_test, p_hint, caption):
    text(8.0, 8.85, "The task: node classification", size=FS_TITLE, alpha=alpha, weight="bold")
    rich(8.0, 8.2, caption, alpha=alpha)
    for k, name in enumerate(["Class A", "Class B"]):
        ax.add_patch(Circle((6.4 + 2.1 * k, 7.4), 0.17, fc=CLASS_COL[k], ec="none", alpha=alpha, zorder=3))
        text(6.7 + 2.1 * k, 7.4, name, size=FS_LABEL, alpha=alpha, color=INK, ha="left", weight="bold")
    draw_graph(TRAIN, 4.0, 4.9, 1.6, [CLASS_COL[k] for k in TRAIN["y"]], alpha=alpha, r=0.34)
    text(4.0, 2.85, "Training graph", size=FS_LABEL + 2, alpha=alpha, weight="bold")
    text(4.0, 2.35, "Labels known, used for learning", size=FS_LABEL, alpha=alpha, color=MUTED)
    a = alpha * p_test
    arrow(6.3, 4.9, 9.4, 4.9, alpha=a, lw=2.5, color=INK)
    text(7.85, 5.3, "Then", size=FS_LABEL, alpha=a, color=MUTED)
    draw_graph(TEST, 11.9, 4.9, 1.6, [UNKNOWN] * TEST["n"], alpha=a, r=0.34, qmarks=True)
    text(11.9, 2.85, "New test graph", size=FS_LABEL + 2, alpha=a, weight="bold")
    text(11.9, 2.35, "Labels unknown, to be predicted", size=FS_LABEL, alpha=a, color=MUTED)
    a = alpha * p_hint
    if a > 0.01:
        ax.add_patch(FancyBboxPatch((1.25, 0.45), 13.5, 1.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#FDECEA", ec=EMPH, lw=2.5, alpha=a, zorder=0))
    rich(8.0, 1.35, "**Why a GCN?** Nodes of the same class tend to be !!connected!!,", alpha=a, color=INK)
    rich(8.0, 0.85, "so the !!neighbours!! of a node are a strong hint about its own class.", alpha=a, color=INK)


# ----------------------------------------------------------------------------- scene 2: embeddings
EMB_GRAPH = (3.1, 4.5, 1.75)  # cx, cy, scale
EMB_NODE = 4                  # node 5: it has a clear straight path to its column
COL_X, COL_TOP, COL_CELL = 6.9, 6.45, 0.7
MAT_X, MAT_GAP = 9.35, 0.15


def render_embed(alpha, p_graph, p_vec, p_colour, p_stack, caption):
    g = TRAIN
    node_cols = [CLASS_COL[k] for k in g["y"]]
    text(8.0, 8.85, "What is a node embedding?", size=FS_TITLE, alpha=alpha, weight="bold")
    rich(8.0, 8.2, caption, alpha=alpha)
    pos = draw_graph(g, *EMB_GRAPH, node_cols, alpha=alpha * p_graph, r=0.38, highlight=(EMB_NODE, p_vec))

    X = g["X"]
    white = np.ones((1, D0, 4))
    if p_vec > 0.01:
        a = alpha * p_vec
        C = lerp(white, cols(X[EMB_NODE:EMB_NODE + 1], CMAP, NORM_X), p_colour)
        draw_matrix(COL_X, COL_TOP, C, COL_CELL, alpha=a, numbers=X[EMB_NODE:EMB_NODE + 1],
                    num_alpha=float(np.clip(1 - 2.5 * p_colour, 0, 1)), ec="#9a9a9a")
        ax.add_patch(Rectangle((COL_X, COL_TOP - D0 * COL_CELL), COL_CELL, D0 * COL_CELL,
                               fc="none", ec=INK, lw=1.5, alpha=a, zorder=4))
        text(COL_X + COL_CELL / 2, COL_TOP + 0.4, rf"$h^{{({EMB_NODE + 1})}}_0$", size=24, alpha=a)
        text(COL_X + COL_CELL / 2, COL_TOP - D0 * COL_CELL - 0.4, r"$\in\mathbb{R}^5$", size=FS_LABEL + 2,
             alpha=a, color=MUTED)
        start, end = np.array(pos[EMB_NODE]), np.array([COL_X - 0.12, COL_TOP - 0.2 * D0 * COL_CELL])
        u = (end - start) / np.linalg.norm(end - start)
        arrow(*(start + u * 0.62), *end, color=GLOW, lw=3.5, alpha=a, ms=24)
        colourbar(EMB_GRAPH[0] - 1.15, 1.35, 2.3, 0.28, alpha=alpha * p_colour)

    if p_stack > 0.01:
        n = g["n"]
        col_alpha = np.clip(p_stack * (n + 1) - np.arange(n), 0, 1)  # columns appear one by one
        C = cols(X, CMAP, NORM_X)
        centres = draw_matrix(MAT_X, COL_TOP, C, COL_CELL, gap=MAT_GAP, alpha=alpha, col_alpha=col_alpha)
        bottom = COL_TOP - D0 * COL_CELL
        for k in range(n):
            text(centres[k], COL_TOP + 0.4, rf"$h^{{({k + 1})}}_0$", size=20, alpha=alpha * col_alpha[k])
            ax.add_patch(Circle((centres[k], bottom - 0.38), 0.17, fc=node_cols[k], ec="none",
                                alpha=alpha * col_alpha[k], zorder=3))
        a = alpha * col_alpha[-1]
        w = matrix_width(n, COL_CELL, MAT_GAP)
        text(MAT_X + w / 2, bottom - 1.05, r"$\mathbf{H}_0 = [\,h^{(1)}_0, h^{(2)}_0, \ldots, h^{(6)}_0\,]$", size=22, alpha=a)
        text(MAT_X + w / 2, bottom - 1.65, "One column per node, one row per feature", size=FS_LABEL,
             alpha=a, color=MUTED)


# ----------------------------------------------------------------------------- scene 3+4: the GCN
MACHINE = (4.1, 4.1, 7.8, 3.85)  # x, y, w, h  (top at 7.95)
L1_BOX = (4.4, 4.27, 3.4, 3.0)
L2_BOX = (8.2, 4.27, 3.4, 3.0)
WCELL = 0.25
PANEL_TOP, CELL = 3.3, 0.4
PANEL_X = [0.3, 4.55, 8.8]
INPUT_C = (1.95, 5.95)
OUTPUT_C = (14.05, 5.95)
INFO_RIGHT, INFO_TOP = 15.85, 3.65

# vertical layout inside a layer box (heights in data units), centred in the box
LAY_TITLE_H, LAY_GAP1, LAY_SUB_H, LAY_GAP2 = 0.34, 0.1, 0.28, 0.22
LAY_GAP3, LAY_WLABEL_H = 0.22, 0.42
LAY_REGION_H = D0 * WCELL + LAY_GAP3 + LAY_WLABEL_H          # room for the tallest heatmap + label
LAY_CONTENT_H = LAY_TITLE_H + LAY_GAP1 + LAY_SUB_H + LAY_GAP2 + LAY_REGION_H


def draw_layer(box, title, sub, W, wlabel, glow, update, alpha, frozen):
    """Returns the outline box of the weight heatmap + its label (what the update arrows point at)."""
    x, y, w, h = box
    cx = x + w / 2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=LAYER_BG, ec=GLOW if glow > 0.01 else LAYER_BG, lw=1 + 4 * glow,
                                alpha=alpha, zorder=2))
    top = y + h - (h - LAY_CONTENT_H) / 2                     # content block centred vertically
    y_title = top - LAY_TITLE_H / 2
    y_sub = top - LAY_TITLE_H - LAY_GAP1 - LAY_SUB_H / 2
    region_top = top - LAY_TITLE_H - LAY_GAP1 - LAY_SUB_H - LAY_GAP2
    text(cx, y_title, title, size=FS_LABEL, alpha=alpha, color="white", weight="bold")
    text(cx, y_sub, sub, size=FS_SMALL - 0.5, alpha=alpha, color="#e6e7ec")
    rows, ncols = W.shape
    group_h = rows * WCELL + LAY_GAP3 + LAY_WLABEL_H           # this heatmap + label, centred in the region
    wtop = region_top - (LAY_REGION_H - group_h) / 2
    wx = cx - ncols * WCELL / 2
    C = WCMAP(NORM_W(W))
    if frozen:
        C = lerp(C, np.array(colors.to_rgba("#8a8a8a")), 0.25 * frozen)
    for i in range(rows):
        for j in range(ncols):
            ax.add_patch(Rectangle((wx + j * WCELL, wtop - (i + 1) * WCELL), WCELL, WCELL, fc=C[i, j],
                                   ec=LAYER_BG, lw=1, alpha=alpha, zorder=3))
    y_label = wtop - rows * WCELL - LAY_GAP3 - LAY_WLABEL_H / 2
    text(cx, y_label, wlabel, size=FS_LABEL + 2, alpha=alpha, color="white")
    half_w = max(ncols * WCELL / 2, 0.4) + 0.1
    target = dict(x0=cx - half_w, x1=cx + half_w, y0=y_label - LAY_WLABEL_H / 2 - 0.02, y1=wtop + 0.08)
    if update > 0.01:
        ax.add_patch(Rectangle((target["x0"], target["y0"]), target["x1"] - target["x0"],
                               target["y1"] - target["y0"], fc="none", ec=UPDATE_COL, lw=3.5,
                               alpha=alpha * update, zorder=4))
    return target


def draw_lock(cx, cy, alpha):
    """A small padlock centred at (cx, cy)."""
    ax.add_patch(Arc((cx, cy + 0.08), 0.26, 0.34, theta1=0, theta2=180, ec=LOCK_COL, lw=3.5, alpha=alpha, zorder=7))
    ax.add_patch(FancyBboxPatch((cx - 0.19, cy - 0.2), 0.38, 0.29, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=LOCK_COL, ec=LOCK_COL, alpha=alpha, zorder=7))
    ax.add_patch(Circle((cx, cy - 0.06), 0.045, fc="white", ec="none", alpha=alpha, zorder=8))


def render_main(alpha, s):
    g = s["graph"]
    n = g["n"]
    text(8.0, 9.05, s["title"], size=FS_TITLE - 2, alpha=alpha, weight="bold")
    rich(8.0, 8.55, s["caption"], alpha=alpha)

    # machine
    mx, my, mw, mh = MACHINE
    fz = s["frozen"]
    ax.add_patch(FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=MACHINE_BG, ec=lerp(colors.to_rgba(MACHINE_EC), colors.to_rgba(LOCK_COL), fz),
                                lw=1.5 + 3.5 * fz, alpha=alpha, zorder=1))
    y_name = (my + mh + L1_BOX[1] + L1_BOX[3]) / 2               # centred in the strip above the layers
    text(mx + mw / 2, y_name, "GCN", size=FS_LABEL + 2, alpha=alpha, color=INK, weight="bold")
    if fz > 0.01:
        draw_lock(mx + mw - 0.45, y_name, alpha * fz)
        text(mx + mw - 0.8, y_name, "Weights frozen", size=FS_SMALL, alpha=alpha * fz, color=LOCK_COL,
             ha="right", weight="bold")
    upd = s["update"]
    t1 = draw_layer(L1_BOX, "Layer 1", "Mix neighbours + ReLU", s["W1"], r"$\Omega_0$", s["glow1"], upd, alpha, fz)
    t2 = draw_layer(L2_BOX, "Layer 2", "Mix neighbours + softmax", s["W2"], r"$\Omega_1$", s["glow2"], upd, alpha,
                    fz)
    y_mid = L1_BOX[1] + L1_BOX[3] / 2
    arrow(L1_BOX[0] + L1_BOX[2] + 0.04, y_mid, L2_BOX[0] - 0.04, y_mid, color=INK, alpha=alpha, ms=14)

    # input slot and output slot
    text(INPUT_C[0], 7.55, "Input", size=FS_LABEL, alpha=alpha, color=MUTED, weight="bold")
    if s["set_alpha"] > 0.01:                       # the whole training set, the current graph highlighted
        a = alpha * s["set_alpha"]
        text(INPUT_C[0], 4.95, "Training set", size=FS_SMALL, alpha=a, color=MUTED, weight="bold")
        for i, tg in enumerate(GRAPHS):
            tx = INPUT_C[0] + (i - (len(GRAPHS) - 1) / 2) * 0.78
            if i == s["set_idx"]:
                ax.add_patch(FancyBboxPatch((tx - 0.34, 4.18), 0.68, 0.52,
                                            boxstyle="round,pad=0,rounding_size=0.08",
                                            fc="none", ec=GLOW, lw=2.5, alpha=a, zorder=2))
            draw_graph(tg, tx, 4.44, 0.24, [CLASS_COL[k] for k in tg["y"]], alpha=a, r=0.065, labels=False)
    text(OUTPUT_C[0], 7.65, "Output", size=FS_LABEL, alpha=alpha, color=MUTED, weight="bold")
    text(OUTPUT_C[0], 7.25, "(predicted class)", size=FS_SMALL, alpha=alpha, color=MUTED)
    in_cols = [UNKNOWN] * n if s["in_unlabelled"] else [CLASS_COL[k] for k in g["y"]]
    moving = s["in_travel"] is not None and 0.0 < s["in_travel"] < 1.0   # the graph itself is on its way in
    draw_graph(g, INPUT_C[0] + s["in_offset"], INPUT_C[1], 0.85, in_cols,
               alpha=0.0 if moving else alpha * s["in_alpha"], r=0.25,
               qmarks=s["in_unlabelled"], label_size=12)
    arrow(3.55, INPUT_C[1], mx - 0.05, INPUT_C[1], alpha=alpha, color=INK)
    arrow(mx + mw + 0.05, OUTPUT_C[1], 12.55, OUTPUT_C[1], alpha=alpha, color=INK)
    if s["in_travel"] is not None and 0.0 < s["in_travel"] < 1.0:     # a copy of the input goes into the GCN
        x = INPUT_C[0] + (mx + 1.4 - INPUT_C[0]) * ease(s["in_travel"])
        draw_graph_clipped((0, 0, mx, FIG_H), g, x, INPUT_C[1], 0.85, in_cols, alpha=alpha, r=0.25,
                           qmarks=s["in_unlabelled"], label_size=12)
    if s["out_travel"] is not None:                                   # the prediction comes out of the GCN
        x = (mx + mw - 1.4) + (OUTPUT_C[0] - (mx + mw - 1.4)) * ease(s["out_travel"])
        draw_graph_clipped((mx + mw, 0, FIG_W, FIG_H), g, x, OUTPUT_C[1], 0.85, s["pred_cols"], alpha=alpha,
                           r=0.25, label_size=12)
    elif s["out_alpha"] > 0.01:
        draw_graph(g, *OUTPUT_C, 0.85, s["pred_cols"], alpha=alpha * s["out_alpha"], r=0.25, label_size=12)

    # embedding panels
    a_panel = alpha * s["panel_alpha"]
    titles = [r"$h^{(n)}_0$  Input features", r"$h^{(n)}_1$  After layer 1", r"$h^{(n)}_2$  After layer 2"]
    mats = [s["CX"], s["CH1"], s["CP"]]
    w = matrix_width(n, CELL)
    for k in range(3):
        dim = mats[k].shape[1]
        glow = [0, s["glow1"], s["glow2"]][k]
        if glow > 0.01:
            ax.add_patch(FancyBboxPatch((PANEL_X[k] - 0.08, PANEL_TOP - dim * CELL - 0.08), w + 0.16,
                                        dim * CELL + 0.16, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc="none", ec=GLOW, lw=1 + 3 * glow, alpha=a_panel, zorder=2))
        text(PANEL_X[k] + w / 2, PANEL_TOP + 0.33, titles[k], size=FS_LABEL, alpha=a_panel)
        centres = draw_matrix(PANEL_X[k], PANEL_TOP, mats[k], CELL, alpha=a_panel)
        for c_i, c in enumerate(centres):
            text(c, PANEL_TOP - dim * CELL - 0.22, str(c_i + 1), size=FS_SMALL - 1, alpha=a_panel, color=MUTED)
        if k < 2:
            x_from, x_to = PANEL_X[k] + w + 0.12, PANEL_X[k + 1] - 0.12
            arrow(x_from, 2.55, x_to, 2.55, alpha=a_panel, ms=14, color=INK)
            text((x_from + x_to) / 2, 2.85, f"Layer {k + 1}", size=FS_SMALL, alpha=a_panel, color=MUTED)
    # class-probability rows
    for k, name in enumerate(["P(A)", "P(B)"]):
        text(PANEL_X[2] + w + 0.17, PANEL_TOP - (k + 0.5) * CELL, name, size=FS_SMALL - 1, alpha=a_panel,
             color=CLASS_COL[k], ha="left", weight="bold")
    # prediction / true rows under h''
    pc = PANEL_X[2] + CELL / 2 + np.arange(n) * (CELL + 0.1)
    y_pred = PANEL_TOP - 2 * CELL - 0.68
    y_true = y_pred - 0.45
    text(PANEL_X[2] - 0.15, y_pred, "Predicted", size=FS_SMALL, alpha=a_panel, color=MUTED, ha="right")
    text(PANEL_X[2] - 0.15, y_true, "True", size=FS_SMALL, alpha=a_panel, color=MUTED, ha="right")
    for c_i, c in enumerate(pc):
        ax.add_patch(Circle((c, y_pred), 0.15, fc=s["pred_cols"][c_i], ec="white", lw=1, alpha=a_panel, zorder=3))
        if s["in_unlabelled"]:
            text(c, y_true, "?", size=FS_LABEL, alpha=a_panel, color=MUTED, weight="bold")
        else:
            ax.add_patch(Circle((c, y_true), 0.15, fc=CLASS_COL[g["y"][c_i]], ec="white", lw=1,
                                alpha=a_panel, zorder=3))

    # info box (epoch / loss / accuracy) and the straight arrows that point at it / from it
    box = info_box(s["info"], INFO_RIGHT, INFO_TOP, alpha=a_panel, hl=s["info_hl"]) if s["info"] else None
    if box and s["loss_arrow"] > 0.01:
        arrow(pc[-1] + 0.3, (y_pred + y_true) / 2, box["left"] - 0.06, box["ys"][1], color=GLOW, lw=3.5,
              alpha=alpha * s["loss_arrow"], ms=22)
    if box and upd > 0.01:
        a = alpha * upd
        ox, oy = box["left"] + 0.45, box["top"] + 0.03
        # tips on the right side; the layer-1 arrow aims low so it passes under the layer-2 outline
        for t, f in ((t1, 0.2), (t2, 0.5)):
            arrow(ox, oy, t["x1"], t["y0"] + f * (t["y1"] - t["y0"]), color=UPDATE_COL, lw=3.5, alpha=a, ms=22)
        tx = (box["left"] + box["right"]) / 2 + 0.35
        text(tx, box["top"] + 0.75, "Update weights", size=FS_LABEL, alpha=a, color=UPDATE_COL, weight="bold")
        text(tx, box["top"] + 0.33, r"$\Omega \leftarrow \Omega - \eta\,\nabla_\Omega L$", size=FS_LABEL, alpha=a,
             color=UPDATE_COL)

    # legend row
    colourbar(1.0, 0.35, 2.0, 0.24, alpha=a_panel)
    for k, name in enumerate(["Class A", "Class B"]):
        ax.add_patch(Circle((4.45 + 1.55 * k, 0.47), 0.15, fc=CLASS_COL[k], ec="none", alpha=alpha, zorder=3))
        text(4.68 + 1.55 * k, 0.47, name, size=FS_SMALL, alpha=alpha, color=INK, ha="left")
    text(7.75, 0.47, "Task: node classification (predict A or B for every node)", size=FS_SMALL,
         alpha=alpha, color=INK, ha="left", weight="bold")


# ----------------------------------------------------------------------------- scene 3b: inside layer 1
MIX_NODE = 2                                                                  # node 3
MIX_NB = [m for m in range(TRAIN["n"]) if TRAIN["A_hat"][MIX_NODE, m] > 0]   # its neighbours + itself
TGT_COL = "#FF5A5F"    # the node being updated (and its new embedding h_1^(3))
NB_COL = "#4DD0E1"     # its neighbours
W1_COL = "#FFD166"    # the weight matrix W(1)
RELU_COL = "#F735E7"  # the ReLU non-linearity
D_TXT, D_MUTED, D_EDGE, D_CELL_EC = "white", "#d9dbe1", "#9ea3ad", "#d0d3d9"


def mix_col(m):
    return TGT_COL if m == MIX_NODE else NB_COL


def render_mix(alpha, snap, p_in, p_mult, p_sum, p_relu, caption):
    """Close-up inside layer 1, on the layer's own background."""
    g = TRAIN
    WH = g["X"][MIX_NB] @ snap["W1"]                             # Omega_0 h_0^(m) for each m, shape (k, D1)
    coef = g["A_hat"][MIX_NODE, MIX_NB]
    Z = coef @ WH                                                # weighted sum
    Hn = np.maximum(Z, 0.0)                                      # = H1[MIX_NODE]
    lim = max(np.abs(WH).max(), np.abs(Z).max())
    norm_wh = colors.Normalize(-lim, lim)

    ax.add_patch(Rectangle((0, 0), FIG_W, FIG_H, fc=LAYER_BG, ec="none", zorder=0))
    text(8.0, 8.85, "Inside layer 1: mixing neighbours (node 3)", size=FS_TITLE, alpha=alpha, weight="bold",
         color=D_TXT)
    rich(8.0, 8.2, caption, alpha=alpha, color=D_MUTED, emph=D_TXT, strong=D_TXT)

    # graph with node 3 (red) and its neighbours (cyan) circled
    bg = colors.to_rgba(LAYER_BG)
    node_cols = [CLASS_COL[k] if k_i in MIX_NB else lerp(CLASS_COL[k], bg, 0.6) for k_i, k in enumerate(g["y"])]
    pos = draw_graph(g, 2.1, 5.3, 1.05, node_cols, alpha=alpha, r=0.3, edge_col=D_EDGE, node_ec=LAYER_BG)
    for m in MIX_NB:
        if p_in > 0.01:
            ax.add_patch(Circle(pos[m], 0.45, fc="none", ec=mix_col(m), lw=(5 if m == MIX_NODE else 3) * ease(p_in),
                                alpha=alpha, zorder=2))
    rich(2.1, 3.85, [("Node 3", TGT_COL, "bold"), (" and its", D_MUTED, "normal")], size=FS_LABEL,
         alpha=alpha * p_in)
    rich(2.1, 3.45, [("neighbours 1, 2, 4", NB_COL, "bold")], size=FS_LABEL, alpha=alpha * p_in)

    cell, top_in, top_wh = 0.4, 7.3, 4.35
    xs = [4.6 + i * 1.5 for i in range(len(MIX_NB))]
    for i, m in enumerate(MIX_NB):
        a_in = alpha * float(np.clip(p_in * (len(MIX_NB) + 1) - i, 0, 1))
        draw_matrix(xs[i], top_in, cols(g["X"][m:m + 1], CMAP, NORM_X), cell, alpha=a_in, ec=D_CELL_EC, lw=1)
        text(xs[i] + cell / 2, top_in + 0.3, rf"$h^{{({m + 1})}}_0$", size=19, alpha=a_in, color=mix_col(m))
        a_m = alpha * float(np.clip(p_mult * (len(MIX_NB) + 1) - i, 0, 1))
        arrow(xs[i] + cell / 2, top_in - D0 * cell - 0.08, xs[i] + cell / 2, top_wh + 0.1, color=W1_COL,
              lw=2.5, alpha=a_m, ms=16)
        text(xs[i] + cell / 2 + 0.12, (top_in - D0 * cell + top_wh) / 2, r"$\times \Omega_0$", size=FS_SMALL + 1,
             alpha=a_m, color=W1_COL, ha="left", weight="bold")
        draw_matrix(xs[i], top_wh, cols(WH[i:i + 1], CMAP, norm_wh), cell, alpha=a_m, ec=D_CELL_EC, lw=1)
        rich(xs[i] + cell / 2, top_wh - D1 * cell - 0.3,
             [(r"$\Omega_0$", W1_COL, "normal"), (rf"$h^{{({m + 1})}}_0$", mix_col(m), "normal")], size=FS_LABEL, alpha=a_m)
        if i > 0:
            text((xs[i - 1] + xs[i] + cell) / 2, top_wh - D1 * cell / 2, "+", size=22,
                 alpha=alpha * p_sum, weight="bold", color=D_TXT)

    # weighted sum, then ReLU
    y_mid = top_wh - D1 * cell / 2
    x_sum, x_out = 11.35, 13.85
    arrow(xs[-1] + cell + 0.2, y_mid, x_sum - 0.15, y_mid, alpha=alpha * p_sum, color=D_TXT)
    draw_matrix(x_sum, top_wh, cols(Z[None], CMAP, norm_wh), cell, alpha=alpha * p_sum, ec=D_CELL_EC, lw=1)
    text(x_sum + cell / 2, top_wh - D1 * cell - 0.3, "Weighted sum", size=FS_SMALL, alpha=alpha * p_sum,
         color=D_TXT)
    arrow(x_sum + cell + 0.15, y_mid, x_out - 0.15, y_mid, alpha=alpha * p_relu, color=RELU_COL, lw=2.5)
    text((x_sum + cell + x_out) / 2, y_mid + 0.3, "ReLU", size=FS_LABEL, alpha=alpha * p_relu, weight="bold",
         color=RELU_COL)
    draw_matrix(x_out, top_wh, cols(Hn[None], CMAP, norm_wh), cell, alpha=alpha * p_relu, ec=D_CELL_EC, lw=1)
    for d in np.flatnonzero(Z < 0):  # mark what ReLU set to zero
        text(x_sum - 0.12, top_wh - (d + 0.5) * cell, "< 0", size=FS_SMALL - 1, alpha=alpha * p_sum,
             ha="right", weight="bold", color=D_TXT)
        text(x_out + cell / 2, top_wh - (d + 0.5) * cell, "0", size=FS_SMALL, alpha=alpha * p_relu,
             color=INK, weight="bold", zorder=5)
    if p_relu > 0.01:
        ax.add_patch(Rectangle((x_out - 0.07, top_wh - D1 * cell - 0.07), cell + 0.14, D1 * cell + 0.14, fc="none",
                               ec=TGT_COL, lw=3.5 * p_relu, alpha=alpha, zorder=4))
    text(x_out + cell / 2, top_wh - D1 * cell - 0.5, r"$h^{(3)}_1$", size=21, alpha=alpha * p_relu, color=TGT_COL)

    # the formula, written out term by term in the same colours
    parts = [(r"$h^{(3)}_1$", TGT_COL, "normal"), ("  =  ", D_TXT, "normal"), ("ReLU", RELU_COL, "bold"),
             ("(", D_TXT, "normal")]
    for i, m in enumerate(MIX_NB):
        if i:
            parts.append(("  +  ", D_TXT, "normal"))
        parts += [(rf"$\hat{{a}}_{{3{m + 1}}}$", D_TXT, "normal"), (r"$\,\Omega_0$", W1_COL, "normal"),
                  (rf"$h^{{({m + 1})}}_0$", mix_col(m), "normal")]
    parts.append((")", D_TXT, "normal"))
    rich(8.0, 1.35, parts, size=21, alpha=alpha * p_sum)
    rich(8.0, 0.55, r"$\hat{a}_{3m}$ is the **edge weight** from the normalised adjacency matrix. It is "
                    r"**fixed by the graph, not learned**. Only $\Omega_0$ is learned",
         size=FS_SMALL, alpha=alpha * p_sum, color=D_MUTED, emph=D_TXT, strong=D_TXT)


# --- zooming into / out of the layer 1 box (done on a rendered picture of the main scene)
_raster_cache = {}


def raster(key, draw_fn):
    if key not in _raster_cache:
        setup_axes()
        draw_fn()
        fig.canvas.draw()
        _raster_cache[key] = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    return _raster_cache[key]


def show_zoom(img, z):
    """z = 0: full view. z = 1: deep inside the layer 1 box, faded to the layer colour."""
    target = (L1_BOX[0] + L1_BOX[2] / 2, L1_BOX[1] + L1_BOX[3] / 2)
    w_end = 1.6
    w = FIG_W * (w_end / FIG_W) ** z            # geometric zoom feels steady
    h = w * FIG_H / FIG_W
    t = (1 - w / FIG_W) / (1 - w_end / FIG_W)   # move the centre from the canvas centre to the target
    cx, cy = lerp(FIG_W / 2, target[0], t), lerp(FIG_H / 2, target[1], t)
    box = ((cx - w / 2) * PX, (FIG_H - cy - h / 2) * PX, (cx + w / 2) * PX, (FIG_H - cy + h / 2) * PX)
    frame = img.resize(img.size, Image.Resampling.BICUBIC, box=box)
    setup_axes()
    ax.imshow(np.asarray(frame), extent=(0, FIG_W, 0, FIG_H), interpolation="nearest", zorder=0)
    fade = float(np.clip((z - 0.55) / 0.4, 0, 1))
    if fade > 0:
        ax.add_patch(Rectangle((0, 0), FIG_W, FIG_H, fc=LAYER_BG, ec="none", alpha=fade, zorder=1))


# ----------------------------------------------------------------------------- timeline
frames = []  # list of callables that draw one frame


def add(n, fn):
    for i in range(n):
        p = i / (n - 1) if n > 1 else 1.0
        frames.append(lambda p=p, fn=fn: fn(p))


def hold(n, fn):
    add(n, lambda p: fn(1.0))


# --- 1. the task
CAP_T1 = "Every node belongs to **class A** or **class B**. In the training graph we **know the classes**"
CAP_T2 = "The GCN learns from it, then !!predicts the class of every node!! in a new graph"
hold(45, lambda p: render_task(1, 0, 0, CAP_T1))
add(8, lambda p: render_task(1, ease(p), 0, CAP_T2))
hold(45, lambda p: render_task(1, 1, 0, CAP_T2))
add(8, lambda p: render_task(1, 1, ease(p), CAP_T2))
hold(55, lambda p: render_task(1, 1, 1, CAP_T2))

# --- 2. node embeddings
CAP_E1 = r"Each node $n$ stores a vector of numbers $h^{(n)}_0$, called its **embedding**"
CAP_E1B = r"The superscript $(n)$ is the node. The subscript $0$ means !!before any layer!!"
CAP_E2 = "The embedding **describes the node**. For our task it should reveal !!class A or class B!!"
CAP_E3 = "Colour each number by its value, so the vector becomes a **column of colours**"
CAP_E4 = r"Put the columns side by side to get the **embedding matrix** $\mathbf{H}_0$"
CAP_E5 = "At the start these are only **raw input features**. !!Training makes them separate A from B!!"
add(12, lambda p: render_embed(1, 1, ease(p), 0, 0, CAP_E1))
hold(30, lambda p: render_embed(1, 1, 1, 0, 0, CAP_E1))
hold(40, lambda p: render_embed(1, 1, 1, 0, 0, CAP_E1B))
hold(40, lambda p: render_embed(1, 1, 1, 0, 0, CAP_E2))
add(14, lambda p: render_embed(1, 1, 1, ease(p), 0, CAP_E3))
hold(28, lambda p: render_embed(1, 1, 1, 1, 0, CAP_E3))
add(20, lambda p: render_embed(1, 1, 1, 1, p, CAP_E4))
hold(30, lambda p: render_embed(1, 1, 1, 1, 1, CAP_E4))
hold(45, lambda p: render_embed(1, 1, 1, 1, 1, CAP_E5))

# --- 3. training
n_tr = TRAIN["n"]
CX_TRAIN = cols(TRAIN["X"], CMAP, NORM_X)
GREY_H1 = grey_like(n_tr, D1)
GREY_P = grey_like(n_tr, D2)
GREY_PRED = np.array([GREY] * n_tr)
INFO_EMPTY = ["Epoch 0", "Loss –", f"Accuracy –/{n_tr}"]
SET_FROM = 2   # snapshot index from which the whole training set is shown
INFO_TEST = ["Test graph", "No labels", "No weight updates"]
INFO_SETS += [INFO_EMPTY, INFO_TEST]


def base_state(**kw):
    s = dict(graph=TRAIN, title="Training", caption="", W1=snaps[0]["W1"], W2=snaps[0]["W2"],
             glow1=0.0, glow2=0.0, frozen=0.0, update=0.0, in_offset=0.0, in_alpha=1.0, in_unlabelled=False,
             out_alpha=0.0, pred_cols=GREY_PRED, CX=CX_TRAIN, CH1=GREY_H1, CP=GREY_P, panel_alpha=1.0,
             info=None, info_hl=None, loss_arrow=0.0, in_travel=None, out_travel=None, set_alpha=0.0,
             set_idx=0)
    s.update(kw)
    return s


def info_lines(snap, prev=None, whole_set=False):
    """Loss and accuracy of graph 1, or of the whole training set (whole_set=True)."""
    loss_key, acc_key, total = ("set_loss", "set_acc", N_SET) if whole_set else ("loss", "acc", n_tr)
    trend_l = trend_a = ""
    if prev is not None:
        trend_l = " ↓" if snap[loss_key] < prev[loss_key] - 1e-3 else ""
        trend_a = " ↑" if snap[acc_key] > prev[acc_key] else ""
    lines = [f"Epoch {snap['epoch']}", f"Loss {snap[loss_key]:.2g}{trend_l}",
             f"Accuracy {snap[acc_key]}/{total}{trend_a}"]
    INFO_SETS.append(lines)
    return lines


def changed(new, old, amount):
    return [amount if a != b else 0.0 for a, b in zip(new, old)]


CAP_MACHINE = r"The GCN (a kind of GNN) has **learnable weights** $\Omega_0$ and $\Omega_1$, one matrix per layer"
CAP_LAYERS = r"!!The subscript counts the layers!!. Layer 1 gives $h^{(n)}_1$ and layer 2 gives $h^{(n)}_2$"
CAP_FEED = r"The **training graph** goes in (features $h^{(n)}_0$, edges and labels)"
hold(35, lambda p: render_main(1, base_state(caption=CAP_MACHINE, in_alpha=0.0, info=INFO_EMPTY)))
add(14, lambda p: render_main(1, base_state(caption=CAP_FEED, in_offset=-2.0 * (1 - ease(p)),
                                            info=INFO_EMPTY)))
hold(25, lambda p: render_main(1, base_state(caption=CAP_FEED, info=INFO_EMPTY)))
hold(40, lambda p: render_main(1, base_state(caption=CAP_LAYERS, info=INFO_EMPTY)))

CAP_REPEAT = "Each epoch repeats the **forward pass**, the **loss** and the **weight update**"
CAP_FWD = r"**Forward pass**. First, what does **layer 1** do to one node?"


def add_mix_scene(snap):
    c1 = "Layer 1 looks at **node 3**, its **neighbours** and node 3 itself"
    c2 = r"Each of these embeddings is multiplied by the **same weight matrix** $\Omega_0$"
    c3 = "The results are **added up**, each with its **edge weight**"
    c4 = r"**ReLU** sets negative values to zero. This is the !!new embedding $h^{(3)}_1$!!"
    c5 = r"!!Every node does exactly the same!!, with the same $\Omega_0$"
    add(14, lambda p: render_mix(1, snap, p, 0, 0, 0, c1))
    hold(30, lambda p: render_mix(1, snap, 1, 0, 0, 0, c1))
    add(18, lambda p: render_mix(1, snap, 1, p, 0, 0, c2))
    hold(35, lambda p: render_mix(1, snap, 1, 1, 0, 0, c2))
    add(10, lambda p: render_mix(1, snap, 1, 1, ease(p), 0, c3))
    hold(45, lambda p: render_mix(1, snap, 1, 1, 1, 0, c3))
    add(10, lambda p: render_mix(1, snap, 1, 1, 1, ease(p), c4))
    hold(40, lambda p: render_mix(1, snap, 1, 1, 1, 1, c4))
    hold(30, lambda p: render_mix(1, snap, 1, 1, 1, 1, c5))


CAP_SET1 = "Now we look at the **whole training set**, which has many graphs"
CAP_SET2 = r"Every graph has **known labels**. All of them go through the same $\Omega_0$ and $\Omega_1$"


def add_set_intro(prev, snap):
    """The training set appears under the input slot (graph 1 is the one we trained with so far)."""
    st = dict(CH1=prev["CH1"], CP=prev["CP"], pred_cols=prev["pred"], info=prev["info"], out_alpha=1.0,
              W1=snap["W1"], W2=snap["W2"])   # weights after the last update
    add(12, lambda p: render_main(1, base_state(caption=CAP_SET1, set_alpha=ease(p), set_idx=0, **st)))
    hold(45, lambda p: render_main(1, base_state(caption=CAP_SET1, set_alpha=1.0, set_idx=0, **st)))
    hold(40, lambda p: render_main(1, base_state(caption=CAP_SET2, set_alpha=1.0, set_idx=0, **st)))


prev = dict(CH1=GREY_H1, CP=GREY_P, pred=GREY_PRED, info=INFO_EMPTY, snap=None)
for k, snap in enumerate(snaps):
    first, second = k == 0, k == 1
    slow = k <= 2  # until the loss has gone down and the accuracy has gone up once
    in_set = k >= SET_FROM
    gi = (k - SET_FROM + 1) % len(GRAPHS) if in_set else 0       # graph shown this epoch
    gr = GRAPHS[gi]
    H1_k, P_k = snap["per"][gi]
    comparable = (not in_set) or k > SET_FROM                     # trend arrows only between comparable numbers
    cur = dict(CH1=cols(H1_k, CMAP, NORM_H1), CP=cols(P_k, CMAP, NORM_P), pred=pred_colour(P_k),
               info=info_lines(snap, prev["snap"] if comparable else None, whole_set=in_set), snap=snap)
    if in_set:
        if k == SET_FROM:
            add_set_intro(prev, snap)
        # a new graph goes in, so its own embeddings start out grey
        prev = dict(prev, CH1=grey_like(gr["n"], D1), CP=grey_like(gr["n"], D2), pred=np.array([GREY] * gr["n"]))
    if first:
        n_in, n_f1, n_h1, n_f2, n_h2, n_loss, n_upd = 18, 20, 25, 20, 35, 55, 60
        cap_f1 = r"Layer 1 does this for **every node at once**, giving $h^{(n)}_1$"
        cap_f2 = r"Layer 2 repeats it with $\Omega_1$. Softmax gives $h^{(n)}_2$ (the **probabilities of A and B**)"
        cap_loss = "The **loss** compares the predictions with the **true labels**"
        cap_upd = "Backpropagation updates the weights of !!both layers!!"
    elif second:
        n_in, n_f1, n_h1, n_f2, n_h2, n_loss, n_upd = 12, 14, 0, 14, 0, 50, 18
        cap_f1 = cap_f2 = "Forward pass again, now with the **updated weights**"
        cap_loss = r"Every $h^{(n)}_1$ and $h^{(n)}_2$ has changed, and !!the loss has gone down!!"
        cap_upd = "Update the weights of both layers again"
    elif k == 2:
        n_in, n_f1, n_h1, n_f2, n_h2, n_loss, n_upd = 14, 10, 0, 12, 0, 45, 10
        cap_f1 = cap_f2 = "Each epoch, **every graph** of the training set goes through the GCN"
        cap_loss = "Loss and accuracy are now over the **whole training set**"
        cap_upd = f"A few more epochs (now epoch {snap['epoch']})"
    else:
        n_in, n_f1, n_h1, n_f2, n_h2, n_loss, n_upd = 8, 4, 0, 8, 0, 8, 5
        cap_f1 = cap_f2 = cap_loss = cap_upd = CAP_REPEAT
    out_a = 0.0  # the old prediction disappeared when the graph went in
    W = dict(W1=snap["W1"], W2=snap["W2"], graph=gr, CX=cols(gr["X"], CMAP, NORM_X),
             set_alpha=1.0 if in_set else 0.0, set_idx=gi)
    cap_in = "The training graph **goes into the GCN**" if first else cap_f1

    def f_in(p, prev=prev, cap=cap_in, W=W):
        return render_main(1, base_state(caption=cap, in_travel=p, CH1=prev["CH1"], CP=prev["CP"],
                                         pred_cols=prev["pred"], info=prev["info"],
                                         out_alpha=0.0, **W))

    def f1(p, prev=prev, cur=cur, cap=cap_f1, out_a=out_a, W=W):
        return render_main(1, base_state(caption=cap, glow1=plateau(p, 0.25), CH1=lerp(prev["CH1"], cur["CH1"], ease(p)),
                                         CP=prev["CP"], pred_cols=prev["pred"], info=prev["info"], out_alpha=out_a, **W))

    def f2(p, prev=prev, cur=cur, cap=cap_f2, W=W):
        return render_main(1, base_state(caption=cap, glow2=plateau(p, 0.25), CH1=cur["CH1"],
                                         CP=lerp(prev["CP"], cur["CP"], ease(p)),
                                         pred_cols=lerp(prev["pred"], cur["pred"], ease(p)), info=prev["info"],
                                         out_travel=p, **W))

    def f_loss(p, prev=prev, cur=cur, cap=cap_loss, slow=slow, W=W):
        hl = changed(cur["info"], prev["info"], plateau(p, 0.1) if slow else plateau(p, 0.3))
        return render_main(1, base_state(caption=cap, CH1=cur["CH1"], CP=cur["CP"], pred_cols=cur["pred"],
                                         info=cur["info"], info_hl=hl, out_alpha=1.0,
                                         loss_arrow=plateau(p, 0.1) if slow else 0.0, **W))

    def f1_done(p, prev=prev, cur=cur, cap=cap_f1, out_a=out_a, W=W):
        return render_main(1, base_state(caption=cap, CH1=cur["CH1"], CP=prev["CP"], pred_cols=prev["pred"],
                                         info=prev["info"], out_alpha=out_a, **W))

    def f2_done(p, prev=prev, cur=cur, cap=cap_f2, W=W):
        return render_main(1, base_state(caption=cap, CH1=cur["CH1"], CP=cur["CP"], pred_cols=cur["pred"],
                                         info=prev["info"], out_alpha=1.0, **W))

    if first:
        # Only the caption changes, then zoom into layer 1 to show what "mixing neighbours" means for one
        # node and zoom back out. The graph goes into the GCN after that, right before layer 1 runs.
        def zoom_from(W=W):
            return render_main(1, base_state(caption=CAP_FWD, glow1=1.0, info=INFO_EMPTY, **W))

        def zoom_back(W=W, cap=cap_in):
            return render_main(1, base_state(caption=cap, info=INFO_EMPTY, **W))   # = first frame after it

        hold(40, lambda p, W=W: render_main(1, base_state(caption=CAP_FWD, info=INFO_EMPTY, **W)))
        add(6, lambda p, W=W: render_main(1, base_state(caption=CAP_FWD, glow1=ease(p), info=INFO_EMPTY, **W)))
        hold(12, lambda p: zoom_from())
        add(18, lambda p: show_zoom(raster("zoom_in", zoom_from), ease(p)))
        add_mix_scene(snap)
        add(18, lambda p: show_zoom(raster("zoom_out", zoom_back), 1 - ease(p)))
    add(n_in, f_in)
    add(n_f1, f1)
    if n_h1:
        hold(n_h1, f1_done)
    add(n_f2, f2)
    if n_h2:
        hold(n_h2, f2_done)
    add(n_loss, f_loss)

    if k + 1 < len(snaps):
        nxt = snaps[k + 1]

        def f_upd(p, cur=cur, snap=snap, nxt=nxt, cap=cap_upd, W=W):
            q = ease((p - 0.3) / 0.45)
            return render_main(1, base_state(caption=cap, **dict(W, W1=lerp(snap["W1"], nxt["W1"], q),
                                                                 W2=lerp(snap["W2"], nxt["W2"], q)),
                                             update=plateau(p, 0.12),
                                             CH1=cur["CH1"], CP=cur["CP"], pred_cols=cur["pred"], out_alpha=1.0,
                                             info=cur["info"]))

        add(n_upd, f_upd)
    prev = cur
    last_W = W

# --- training done
last = prev
done = dict(last_W, W1=W1_final, W2=W2_final, CH1=last["CH1"], CP=last["CP"], pred_cols=last["pred"],
            out_alpha=1.0, info=last["info"])
CAP_DONE1 = r"Training finished. !!Nodes of the same class now have similar $h^{(n)}_2$!!"
CAP_DONE2 = "The weights are now **frozen**. They will not change any more"
hold(45, lambda p: render_main(1, base_state(caption=CAP_DONE1, **done)))
add(10, lambda p: render_main(1, base_state(caption=CAP_DONE2, frozen=ease(p), **done)))
hold(25, lambda p: render_main(1, base_state(caption=CAP_DONE2, frozen=1.0, **done)))

# --- 4. test
n_te = TEST["n"]
CH1_TEST = cols(TEST_H1, CMAP, NORM_H1)
CP_TEST = cols(TEST_P, CMAP, NORM_P)
pred_test = pred_colour(TEST_P)
test_base = dict(graph=TEST, title="Testing", W1=W1_final, W2=W2_final, frozen=1.0, in_unlabelled=True,
                 CX=cols(TEST["X"], CMAP, NORM_X), CH1=grey_like(n_te, D1), CP=grey_like(n_te, D2),
                 pred_cols=np.array([GREY] * n_te), info=INFO_TEST)
CAP_TEST_IN = "A **new test graph** goes in. Its labels are **unknown**"
CAP_TEST_FWD = "One forward pass with the trained weights !!activates the embeddings!!"
CAP_TEST_OUT = r"Each test node is !!classified from its $h^{(n)}_2$!!"
add(14, lambda p: render_main(1, base_state(caption=CAP_TEST_IN, in_offset=-2.0 * (1 - ease(p)), **test_base)))
hold(30, lambda p: render_main(1, base_state(caption=CAP_TEST_IN, **test_base)))
add(14, lambda p: render_main(1, base_state(caption=CAP_TEST_FWD, in_travel=p, **test_base)))
add(16, lambda p: render_main(1, base_state(caption=CAP_TEST_FWD, glow1=plateau(p, 0.25),
                                            **dict(test_base, CH1=lerp(test_base["CH1"], CH1_TEST, ease(p))))))
add(16, lambda p: render_main(1, base_state(caption=CAP_TEST_FWD, glow2=plateau(p, 0.25), out_travel=p,
                                            **dict(test_base, CH1=CH1_TEST,
                                                   CP=lerp(test_base["CP"], CP_TEST, ease(p)),
                                                   pred_cols=lerp(test_base["pred_cols"], pred_test, ease(p))))))
hold(55, lambda p: render_main(1, base_state(caption=CAP_TEST_OUT, out_alpha=1.0,
                                             **dict(test_base, CH1=CH1_TEST, CP=CP_TEST, pred_cols=pred_test))))


# ----------------------------------------------------------------------------- render + embed
def named_colours():
    return [*CLASS_COL, GREY, UNKNOWN, GLOW, HL_BG, UPDATE_COL, LOCK_COL, EMPH, INK, MUTED, EDGE, MACHINE_BG,
            MACHINE_EC, LAYER_BG, TGT_COL, NB_COL, W1_COL, RELU_COL, D_MUTED, D_EDGE, D_CELL_EC, "#FDECEA"]


def colour_swatch(width, rows_each=300):
    """A tall image made of solid blocks of every named colour."""
    rgb = [np.round(np.array(colors.to_rgb(c)) * 255).astype(np.uint8) for c in named_colours()]
    return np.concatenate([np.broadcast_to(c, (rows_each, width, 3)) for c in rgb], axis=0)


def render_gif(path):
    images = []
    for draw in frames:
        setup_axes()
        draw()
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        if images and np.array_equal(rgb, images[-1][0]):
            images[-1][1] += 1000 // FPS  # identical frame: just show the previous one longer
        else:
            images.append([rgb, 1000 // FPS])
    images[-1][1] += 2500  # pause before looping

    # One shared palette for every frame, so unchanged pixels stay identical between frames
    # and the GIF encoder only stores the parts that change.
    sample = np.concatenate([im[0] for im in images[:: max(1, len(images) // 24)]], axis=0)
    # Small details (e.g. the ReLU label) cover too few pixels to win a palette slot on their own,
    # so every named colour gets a big swatch in the sample. Otherwise it is swapped for a near colour.
    sample = np.concatenate([sample, colour_swatch(sample.shape[1])], axis=0)
    palette = Image.fromarray(sample).quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames_p = [Image.fromarray(im[0]).quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    frames_p[0].save(path, save_all=True, append_images=frames_p[1:], duration=[im[1] for im in images],
                     loop=0, optimize=False, disposal=1)
    return len(images), sum(im[1] for im in images) / 1000


def embed(path):
    """Put the GIF in its own markdown cell right after the GNN intro cell, as a cell attachment,
    so it shows in Jupyter, VS Code, Colab and GitHub without needing the separate file."""
    raw = NOTEBOOK.read_bytes()
    nb = json.loads(raw.decode("utf-8"))
    cells = nb["cells"]
    gif_cell = {
        "attachments": {ATTACHMENT_NAME: {"image/gif": base64.b64encode(path.read_bytes()).decode("ascii")}},
        "cell_type": "markdown", "id": GIF_CELL_ID, "metadata": {},
        "source": [
            f"![Animation of node embeddings changing while a GCN is trained](attachment:{ATTACHMENT_NAME})\n",
            "\n",
            "*A two-layer GCN learns node classification from a training set of small toy graphs, "
            "where every node is class A or class B. "
            "Each node's embedding is drawn as a column of colours. Training updates the weights of both layers, "
            "which changes the embeddings $h^{(n)}_1$ and $h^{(n)}_2$ that the layers produce. The trained model then "
            "classifies the nodes of an unseen graph in one forward pass.*",
        ],
    }
    cells[:] = [c for c in cells if c.get("id") not in (GIF_CELL_ID, OLD_VIDEO_CELL_ID)]
    at = next(i for i, c in enumerate(cells) if c.get("id") == CELL_ID) + 1
    cells.insert(at, gif_cell)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    if b"\r\n" in raw:
        out = out.replace("\n", "\r\n")
    NOTEBOOK.write_bytes(out.encode("utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="store the GIF as an attachment of the notebook cell")
    ap.add_argument("--preview", type=int, nargs="*", help="only save these frame indices as PNGs")
    args = ap.parse_args()
    if args.preview is not None:
        print("total frames:", len(frames))
        for i in args.preview:
            setup_axes()
            frames[i]()
            fig.savefig(HERE / f"_preview_{i:03d}.png")
        raise SystemExit
    print("snapshots:", [(s["epoch"], round(s["loss"], 3), s["acc"]) for s in snaps])
    print("test predictions:", TEST_P.argmax(1), "true:", TEST["y"])
    n, secs = render_gif(GIF_PATH)
    print(f"wrote {GIF_PATH} ({n} frames, {secs:.0f} s, {GIF_PATH.stat().st_size / 1e6:.2f} MB)")
    if args.embed:
        embed(GIF_PATH)
        print(f"embedded as attachment:{ATTACHMENT_NAME} in cell {GIF_CELL_ID} of {NOTEBOOK.name}")
