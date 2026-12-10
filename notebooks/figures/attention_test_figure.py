"""Three-panel picture of the attention test of Section 4.2, used in nb3.ipynb.

Run from this folder:  python attention_test_figure.py
Writes attention_test.png.

  a) Trained GATv2: the attention one query node n gives its real edges, its fake edges and its self-loop.
  b) Fake test: the fake edges get GAT's (higher) level. The real edges give up what the fake edges gain.
  c) Self test: the self-loop gets GAT's (lower) level. The real edges take what the self-loop loses.

The explanation of each panel is in the notebook, not in the figure. Edge widths show the attention n gives
each key. Node n is drawn as a pie of the same attention (as the probability pies of transductive_figure.py),
so it always sums to 1. The values are illustrative and exaggerated to make each change easy to see. GAT's
level is about an equal share for both the fake edges and the self-loop, as in NB2 Section 8.1.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Wedge  # noqa: E402
from matplotlib.path import Path  # noqa: E402

# Colours of transductive_figure.py, plus red for fake edges (as in the edge-noise exercise).
REAL = "#2E9E4F"       # real edges (the green of transductive_figure.py)
FAKE = "#d62728"       # fake edges
GLOW = "#F0B800"       # self-loop
NEIGHBOUR = "#6d8fc7"  # keys
INK = "#1a1a1a"

# Query node n with 4 real and 2 fake neighbours (about a third fake, as at p = 0.5).
CENTRE = np.array([0.0, 0.0])
KEYS = {"real": [150, 210, 255, 300], "fake": [345, 30]}
RADIUS, R_KEY, R_QUERY = 0.95, 0.2, 0.3
n_real, n_fake = len(KEYS["real"]), len(KEYS["fake"])

# Attention of n on its self-loop and on each fake edge. The real edges share the rest, so every node sums to 1.
SELF_GATV2, FAKE_GATV2 = 0.26, 0.04
SELF_GAT, FAKE_GAT = 0.14, 0.14  # about an equal share (1/7)


def attention(self_w, fake_w):
    return {"self": self_w, "fake": fake_w, "real": (1 - self_w - n_fake * fake_w) / n_real}


PANELS = [("a)  Trained GATv2", attention(SELF_GATV2, FAKE_GATV2)),
          ("b)  Fake test", attention(SELF_GATV2, FAKE_GAT)),
          ("c)  Self test", attention(SELF_GAT, FAKE_GATV2))]
WIDTH = 34  # line width per unit of attention


def on_circle(angle_deg, radius):
    a = np.radians(angle_deg)
    return CENTRE + radius * np.array([np.cos(a), np.sin(a)])


def draw_panel(ax, title, w):
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.2, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=15, color=INK)

    for kind, col in [("real", REAL), ("fake", FAKE)]:
        for angle in KEYS[kind]:
            key = on_circle(angle, RADIUS)
            ax.plot(*np.array([key, CENTRE]).T, color=col, lw=WIDTH * w[kind], solid_capstyle="round", zorder=1)
            ax.add_patch(Circle(key, R_KEY, fc=NEIGHBOUR, ec="white", lw=1.5, zorder=3))

    # Self-loop: a teardrop above n, as in transductive_figure.py.
    loop = Path([on_circle(112, R_QUERY - 0.05), on_circle(132, 1.05), on_circle(48, 1.05),
                 on_circle(68, R_QUERY - 0.05)], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(PathPatch(loop, fc="none", ec=GLOW, lw=WIDTH * w["self"], capstyle="round", zorder=1))

    # n as a pie of its attention. The self-loop slice is centred at the top (under the loop). The fake slice
    # follows clockwise (towards the fake edges on the right) and the real slice fills the rest.
    start = 90 + 180 * w["self"]
    for share, col in [(w["self"], GLOW), (n_fake * w["fake"], FAKE), (n_real * w["real"], REAL)]:
        ax.add_patch(Wedge(CENTRE, R_QUERY, start - 360 * share, start, fc=col, lw=0, zorder=4))
        start -= 360 * share
    ax.add_patch(Circle(CENTRE, R_QUERY, fc="none", ec="white", lw=1.5, zorder=5))
    # A white centre keeps the label readable whatever the slices are.
    ax.add_patch(Circle(CENTRE, 0.14, fc="white", ec="none", zorder=6))
    ax.text(*CENTRE, "n", ha="center", va="center", color=INK, fontsize=14, weight="bold", zorder=7)


for _, w in PANELS:
    assert abs(w["self"] + n_real * w["real"] + n_fake * w["fake"] - 1) < 1e-9

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=150)
fig.patch.set_facecolor("white")
for ax, (title, w) in zip(axes, PANELS):
    draw_panel(ax, title, w)

fig.tight_layout(w_pad=2.5)
fig.savefig("attention_test.png", dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
print("wrote attention_test.png", [{k: round(v, 3) for k, v in w.items()} for _, w in PANELS])
