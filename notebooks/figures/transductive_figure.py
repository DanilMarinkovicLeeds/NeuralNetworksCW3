"""Four-step picture of one transductive training example, used in notebook_three.ipynb.

Run from this folder:  python transductive_figure.py
Writes transductive_example.png.

  1. Input: every node has an embedding (a column of H_0) but only nodes 1 and 5 have a label.
  2. Layer 1 at node 3: add up its own embedding and those of its neighbours, then ReLU (UDL eq. 13.9).
  3. Layer 2 does the same with new weights and ends in a softmax, which gives P(A) and P(B) for every
     node. Only the labelled nodes enter the loss. Steps 2 and 3 use the weights at the start of training.
  4. After training: every node gets a class.

All numbers are real. A two-layer GCN in the form of UDL eq. 13.10, H_{k+1} = a[beta_k 1^T + Omega_k H_k (A + I)],
is trained on the labelled nodes only. Colours follow gnn_training_animation.py.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import colormaps, colors  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge  # noqa: E402
from matplotlib.path import Path  # noqa: E402

CLASS_COL = ["#8E44AD", "#2E9E4F"]  # class A purple, class B green (as in the animation)
UNKNOWN = "#9e9e9e"                 # node whose label is unknown
EDGE = "#6f6f6f"
FADED = "#d6d6d6"
GLOW = "#F0B800"                    # "look here"
INK = "#1a1a1a"
MUTED = "#555555"
PANEL = "#f7f7f5"
CMAP = colors.LinearSegmentedColormap.from_list("emb", colormaps["Blues"](np.linspace(0.12, 0.92, 256)))


# The first training graph of the animation: two triangles joined by the edge 3-4.
POS = np.array([[-1.0, 0.55], [-1.0, -0.55], [-0.35, 0.0], [0.35, 0.0], [1.0, 0.55], [1.0, -0.55]])
EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]
TRUE = np.array([0, 0, 0, 1, 1, 1])  # nodes 1-3 are class A, nodes 4-6 class B
LABELLED = [0, 4]                     # only nodes 1 and 5 have a known label
N, D, D_HIDDEN = 6, 4, 4

# ----------------------------------------------------------------------------- data and training
rng = np.random.default_rng(3)
H0 = np.clip(np.where(TRUE == 0, [[0.8], [0.7], [0.2], [0.3]], [[0.2], [0.3], [0.8], [0.7]])
             + 0.1 * rng.normal(size=(D, N)), 0.02, 0.98)
H0[:, 2] = [0.55, 0.5, 0.45, 0.45]  # node 3 on its own looks only slightly like class A
H0[:, 3] = [0.45, 0.45, 0.5, 0.55]  # and node 4 only slightly like class B
A = np.zeros((N, N))
for i, j in EDGES:
    A[i, j] = A[j, i] = 1

torch.manual_seed(0)
H0_t = torch.tensor(H0, dtype=torch.float32)
A_I = torch.tensor(A + np.eye(N), dtype=torch.float32)
omega0 = torch.nn.Parameter(0.5 * torch.randn(D_HIDDEN, D))
beta0 = torch.nn.Parameter(torch.zeros(D_HIDDEN, 1))
omega1 = torch.nn.Parameter(0.5 * torch.randn(2, D_HIDDEN))
beta1 = torch.nn.Parameter(torch.zeros(2, 1))
# Weight decay keeps the weights small. Without it, some initialisations memorise nodes 1 and 5 and get
# node 3 wrong. The trained model is then also close to 100% sure of every node. With 0.3 every
# initialisation we tried classifies all nodes correctly, at about 85-95% confidence (training has converged).
optimiser = torch.optim.Adam([omega0, beta0, omega1, beta1], lr=0.05, weight_decay=0.3)
targets = torch.tensor(TRUE[LABELLED])


def forward():
    H1 = torch.relu(beta0 + omega0 @ H0_t @ A_I)  # layer 1, UDL eq. 13.10
    return H1, beta1 + omega1 @ H1 @ A_I          # layer 2 gives one score per class


with torch.no_grad():  # one forward pass at the start of training (steps 2 and 3)
    H1_start, scores = forward()
    H1_start = H1_start.numpy()
    probs_start = torch.softmax(scores, dim=0).numpy()  # column n = (P(A), P(B)) for node n

for _ in range(300):
    optimiser.zero_grad()
    loss = torch.nn.functional.cross_entropy(forward()[1][:, LABELLED].T, targets)  # labelled nodes only
    loss.backward()
    optimiser.step()

with torch.no_grad():  # after training (step 4)
    probs = torch.softmax(forward()[1], dim=0).numpy()
pred = probs.argmax(0)
assert (pred == TRUE).all(), "the toy GCN should classify every node correctly"


# ----------------------------------------------------------------------------- drawing helpers
def graph_axes(ax):
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.85, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_edges(ax, edge_cols=None):
    for (i, j), c in zip(EDGES, edge_cols or [EDGE] * len(EDGES)):
        ax.plot(*POS[[i, j]].T, color=c, lw=2.2, zorder=1, solid_capstyle="round")


def draw_node(ax, n, fc, ring=False, label=None):
    x, y = POS[n]
    ax.add_patch(Circle((x, y), 0.2, fc=fc, ec=INK if ring else "white", lw=2.6 if ring else 1.5, zorder=3))
    ax.text(x, y, label or str(n + 1), ha="center", va="center", color="white", weight="bold", fontsize=12,
            zorder=5)


def draw_pie_node(ax, n, p_a, ring=False):
    """A node drawn as a pie: the purple share is P(A), the green share P(B)."""
    x, y = POS[n]
    split = 90 + 360 * p_a
    ax.add_patch(Wedge((x, y), 0.2, 90, split, fc=CLASS_COL[0], lw=0, zorder=3))
    ax.add_patch(Wedge((x, y), 0.2, split, 450, fc=CLASS_COL[1], lw=0, zorder=3))
    ax.add_patch(Circle((x, y), 0.2, fc="none", ec=INK if ring else "white", lw=2.6 if ring else 1.5, zorder=4))
    ax.text(x, y, str(n + 1), ha="center", va="center", color="white", weight="bold", fontsize=12, zorder=5)


def draw_column(ax, x, values, y_top=0.0, w=0.34, h=0.28, label=None):
    """One embedding as a column of coloured cells, top cell at y_top."""
    for r, v in enumerate(values):
        ax.add_patch(Rectangle((x - w / 2, y_top - (r + 1) * h), w, h, fc=CMAP(np.clip(v, 0, 1)), ec="white",
                               lw=1.2))
    if label is not None:
        ax.text(x, y_top + 0.1, label, ha="center", va="bottom", fontsize=12.5, color=INK)


def draw_probability_bars(ax, p, x0=1.05, length=3.0, y0=-0.05, dy=0.29, h=0.2):
    """One bar per node, split into P(A) (purple, left) and P(B) (green, right). Like the pie of the node."""
    ax.text(x0, y0 + 0.3, "P(A)", ha="left", va="center_baseline", fontsize=12, color=CLASS_COL[0], weight="bold")
    ax.text(x0 + length, y0 + 0.3, "P(B)", ha="right", va="center_baseline", fontsize=12, color=CLASS_COL[1],
            weight="bold")
    for n in range(N):
        y = y0 - dy * n
        split = x0 + length * p[0, n]
        ax.add_patch(Rectangle((x0, y - h / 2), split - x0, h, fc=CLASS_COL[0], ec="none"))
        ax.add_patch(Rectangle((split, y - h / 2), x0 + length - split, h, fc=CLASS_COL[1], ec="none"))
        ax.text(x0 - 0.12, y, f"Node {n + 1}", ha="right", va="center_baseline", fontsize=11.5, color=INK)
        for share, x_mid in [(p[0, n], (x0 + split) / 2), (p[1, n], (split + x0 + length) / 2)]:
            if share >= 0.1:  # va="center_baseline" centres the digits themselves (they have no descenders)
                ax.text(x_mid, y, f"{100 * share:.0f}%", ha="center", va="center_baseline", fontsize=10,
                        color="white", weight="bold")
        if n in LABELLED:
            ax.text(x0 + length + 0.12, y, "Label used in loss", ha="left", va="center_baseline", fontsize=11,
                    color=INK, weight="bold")


def bottom_axes(ax):
    ax.set_xlim(0, 6)
    ax.set_ylim(-2.75, 0.85)
    ax.axis("off")


def note(ax, y, text, size=12.5, color=MUTED):
    ax.text(3.0, y, text, ha="center", va="center", fontsize=size, color=color, linespacing=1.45)


# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(13.5, 12.2), dpi=150)
fig.patch.set_facecolor("white")
panels = fig.subfigures(2, 2, wspace=0.02, hspace=0.02).ravel()
titles = ["1. Input: node embeddings, two labels", "2. Layer 1 at node 3: mix neighbours, then ReLU",
          "3. Layer 2: mix again, then softmax", "4. After training"]
axes = []
for panel, title in zip(panels, titles):
    panel.set_facecolor(PANEL)
    panel.patch.set_edgecolor("#dcdcd8")
    panel.patch.set_linewidth(1.2)
    panel.suptitle(title, fontsize=15, weight="bold", color=INK, y=0.965)
    grid = panel.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.0, left=0.02, right=0.98, top=0.9,
                              bottom=0.02)
    axes.append((panel.add_subplot(grid[0]), panel.add_subplot(grid[1])))
    for ax in axes[-1]:
        ax.set_facecolor("none")

# Step 1: the input graph and the node embeddings H_0, with a colour scale for their entries.
top, bottom = axes[0]
graph_axes(top)
draw_edges(top)
for n in range(N):
    draw_node(top, n, CLASS_COL[TRUE[n]] if n in LABELLED else UNKNOWN, ring=n in LABELLED,
              label=None if n in LABELLED else f"{n + 1}?")
bottom_axes(bottom)
note(bottom, 0.68, r"Node embeddings $\mathbf{h}^{(n)}_0$, the columns of $\mathbf{H}_0$", 13, INK)
for n in range(N):
    draw_column(bottom, 0.5 + 0.8 * n, H0[:, n], y_top=-0.08, label=f"${n + 1}$")
bar_top, bar_bottom = -0.08, -0.08 - 4 * 0.28
for k in range(50):  # vertical colour scale: value 1 at the top, 0 at the bottom
    y = bar_bottom + (bar_top - bar_bottom) * k / 50
    bottom.add_patch(Rectangle((5.15, y), 0.2, (bar_top - bar_bottom) / 50 + 0.002, fc=CMAP(k / 49), ec="none"))
for value, y, va in [(1, bar_top, "top"), (0.5, (bar_top + bar_bottom) / 2, "center_baseline"),
                     (0, bar_bottom, "bottom")]:
    bottom.text(5.45, y, f"{value:g}", ha="left", va=va, fontsize=11.5, color=MUTED)
bottom.text(5.25, bar_top + 0.1, "Value", ha="center", va="bottom", fontsize=11.5, color=MUTED)
note(bottom, -1.72, "Each embedding is a vector of numbers (the node's features).")
for k, (col, text) in enumerate([(CLASS_COL[0], "Class A"), (CLASS_COL[1], "Class B"), (UNKNOWN, "No label")]):
    bottom.add_patch(Circle((0.95 + 1.6 * k, -2.38), 0.11, fc=col, ec=INK if k < 2 else "white", lw=1.5))
    bottom.text(1.13 + 1.6 * k, -2.38, text, va="center_baseline", fontsize=12, color=MUTED)

# Step 2: node 3 adds up itself and its neighbours 1, 2 and 4, then applies ReLU.
top, bottom = axes[1]
graph_axes(top)
draw_edges(top, [FADED] * len(EDGES))
for n in range(N):
    draw_node(top, n, GLOW if n == 2 else ("#6d8fc7" if n in (0, 1, 3) else FADED))
top.add_patch(Circle(POS[2], 0.29, fc="none", ec=GLOW, lw=3.5, zorder=2))
for m in (0, 1, 3):
    d = (POS[2] - POS[m]) / np.linalg.norm(POS[2] - POS[m])
    top.add_patch(FancyArrowPatch(POS[m] + 0.24 * d, POS[2] - 0.3 * d, arrowstyle="-|>", mutation_scale=18,
                                  color=INK, lw=2.0, zorder=6))


def on_circle(angle_deg, radius):
    return POS[2] + radius * np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])


# Self-loop on node 3: a teardrop that leaves and re-enters node 3 just outside its highlight ring.
self_loop = Path([on_circle(105, 0.31), on_circle(130, 0.85), on_circle(50, 0.85), on_circle(75, 0.31)],
                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
top.add_patch(FancyArrowPatch(path=self_loop, arrowstyle="-|>", mutation_scale=18, color=INK, lw=2.0, zorder=6))
bottom_axes(bottom)
for k, n in enumerate([0, 1, 2, 3]):
    draw_column(bottom, 0.45 + 0.9 * k, H0[:, n], y_top=0.1, label=fr"$\mathbf{{h}}^{{({n + 1})}}_0$")
    if k < 3:
        bottom.text(0.9 + 0.9 * k, -0.46, "+", ha="center", va="center", fontsize=17, color=INK)
bottom.annotate("", xy=(4.75, -0.46), xytext=(3.75, -0.46), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8))
bottom.text(4.25, -0.22, r"$\Omega_0, \beta_0$, ReLU", ha="center", fontsize=11.5, color=MUTED)
draw_column(bottom, 5.3, H1_start[:, 2], y_top=0.1, label=r"$\mathbf{h}^{(3)}_1$")
note(bottom, -1.6, r"$\mathbf{h}^{(3)}_1 = \mathrm{ReLU}[\beta_0 + \Omega_0\mathbf{h}^{(1)}_0 + \Omega_0\mathbf{h}^{(2)}_0"
     r" + \Omega_0\mathbf{h}^{(3)}_0 + \Omega_0\mathbf{h}^{(4)}_0]$", 13.5, INK)
note(bottom, -2.3, "This is the new embedding of node 3. Every node does the same\n"
     "at once, with the same weights, which gives the embeddings $\\mathbf{H}_1$.")

# Step 3: layer 2 and the softmax give P(A) and P(B) for every node (weights at the start of training).
top, bottom = axes[2]
graph_axes(top)
draw_edges(top)
for n in range(N):
    draw_pie_node(top, n, probs_start[0, n], ring=n in LABELLED)
top.text(POS[0, 0] - 0.3, POS[0, 1], "Label A", ha="right", va="center", fontsize=11.5, color=CLASS_COL[0],
         weight="bold")
top.text(POS[4, 0] + 0.3, POS[4, 1], "Label B", ha="left", va="center", fontsize=11.5, color=CLASS_COL[1],
         weight="bold")
bottom_axes(bottom)
note(bottom, 0.62, "Output at the start of training", 13, INK)
draw_probability_bars(bottom, probs_start)
note(bottom, -2.0, r"$\mathbf{h}^{(3)}_2 = \mathrm{softmax}[\beta_1 + \Omega_1\mathbf{h}^{(1)}_1 + \Omega_1\mathbf{h}^{(2)}_1"
     r" + \Omega_1\mathbf{h}^{(3)}_1 + \Omega_1\mathbf{h}^{(4)}_1]$", 13.5, INK)
note(bottom, -2.5, "Softmax turns the two scores of a node into P(A) and P(B), which sum to 1.")

# Step 4: the trained model classifies every node.
top, bottom = axes[3]
graph_axes(top)
draw_edges(top)
for n in range(N):
    draw_pie_node(top, n, probs[0, n], ring=n in LABELLED)
bottom_axes(bottom)
note(bottom, 0.62, "Output after training", 13, INK)
draw_probability_bars(bottom, probs)
note(bottom, -2.2, "Only nodes 1 and 5 were in the loss. The others were in the\n"
     "graph all along, so their embeddings shaped the training through\n"
     "the edges. This is transductive learning.")

fig.savefig("transductive_example.png", dpi=150, facecolor="white")
print("wrote transductive_example.png; P(A) at start", probs_start[0].round(2), "after", probs[0].round(2))
