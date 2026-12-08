"""Three-panel picture of one transductive training example, used in notebook_three.ipynb.

Run from this folder:  python transductive_figure.py
Writes transductive_example.png.

  a) Input: only nodes 1 and 5 have a label.
  b) Layer 1 at node 3: its own embedding and those of its neighbours 1, 2 and 4 (UDL eq. 13.9).
  c) After training: P(A) and P(B) for every node.

The explanation of each panel is in the notebook, not in the figure.
All numbers are real. A two-layer GCN in the form of UDL eq. 13.10, H_{k+1} = a[beta_k 1^T + Omega_k H_k (A + I)],
is trained on the labelled nodes only. Colours follow gnn_training_animation.py.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Wedge  # noqa: E402
from matplotlib.path import Path  # noqa: E402

CLASS_COL = ["#8E44AD", "#2E9E4F"]  # class A purple, class B green (as in the animation)
UNKNOWN = "#9e9e9e"                 # node whose label is unknown
EDGE = "#6f6f6f"
FADED = "#d6d6d6"
GLOW = "#F0B800"                    # "look here"
INK = "#1a1a1a"
NEIGHBOUR = "#6d8fc7"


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


with torch.no_grad():  # one forward pass at the start of training (only printed, for the notebook text)
    probs_start = torch.softmax(forward()[1], dim=0).numpy()  # column n = (P(A), P(B)) for node n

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


def draw_percentages(ax, n, p_a):
    """P(A) in purple above P(B) in green, next to node n (outside the graph, or above the middle nodes)."""
    x, y = POS[n]
    if x < -0.5:
        x, ha = x - 0.27, "right"
    elif x > 0.5:
        x, ha = x + 0.27, "left"
    else:
        y, ha = y + 0.4, "center"
    a = round(100 * p_a)
    for dy, share, col in [(0.09, a, CLASS_COL[0]), (-0.09, 100 - a, CLASS_COL[1])]:
        ax.text(x, y + dy, f"{share}%", ha=ha, va="center", fontsize=12.5, color=col, weight="bold")


# ----------------------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
fig.patch.set_facecolor("white")
for ax, title in zip(axes, ["a)  Input", "b)  Layer 1 at node 3", "c)  After training"]):
    graph_axes(ax)
    ax.set_ylim(-1.1, 1.08)  # room for the class labels of panel a and the formula under panel b
    ax.set_title(title, loc="left", fontsize=15, color=INK)

# a) The input graph. Only nodes 1 and 5 have a label.
ax = axes[0]
draw_edges(ax)
for n in range(N):
    draw_node(ax, n, CLASS_COL[TRUE[n]] if n in LABELLED else UNKNOWN, ring=n in LABELLED,
              label=None if n in LABELLED else f"{n + 1}?")
ax.text(*(POS[0] + [0, 0.3]), "Class A", ha="center", va="bottom", fontsize=13, color=CLASS_COL[0], weight="bold")
ax.text(*(POS[4] + [0, 0.3]), "Class B", ha="center", va="bottom", fontsize=13, color=CLASS_COL[1], weight="bold")

# b) Node 3 combines its own embedding and those of its neighbours 1, 2 and 4.
ax = axes[1]
draw_edges(ax, [FADED] * len(EDGES))
for n in range(N):
    draw_node(ax, n, GLOW if n == 2 else (NEIGHBOUR if n in (0, 1, 3) else FADED))
ax.add_patch(Circle(POS[2], 0.29, fc="none", ec=GLOW, lw=3.5, zorder=2))
for m in (0, 1, 3):
    d = (POS[2] - POS[m]) / np.linalg.norm(POS[2] - POS[m])
    ax.add_patch(FancyArrowPatch(POS[m] + 0.24 * d, POS[2] - 0.3 * d, arrowstyle="-|>", mutation_scale=18,
                                 color=INK, lw=2.0, zorder=6))


def on_circle(angle_deg, radius):
    return POS[2] + radius * np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])


# Self-loop on node 3: a teardrop that leaves and re-enters node 3 just outside its highlight ring.
self_loop = Path([on_circle(105, 0.31), on_circle(130, 0.85), on_circle(50, 0.85), on_circle(75, 0.31)],
                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
ax.add_patch(FancyArrowPatch(path=self_loop, arrowstyle="-|>", mutation_scale=18, color=INK, lw=2.0, zorder=6))
ax.text(0, -0.95, r"$\mathbf{h}^{(3)}_1 = \mathrm{ReLU}[\boldsymbol{\beta}_0 + \boldsymbol{\Omega}_0\mathbf{h}^{(1)}_0"
        r" + \boldsymbol{\Omega}_0\mathbf{h}^{(2)}_0 + \boldsymbol{\Omega}_0\mathbf{h}^{(3)}_0"
        r" + \boldsymbol{\Omega}_0\mathbf{h}^{(4)}_0]$", ha="center", va="center", fontsize=13.5, color=INK)

# c) The trained model: P(A) and P(B) of every node. The ringed nodes are the labelled ones.
ax = axes[2]
draw_edges(ax)
for n in range(N):
    draw_pie_node(ax, n, probs[0, n], ring=n in LABELLED)
    draw_percentages(ax, n, probs[0, n])

fig.tight_layout(w_pad=1.0)
fig.savefig("transductive_example.png", dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
print("wrote transductive_example.png; P(A) at start", probs_start[0].round(2), "after", probs[0].round(2))
