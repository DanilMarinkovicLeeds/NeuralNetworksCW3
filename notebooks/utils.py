import os
import json
from pathlib import Path
from copy import deepcopy
from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import Amazon, Coauthor, CoraFull, Planetoid
from torch_geometric.nn import GAT, GATConv, GATv2Conv

DEFAULT_SEEDS = [0, 1, 2]
NOISE_RATIOS = [round(index / 10, 1) for index in range(6)]

# Fallback split for datasets that have no official split (see split_data).
SPLIT_SEED = 0
TRAIN_PER_CLASS = 20
NUM_VAL = 500
NUM_TEST = 1000


def _flatten_y(data):
    """OGB stores labels as shape [num_nodes, 1]; the training code expects [num_nodes]."""
    data.y = data.y.view(-1)
    return data


def _add_split_masks(data, split_idx):
    """Turn OGB's official split (node indices) into train/val/test masks."""
    for key, name in (("train", "train_mask"), ("valid", "val_mask"), ("test", "test_mask")):
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[split_idx[key]] = True
        data[name] = mask
    return data


def _load_ogbn_arxiv(root):
    """ogbn-arxiv from OGB (the dataset used in the Brody et al. noise experiment).

    Needs the ogb package. It is imported here rather than at the top so the
    other datasets work without it.
    """
    from ogb.nodeproppred import PygNodePropPredDataset

    # ogb 1.3.6 (the latest) loads its saved graph with a plain torch.load().
    # Since torch 2.6 that defaults to weights_only=True, which refuses the
    # saved PyG object. The file comes from OGB's own download, so load it with
    # weights_only=False, and only for the duration of this call.
    real_load = torch.load
    torch.load = partial(real_load, weights_only=False)
    try:
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=root)
        split_idx = dataset.get_idx_split()  # official OGB split (also uses torch.load)
    finally:
        torch.load = real_load

    # arxiv citations are directed; add reverse edges like the Planetoid
    # citation graphs, flatten y for cross_entropy, and attach the official
    # split as masks so split_data keeps it.
    dataset.transform = T.Compose(
        [T.ToUndirected(), _flatten_y, partial(_add_split_masks, split_idx=split_idx)]
    )
    return dataset


# Dataset name -> class that builds it (called with root=...).
# To add a dataset from any torch_geometric family, add one entry here.
DATASETS = {
    "Cora": partial(Planetoid, name="Cora"),
    "CiteSeer": partial(Planetoid, name="CiteSeer"),
    "PubMed": partial(Planetoid, name="PubMed"),
    "Computers": partial(Amazon, name="Computers"),
    "Photo": partial(Amazon, name="Photo"),
    "CS": partial(Coauthor, name="CS"),
    "Physics": partial(Coauthor, name="Physics"),
    # CoraFull saves to <root>/cora/, which on Windows and macOS is the same
    # folder as Planetoid's <root>/Cora/ (both use processed/data.pt), so it
    # gets its own subfolder.
    "CoraFull": lambda root: CoraFull(root=os.path.join(root, "CoraFull")),
    "ogbn-arxiv": _load_ogbn_arxiv,  # saved under <root>/ogbn_arxiv/
}


def get_device():
    """Use a GPU if one is available."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_data(data, seed=SPLIT_SEED):
    """Give data its train/val/test split, the same way in every notebook.

    Datasets with an official split keep it: the public Planetoid split
    (Cora, CiteSeer, PubMed) and the OGB split (ogbn-arxiv). Datasets that
    ship without one (Amazon, Coauthor, CoraFull) get a fallback random split
    with TRAIN_PER_CLASS training nodes per class, NUM_VAL validation and
    NUM_TEST test nodes, fixed by seed.
    """
    if all(mask in data for mask in ("train_mask", "val_mask", "test_mask")):
        return data  # official split

    # fork_rng so the split does not change the global seed state
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return T.RandomNodeSplit(
            split="random",
            num_train_per_class=TRAIN_PER_CLASS,
            num_val=NUM_VAL,
            num_test=NUM_TEST,
        )(data)


def load_dataset(name, device=None, root="./data", sparse_features=False):
    """Load a dataset by name, split it with split_data and move it to device.

    Returns (dataset, data, device). The dataset is needed by make_gat and
    make_gatv2 for the feature and class counts.

    sparse_features stores dense feature matrices in CSR format. This is useful
    for CoraFull, where only about 0.65 percent of entries are non-zero.
    Use True only for GAT-compatible models that receive data.x directly.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {list(DATASETS)}")
    device = device or get_device()
    dataset = DATASETS[name](root=root)
    data = split_data(dataset[0])
    if sparse_features:
        if data.x.layout != torch.strided:
            raise ValueError("sparse_features requires a dense input feature matrix")
        data.x = data.x.to_sparse_csr()
    return dataset, data.to(device), device


def _build_gat(dataset, device, hparams, v2):
    model = GAT(
        in_channels=dataset.num_features,
        hidden_channels=hparams["hidden"], # Rows of the H_k after stacking the heads
        num_layers=hparams["num_layers"],
        out_channels=dataset.num_classes,
        heads=8, # Heads per layer, which work in parallel (input from last layer goes independently to each of the heads of the current layer)
        dropout=0.6,
        v2=v2,
    )
    # PyG's GAT uses `heads` in every layer, including the output layer, where it averages them. Each output head stores a num_classes-wide message per edge, so 8 heads need 8x the memory (several GB on CoraFull/ogbn-arxiv).
    # Fix: As in the original GAT paper, use a single output head instead
    output_conv = GATv2Conv if v2 else GATConv
    model.convs[-1] = output_conv(
        model.convs[-1].in_channels,
        dataset.num_classes,
        heads=1,
        concat=False, # Doesn't really do anything because there aren't more heads to stack
        dropout=0.6,
    )
    return model.to(device) # Tells computer to use GPU if available, else CPU


def make_gat(dataset, device, hparams):
    return _build_gat(dataset, device, hparams, v2=False)


def make_gatv2(dataset, device, hparams):
    return _build_gat(dataset, device, hparams, v2=True)


def _metrics(out, data, mask):
    """Loss and accuracy of the model output out on the nodes in mask."""
    loss = F.cross_entropy(out[mask], data.y[mask]).item()
    acc = (out[mask].argmax(dim=-1) == data.y[mask]).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)
    return _metrics(out, data, mask)


def train_model(model, data, seed=0, lr=0.005, weight_decay=5e-4, epochs=200):
    # TODO (to discuss): this trains on the full graph at every step. For
    # ogbn-arxiv, Brody et al. train on GraphSAINT random-walk subgraphs
    # instead (GraphSAINTRandomWalkSampler: batch_size=20000, walk_length=3,
    # num_steps=30 per epoch) and evaluate on the full graph. That would need a
    # separate training loop, and may be what lets arxiv fit in GPU memory.
    # See arxiv_mag_exp.py in github.com/tech-srl/how_attentive_are_gats.
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state = -1.0, None

    for epoch in range(epochs):
        model.train()  # dropout on; evaluation below switches it off again
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # One eval pass gives both train and val metrics (same output, different masks)
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
        train_loss, train_acc = _metrics(out, data, data.train_mask)
        val_loss, val_acc = _metrics(out, data, data.val_mask)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val:
            best_val = val_acc
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def run(model_fn, dataset, data, device, seed, hparams, epochs=200):
    torch.manual_seed(seed)
    model = model_fn(dataset, device, hparams)
    return train_model(model, data, seed=seed, lr=hparams["lr"], epochs=epochs)

MODEL_FNS = [("GAT", make_gat), ("GATv2", make_gatv2)]

# Brody et al. (2022), Appendix B.1
DEFAULT_GRID = [
    {"num_layers": L, "hidden": H, "lr": lr}
    for L, H, lr in product([2, 3, 6], [64, 128, 256], [5e-4, 1e-3, 5e-3, 1e-2])
]


def get_cache_dir():
    """notebooks/cache, whether the notebook runs from the repo root or from notebooks/."""
    notebook_dir = Path("notebooks") if Path("notebooks").is_dir() else Path(".")
    cache_dir = notebook_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def training_and_tuning(quick, dataset, data, device,
                        cache_name="tuning_results_cache.json",
                        grid=None, seeds=None, epochs=200):
    """Grid-search each model on data, ranking configurations by validation accuracy.

    quick=True loads the results from cache/<cache_name>; quick=False runs the
    search and overwrites that file. Give every experiment its own cache_name
    (e.g. one per noise level in nb2), so no notebook overwrites another's cache.

    seeds are the training seeds averaged per configuration (default: the first
    three DEFAULT_SEEDS, as in nb1). Returns (model_fns, results).
    """
    grid = DEFAULT_GRID if grid is None else grid
    seeds = list(DEFAULT_SEEDS)[:3] if seeds is None else list(seeds)
    cache_path = get_cache_dir() / cache_name

    if quick:
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Tuning cache not found: {cache_path.resolve()}. "
                "Run once with QUICK = False to create it."
            )
        with cache_path.open() as f:
            results = json.load(f)
        print(f"Loaded {len(results)} cached tuning results from {cache_path}")
        return MODEL_FNS, results

    partial_path = cache_path.with_name(cache_path.stem + ".partial.json")
    results = []
    for name, fn in MODEL_FNS:
        for i, hparams in enumerate(grid):
            accs, losses = [], []
            for seed in seeds:
                _, h = run(fn, dataset, data, device, seed, hparams, epochs=epochs)
                best_epoch = int(np.argmax(h["val_acc"]))
                accs.append(h["val_acc"][best_epoch])
                losses.append(h["val_loss"][best_epoch])

            results.append({"model": name, **hparams,
                            "val_acc": float(np.mean(accs)),
                            "val_std": float(np.std(accs)),
                            "val_loss": float(np.mean(losses))})
            print(f"{name} {i + 1}/{len(grid)} {hparams}  val_acc {results[-1]['val_acc']:.3f}")
            with partial_path.open("w") as f:  # progress, in case the run is interrupted
                json.dump(results, f, indent=1)

    for name, _ in MODEL_FNS:
        ranked = sorted(
            (r for r in results if r["model"] == name),
            key=lambda r: (-r["val_acc"], r["val_loss"]),
        )
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank

    with cache_path.open("w") as f:
        json.dump(results, f, indent=1)
    partial_path.unlink(missing_ok=True)
    print(f"Saved {len(results)} tuning results to {cache_path}")
    return MODEL_FNS, results


def best_tuned(model_fns, results, top_k=5, verbose=True):
    """Best hyperparameters per model: {"GAT": {"num_layers", "hidden", "lr"}, ...}.

    These are hyperparameters, not trained models: pass them to
    run(..., hparams=best[name]) to train a model for each seed.
    """
    best = {}
    for name, _ in model_fns:
        rs = sorted((r for r in results if r["model"] == name), key=lambda r: r["rank"])
        if not rs:
            raise ValueError(f"No tuning results for model {name!r}")
        best[name] = {k: rs[0][k] for k in ("num_layers", "hidden", "lr")}

        if verbose:
            print(f"{name} top {top_k}:")
            for r in rs[:top_k]:
                print(f"  layers={r['num_layers']} hidden={r['hidden']} lr={r['lr']}  "
                      f"val_acc {r['val_acc']:.3f} ± {r['val_std']:.3f}  val_loss {r['val_loss']:.3f}")
            print(f"  chosen: {best[name]}\n")
    return best


def plot_noise_accuracy(noise_ratios, accuracies, ax=None):
    """Plot mean test accuracy and standard deviation against noise ratio.

    ``accuracies`` maps each model name to a two-dimensional array with shape
    ``[number of noise ratios, number of seeds]``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    styles = {
        "GATv2": {"color": "#b05ac7", "marker": "^"},
        "GAT": {"color": "#168bc2", "marker": "o"},
    }

    x = np.asarray(noise_ratios, dtype=float)
    for name, model_accuracies in accuracies.items():
        values = np.asarray(model_accuracies, dtype=float)
        if values.ndim == 1:
            values = values[:, np.newaxis]
        if values.ndim != 2 or values.shape[0] != x.size:
            raise ValueError(
                f"{name} accuracies must have shape [{x.size}, number of seeds]"
            )

        mean = values.mean(axis=1)
        std = values.std(axis=1)
        style = styles.get(name, {})
        ax.plot(
            x,
            mean,
            label=name,
            linewidth=2,
            marker=style.get("marker", "o"),
            color=style.get("color"),
            markerfacecolor=style.get("color"),
            markeredgecolor="white",
        )
        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=style.get("color"),
            alpha=0.2,
            linewidth=0,
        )

    ax.set_xlabel(r"$p$ - noise ratio")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_xlim(x.min(), x.max())
    fig = ax.get_figure()
    fig.tight_layout()
    return ax
