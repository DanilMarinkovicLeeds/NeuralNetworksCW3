import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from copy import deepcopy
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import qmc
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GAT

####################### CONSTANTS #######################

DEFAULT_SEEDS = list(range(10))     # 10 seeds for the reported test accuracies
TUNING_SEEDS = [1000, 1001, 1002, 1003, 1004]  # 5 separate seeds, so hyperparameters are
                                    # Not chosen on the runs we then report
EPOCHS = 1000   # Cap. Training stops earlier once the validation loss stops improving
PATIENCE = 50   # Epochs without a lower validation loss before training stops (Shchur et al., 2018)
NOISE_RATIOS = [round(index / 10, 1) for index in range(6)]  # 0, 0.1, ..., 0.5

# Split of Shchur et al. (2018) (see split_data): per class, 20 training and
# 30 validation nodes; every remaining node is a test node.
SPLIT_SEED = 0
TRAIN_PER_CLASS = 20
VAL_PER_CLASS = 30


# Dataset name -> class that builds it (called with root=...)
DATASETS = {
    "Photo": partial(Amazon, name="Photo"),
    "Computers": partial(Amazon, name="Computers"),
}

##############################################

####################### DATASET METHODS #######################

def load_dataset(name, device=None, root="./data", split_seed=SPLIT_SEED):
    """Load a dataset by name, split it with split_data and move it to device.

    Returns (dataset, data, device). The dataset is needed by make_gat and
    make_gatv2 for the feature and class counts. split_seed is changed only by
    the data-split sensitivity check in notebook two.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {list(DATASETS)}")
    device = device or get_device()
    dataset = DATASETS[name](root=root)
    data = split_data(dataset[0], seed=split_seed)
    data.dataset_name, data.split_seed = name, int(split_seed)
    # Identify the exact clean tensors, including their node and edge order.
    data.source_hashes = {
        key: hashlib.sha256(data[key].contiguous().numpy().tobytes()).hexdigest()
        for key in ("x", "y", "edge_index")
    }
    return dataset, data.to(device), device

def split_data(data, seed=SPLIT_SEED):
    """Give data the split of Shchur et al. (2018), the same way in every notebook.

    TRAIN_PER_CLASS training and VAL_PER_CLASS validation nodes are drawn at
    random from each class, with every remaining node in the test set. The
    draw is fixed by seed, so every experiment uses the same split.
    """
    # A separate generator, so the split does not change the global seed state
    generator = torch.Generator().manual_seed(seed)
    masks = {name: torch.zeros(data.num_nodes, dtype=torch.bool)
             for name in ("train_mask", "val_mask", "test_mask")}
    for label in data.y.unique():
        nodes = (data.y == label).nonzero().view(-1)
        nodes = nodes[torch.randperm(nodes.numel(), generator=generator)]
        masks["train_mask"][nodes[:TRAIN_PER_CLASS]] = True
        masks["val_mask"][nodes[TRAIN_PER_CLASS:TRAIN_PER_CLASS + VAL_PER_CLASS]] = True
        masks["test_mask"][nodes[TRAIN_PER_CLASS + VAL_PER_CLASS:]] = True
    for name, mask in masks.items():
        data[name] = mask
    return data


##############################################

def get_device():
    """Use a GPU if one is available."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"







def _build_gat(dataset, device, hparams, v2):
    model = GAT(
        in_channels=dataset.num_features,
        hidden_channels=hparams["hidden"], # Rows of the H_k after stacking the heads
        num_layers=hparams["num_layers"],
        out_channels=dataset.num_classes,
        heads=1, # One head in every layer, so each edge gets a single attention weight to analyse
        dropout=hparams["feat_dropout"], # Feature dropout between layers
        v2=v2,
        # As in Brody et al. (2022), GATv2 uses one weight matrix for both ends of an
        # edge (W = [W'||W']), so it has no extra weights over GAT
        **({"share_weights": True} if v2 else {}),
    )
    # PyG's GAT would also use `dropout` for the attention coefficients of every layer.
    # We tune attention dropout separately from feature dropout, so each layer gets its own value here.
    for conv in model.convs:
        conv.dropout = hparams["attn_dropout"]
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


def train_model(model, data, seed=0, lr=0.005, weight_decay=5e-4, epochs=EPOCHS, patience=PATIENCE):
    started = time.perf_counter()
    # Full-batch training: every step uses the whole graph, so there is no data order
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999), # Adam's defaults, kept fixed (see notebook two)
        eps=1e-8,
        weight_decay=weight_decay, # L2 regularisation
    )

    # Early stopping as in Shchur et al. (2018): stop once the validation loss has not
    # improved for `patience` epochs and keep the weights with the lowest validation loss.
    # len(history["val_loss"]) is the number of epochs the run trained for.
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss, best_state, epochs_without_improvement = float("inf"), None, 0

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

        if val_loss < best_val_loss or best_state is None:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    if data.x.is_cuda:
        torch.cuda.synchronize(data.x.device)
    history["training"] = {"epoch_cap": epochs, "patience": patience,
                           "elapsed_seconds": time.perf_counter() - started}
    return model, history


def run(model_fn, dataset, data, device, seed, hparams, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = model_fn(dataset, device, hparams)
    return train_model(model, data, seed=seed, lr=hparams["lr"],
                       weight_decay=hparams["weight_decay"], epochs=epochs)

MODEL_FNS = [("GAT", make_gat), ("GATv2", make_gatv2)]

# Fixed for both models in every study. The architecture (2 layers, hidden width 64,
# one head) makes GAT and GATv2 differ only in how they score edges.
FIXED_HPARAMS = {
    "num_layers": 2,
    "hidden": 64,
}

# Tuned for each model in every study: the learning rate and the regularisation.
# name: (low, high, log scale). The ranges are the grid of Shchur et al. (2018,
# Appendix C), with a wider learning rate range.
SEARCH_SPACE = {
    "lr": (1e-3, 3e-2, True),
    "weight_decay": (1e-4, 1e-1, True),
    "feat_dropout": (0.2, 0.8, False),
    "attn_dropout": (0.2, 0.8, False),
}
NUM_TRIALS_LOG2 = 5  # 2^5 = 32 trials (a Sobol sequence is balanced only at powers of 2)
SOBOL_SEED = 0       # fixes the scramble, so every study tries the same 32 configurations
CONTROL_TRIAL_INDEX = 0  # preselected shared configuration; never chosen from results


def sobol_grid(m=NUM_TRIALS_LOG2, seed=SOBOL_SEED):
    """2^m configurations from a scrambled Sobol sequence over SEARCH_SPACE (quasi-random
    search), rounded to 3 significant figures. Log-scale ranges are sampled log-uniformly."""
    points = qmc.Sobol(d=len(SEARCH_SPACE), scramble=True, seed=seed).random_base2(m)
    grid = []
    for point in points:  # each coordinate is in [0, 1)
        hparams = dict(FIXED_HPARAMS)
        for u, (name, (low, high, log)) in zip(point, SEARCH_SPACE.items()):
            value = low * (high / low) ** u if log else low + u * (high - low)
            hparams[name] = float(f"{value:.3g}")
        grid.append(hparams)
    return grid


DEFAULT_GRID = sobol_grid()

_METRIC_KEYS = ("model", "val_acc", "val_std", "val_loss", "stop_epochs", "elapsed_seconds", "rank")


def format_hparams(hparams):
    """The tuned hyperparameters of a configuration as text, for printing."""
    return ", ".join(f"{name} {hparams[name]:.3g}" for name in SEARCH_SPACE)


def get_cache_dir():
    """notebooks/results (where the results from the GPU runs are pasted), whether the
    notebook runs from the repo root or from notebooks/."""
    notebook_dir = Path("notebooks") if Path("notebooks").is_dir() else Path(".")
    cache_dir = notebook_dir / "results"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def save_run(study, model_name, seed, model, data, hparams, history,
             phase="evaluation", trial_index=None):
    """Save a selected model and its exact graph description for later attention analysis.

    Called only by full-run branches. Both models share graph.pt for a seed.
    Rebuild the graph from the verified clean dataset plus the ordered fake_edges;
    saved masks preserve the exact split. No additional training or test scoring.
    """
    directory = get_cache_dir() / "models" / study / phase / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    edges = data.edge_index.detach().cpu()
    noise_mask = getattr(data, "noise_mask", torch.zeros(edges.size(1), dtype=torch.bool)).cpu()
    torch.save({
        "schema_version": 1,
        "dataset": data.dataset_name, "split_seed": int(data.split_seed),
        "noise_ratio": float(getattr(data, "noise_ratio", 0.0)),
        "noise_seed": int(seed) if noise_mask.any() else None,
        "num_nodes": int(data.num_nodes), "num_real_edges": int((~noise_mask).sum()),
        "source_hashes": dict(data.source_hashes),
        "fake_edges": edges[:, noise_mask].to(torch.int32), "noise_mask": noise_mask,
        **{key: data[key].detach().cpu() for key in ("train_mask", "val_mask", "test_mask")},
    }, directory / "graph.pt")
    sources = Path(__file__).resolve().parent
    torch.save({
        "schema_version": 1, "study": study, "phase": phase,
        "model": model_name, "seed": int(seed), "trial_index": trial_index,
        "hparams": dict(hparams), "graph_file": "graph.pt",
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "history": history, "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "architecture": {"heads": 1, "activation": "relu", "v2": model_name == "GATv2",
                         "share_weights": model_name == "GATv2"},
        "optimizer": {"name": "Adam", "betas": [0.9, 0.999], "eps": 1e-8},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "torch_geometric": version("torch-geometric"), "numpy": np.__version__,
                        "scipy": version("scipy"), "cuda": torch.version.cuda,
                        "device": str(data.x.device),
                        "gpu": torch.cuda.get_device_name(data.x.device) if data.x.is_cuda else None,
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        "source_sha256": {name: hashlib.sha256((sources / name).read_bytes()).hexdigest()
                          for name in ("utils.py", "notebook_one.ipynb", "notebook_two.ipynb")},
    }, directory / f"{model_name}.pt")


def training_and_tuning(quick, dataset, data, device,
                        cache_name="tuning_results_cache.json",
                        grid=None, seeds=None, epochs=EPOCHS):
    """Grid-search each model on data, ranking configurations by validation accuracy.

    quick=True loads the results from results/<cache_name>; quick=False runs the
    search and overwrites that file. Give every experiment its own cache_name
    (e.g. one per noise level in nb2), so no notebook overwrites another's cache.

    seeds are the training seeds averaged per configuration (default: TUNING_SEEDS,
    the same in nb1 and nb2). data is one graph, or a list with one graph per seed
    (nb2 gives each tuning seed its own noisy graph). Returns (model_fns, results).
    Full runs also retain the first shared trial as a predeclared matched control.
    """
    grid = DEFAULT_GRID if grid is None else grid
    seeds = list(TUNING_SEEDS) if seeds is None else list(seeds)
    graphs = data if isinstance(data, list) else [data] * len(seeds)
    cache_path = get_cache_dir() / cache_name

    if quick:
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Tuning cache not found: {cache_path.resolve()}. "
                "Run once with QUICK = False to create it."
            )
        with cache_path.open() as f:
            results = json.load(f)
        # A cache made with another grid (e.g. before only the learning rate was tuned) is stale
        found = sorted(json.dumps({k: v for k, v in r.items() if k == "model" or k not in _METRIC_KEYS},
                                  sort_keys=True) for r in results)
        expected = sorted(json.dumps({"model": name, **hparams}, sort_keys=True)
                          for name, _ in MODEL_FNS for hparams in grid)
        if found != expected:
            raise ValueError(f"{cache_path.resolve()} was made with a different grid. "
                             "Run once with QUICK = False to recreate it.")
        print(f"Loaded {len(results)} cached tuning results from {cache_path}")
        return MODEL_FNS, results

    partial_path = cache_path.with_name(cache_path.stem + ".partial.json")
    results = []
    for name, fn in MODEL_FNS:
        for i, hparams in enumerate(grid):
            accs, losses, stop_epochs, elapsed_seconds = [], [], [], []
            for seed, graph in zip(seeds, graphs, strict=True):
                model, h = run(fn, dataset, graph, device, seed, hparams, epochs=epochs)
                best_epoch = int(np.argmin(h["val_loss"]))  # the weights train_model keeps
                accs.append(h["val_acc"][best_epoch])
                losses.append(h["val_loss"][best_epoch])
                stop_epochs.append(len(h["val_loss"]))
                elapsed_seconds.append(h["training"]["elapsed_seconds"])
                if i == CONTROL_TRIAL_INDEX:
                    save_run(Path(cache_name).stem, name, seed, model, graph, hparams, h,
                             phase="matched_control", trial_index=i)

            results.append({"model": name, **hparams,
                            "val_acc": float(np.mean(accs)),
                            "val_std": float(np.std(accs)),
                            "val_loss": float(np.mean(losses)),
                            "stop_epochs": stop_epochs, "elapsed_seconds": elapsed_seconds})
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
    with cache_path.with_suffix(".metadata.json").open("w") as f:
        json.dump({"grid": grid, "tuning_seeds": seeds, "epoch_cap": epochs,
                   "patience": PATIENCE, "control_trial_index": CONTROL_TRIAL_INDEX,
                   "checkpoint_metric": "validation cross-entropy",
                   "selection": "mean validation accuracy; validation loss breaks ties"}, f, indent=1)
    partial_path.unlink(missing_ok=True)
    print(f"Saved {len(results)} tuning results to {cache_path}")
    return MODEL_FNS, results


def best_tuned(model_fns, results, top_k=5, verbose=True):
    """Best hyperparameters per model: {"GAT": {**FIXED_HPARAMS, <tuned ones>}, ...}.

    These are hyperparameters, not trained models: pass them to
    run(..., hparams=best[name]) to train a model for each seed.
    """
    best = {}
    for name, _ in model_fns:
        rs = sorted((r for r in results if r["model"] == name), key=lambda r: r["rank"])
        if not rs:
            raise ValueError(f"No tuning results for model {name!r}")
        best[name] = {k: v for k, v in rs[0].items() if k not in _METRIC_KEYS}

        if verbose:
            print(f"{name} top {top_k}:")
            for r in rs[:top_k]:
                print(f"  {format_hparams(r)}  "
                      f"val_acc {r['val_acc']:.3f} ± {r['val_std']:.3f}  val_loss {r['val_loss']:.3f}")
            print(f"  chosen: {best[name]}\n")
    return best


def boundary_check(chosen, margin=0.1):
    """The playbook's boundary check (Godbole et al., 2023) over a list of chosen configurations.

    Counts how many lie in the bottom or top 10% of each search range (on a log scale
    for the log-uniform ones). With evenly spread trials about 10% at each end is
    expected by chance. Many more at one end means that range should be widened.
    """
    print(f"Chosen configurations near the edge of each range (out of {len(chosen)}):")
    for name, (low, high, log) in SEARCH_SPACE.items():
        scale = np.log if log else (lambda value: value)
        positions = [(scale(h[name]) - scale(low)) / (scale(high) - scale(low)) for h in chosen]
        bottom = sum(position < margin for position in positions)
        top = sum(position > 1 - margin for position in positions)
        print(f"  {name:13} bottom 10%: {bottom:3}   top 10%: {top:3}")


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


####################### CACHE HELPERS #######################
# Results from the full GPU runs are saved under results/, so QUICK mode can load them
# instead of retraining. These helpers keep the file handling out of the notebooks.

def load_tuning_cache(cache_name, grid, model_names):
    """Load tuning results from results/<cache_name>, checking they were made with this grid."""
    cache_path = get_cache_dir() / cache_name
    if not cache_path.is_file():
        raise FileNotFoundError(f"Tuning cache not found: {cache_path.resolve()}. "
                                "Run once with QUICK = False to create it.")
    with cache_path.open() as f:
        results = json.load(f)
    # A cache made with another grid is stale
    found = sorted(json.dumps({k: v for k, v in r.items() if k == "model" or k not in _METRIC_KEYS},
                              sort_keys=True) for r in results)
    expected = sorted(json.dumps({"model": name, **hparams}, sort_keys=True)
                      for name in model_names for hparams in grid)
    if found != expected:
        raise ValueError(f"{cache_path.resolve()} was made with a different grid. "
                         "Run once with QUICK = False to recreate it.")
    print(f"Loaded {len(results)} cached tuning results from {cache_path}")
    return results


def save_tuning_progress(cache_name, results):
    """Save the results so far to results/<cache_name stem>.partial.json, in case the run is interrupted."""
    cache_path = get_cache_dir() / cache_name
    with cache_path.with_name(cache_path.stem + ".partial.json").open("w") as f:
        json.dump(results, f, indent=1)


def save_tuning_cache(cache_name, results, grid, seeds, epochs, patience, control_trial_index):
    """Save finished tuning results to results/<cache_name>, with the settings that produced
    them in <cache_name stem>.metadata.json, and delete the progress file."""
    cache_path = get_cache_dir() / cache_name
    with cache_path.open("w") as f:
        json.dump(results, f, indent=1)
    with cache_path.with_suffix(".metadata.json").open("w") as f:
        json.dump({"grid": grid, "tuning_seeds": seeds, "epoch_cap": epochs,
                   "patience": patience, "control_trial_index": control_trial_index,
                   "checkpoint_metric": "validation cross-entropy",
                   "selection": "mean validation accuracy; validation loss breaks ties"}, f, indent=1)
    cache_path.with_name(cache_path.stem + ".partial.json").unlink(missing_ok=True)
    print(f"Saved {len(results)} tuning results to {cache_path}")


def load_checked_results(cache_name, **expected):
    """Load the dict saved in results/<cache_name> by save_results.

    Each keyword argument is a field the cache must match (e.g. seeds=..., hparams=...),
    so results made with other settings are never used by mistake.
    """
    cache_path = get_cache_dir() / cache_name
    if not cache_path.is_file():
        raise FileNotFoundError(f"Results cache not found: {cache_path.resolve()}. "
                                "Run once with QUICK = False to create it.")
    with cache_path.open() as f:
        cached = json.load(f)
    different = [key for key, value in expected.items() if cached.get(key) != value]
    if different:
        raise ValueError(f"{cache_path.resolve()} was made with different {', '.join(different)}. "
                         "Rerun the notebook that made it with QUICK = False.")
    print(f"Loaded cached results from {cache_path}")
    return cached


def save_results(cache_name, **fields):
    """Save the keyword arguments as a dict to results/<cache_name>, for load_checked_results."""
    cache_path = get_cache_dir() / cache_name
    with cache_path.open("w") as f:
        json.dump(fields, f, indent=1)
    print(f"Saved results to {cache_path}")
