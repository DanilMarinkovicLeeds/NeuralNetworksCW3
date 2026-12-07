import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from functools import partial

import numpy as np
import torch
from torch_geometric.datasets import Amazon

# Deterministic GPU training. With the uv.lock environment on the same GPU model, a rerun then gives
# exactly the same results. Without it the GPU adds numbers in a different order on every run.
# cuBLAS reads this setting when CUDA starts, which happens later than this import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# warn_only=True warns instead of stopping if an operation has no deterministic version.
torch.use_deterministic_algorithms(True, warn_only=True)

####################### CONSTANTS #######################

DEFAULT_SEEDS = list(range(10))     # 10 seeds for the reported test accuracies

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

    Returns (dataset, data, device). The dataset gives the models the feature and
    class counts. split_seed is changed only by the data-split sensitivity check
    in notebook two.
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


####################### CACHE HELPERS #######################
# Results from the full GPU runs are saved under results/, so QUICK mode can load them
# instead of retraining. These helpers keep the file handling out of the notebooks.

# Fields of a tuning result that are metrics rather than hyperparameters
_METRIC_KEYS = ("model", "val_acc", "val_std", "val_loss", "stop_epochs", "elapsed_seconds", "rank")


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


def load_tuning_cache(cache_name, grid, model_names, patience=None):
    """Load tuning results from results/<cache_name>, checking they were made with this grid.

    If patience is given, the patience saved in <cache_name stem>.metadata.json must match it too.
    """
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
    if patience is not None:
        metadata_path = cache_path.with_suffix(".metadata.json")
        made_with = json.loads(metadata_path.read_text()).get("patience") if metadata_path.is_file() else None
        if made_with != patience:
            raise ValueError(f"{cache_path.resolve()} was not made with patience {patience}. "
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
