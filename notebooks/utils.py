from copy import deepcopy

import torch
import torch.nn.functional as F
from torch_geometric.nn import GAT


def make_gat(dataset, device):
    return GAT(
        in_channels=dataset.num_features,
        hidden_channels=8,
        num_layers=2,
        out_channels=dataset.num_classes,
        heads=8,
        dropout=0.6,
    ).to(device)


def make_gatv2(dataset, device):
    return GAT(
        in_channels=dataset.num_features,
        hidden_channels=8,
        num_layers=2,
        out_channels=dataset.num_classes,
        heads=8,
        dropout=0.6,
        v2=True,
    ).to(device)


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[mask], data.y[mask]).item()
    acc = (out[mask].argmax(dim=-1) == data.y[mask]).float().mean().item()
    return loss, acc


def train_model(model, data, seed=0, lr=0.005, weight_decay=5e-4, epochs=200):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state = -1.0, None

    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        train_loss, train_acc = evaluate(model, data, data.train_mask)
        val_loss, val_acc = evaluate(model, data, data.val_mask)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val:
            best_val = val_acc
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def run(model_fn, dataset, data, device, seed):
    torch.manual_seed(seed)
    model = model_fn(dataset, device)
    return train_model(model, data, seed=seed)
