"""Sample solutions to the coding exercises of notebook_three.ipynb.

The exercise cells in the notebook raise NotImplementedError until they are finished. The cells that
use them call run_or_solution(...), which falls back to the sample solutions below, so the notebook
runs from top to bottom either way. The "Show solution" block below each exercise shows the same code.
"""
from random import sample

import numpy as np
import torch


def leaky_relu(z, slope=0.2):
    """Elementwise LeakyReLU. `slope` is the gradient for negative inputs."""
    return np.where(z > 0, z, slope * z)


def softmax_cols(S):
    """Softmax applied separately to each column of S (numerically stable)."""
    E = np.exp(S - S.max(axis=0, keepdims=True))
    return E / E.sum(axis=0, keepdims=True)


def softmask(S, mask):
    """UDL's Softmask[S, A + I]. Hide the non-neighbours, then softmax each column."""
    S = np.where(mask == 0, -1e20, S)  # exp(-1e20) is 0, so non-neighbours get no attention
    return softmax_cols(S)


def static_attention(X, mask, omega, beta, phi, slope=0.2):
    """GAT (Veličković et al., 2018). Returns P, where P[m, n] is the attention query n pays to key m."""
    N = X.shape[1]
    X_prime = beta + omega @ X  # transform every node: column m is h'_m
    S = np.zeros((N, N))
    for m in range(N):          # key
        for n in range(N):      # query
            S[m, n] = leaky_relu(phi[:, 0] @ np.concatenate([X_prime[:, m], X_prime[:, n]]), slope)
    return softmask(S, mask)


def dynamic_attention(X, mask, omega, beta, phi, slope=0.2):
    """GATv2 (Brody et al., 2022). Same inputs and output as static_attention, other parameter shapes."""
    N = X.shape[1]
    S = np.zeros((N, N))
    for m in range(N):          # key
        for n in range(N):      # query
            S[m, n] = phi[:, 0] @ leaky_relu(omega @ np.concatenate([X[:, m], X[:, n]]) + beta[:, 0], slope)
    return softmask(S, mask)


def add_edge_noise(edge_index, num_nodes, p):
    """The noise function of our experiments (notebook_two.ipynb), adapted from the code of Brody et al.

    Adds floor(p * number of edges) new directed edges between random pairs of nodes, skipping
    self-loops and pairs that are already connected. Returns the original edges followed by the
    new ones together with a Boolean mask that is True for the new (noisy) edges.
    """
    edge_set = set(map(tuple, edge_index.transpose(0, 1).tolist()))
    num_of_new_edge = int(edge_index.size(1) * p)
    to_add = []
    # Draw more candidate pairs than needed, since some are self-loops or existing edges.
    new_edges = sample(range(1, num_nodes**2 + 1), num_of_new_edge + len(edge_set) + num_nodes)
    c = 0
    for i in new_edges:
        if c >= num_of_new_edge:
            break
        s = ((i - 1) // num_nodes) + 1  # turn the number i into a pair of nodes (s, t)
        t = i - (s - 1) * num_nodes
        s -= 1
        t -= 1
        if s != t and (s, t) not in edge_set:
            c += 1
            to_add.append([s, t])
            edge_set.add((s, t))
    print(f"num of added edges: {len(to_add)}")

    noise_edges = torch.LongTensor(to_add).reshape(-1, 2).transpose(0, 1)  # shape [2, 0] when nothing is added
    new_edge_index = torch.cat([edge_index.to("cpu"), noise_edges], dim=1)
    noise_mask = torch.cat([torch.zeros(edge_index.size(1), dtype=torch.bool),
                            torch.ones(noise_edges.size(1), dtype=torch.bool)])
    return new_edge_index, noise_mask


SOLUTIONS = {f.__name__: f for f in (softmask, static_attention, dynamic_attention, add_edge_noise)}


def run_or_solution(function, *args, **kwargs):
    """Call your `function`. If it is not finished yet (it raises NotImplementedError), use the sample solution."""
    try:
        return function(*args, **kwargs)
    except NotImplementedError as error:
        unfinished = error.args[0] if error.args else function.__name__
        if unfinished == function.__name__:
            print(f"`{unfinished}` is not finished yet, so this cell uses the sample solution for now.")
        else:
            print(f"`{unfinished}` is not finished yet, so `{function.__name__}` uses the sample solution for now.")
        return SOLUTIONS[function.__name__](*args, **kwargs)
