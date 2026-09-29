from __future__ import annotations

from typing import Any, Dict, List, Optional

import copy

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

from src.gcn import (
    TrainHistory,
    count_parameters,
    evaluate_regression,
    evaluate_regression_per_target,
    history_to_dataframe,
    set_seed,
)


"""
Graph Attention Network (GAT) model code for county-level spatial regression.

This module reuses the shared graph-construction, evaluation, and history
utilities defined in src.gcn (Queen contiguity adjacency, train/val/test
masks, regression metrics) and adds a sparse multi-head attention layer and
GAT-specific training loop. Attention is computed only over actual graph
edges (not all node pairs), so cost scales with the number of edges rather
than the number of counties squared.
"""


def build_edge_index(adjacency_with_self_loops: sparse.csr_matrix) -> torch.Tensor:
    """
    Extract a (2, num_edges) edge index tensor from a sparse adjacency matrix.

    Inputs
    ------
    adjacency_with_self_loops : scipy.sparse.csr_matrix
        Binary adjacency matrix (self-loops already added) describing which
        node pairs are connected. Direction does not matter since the Queen
        contiguity graph is symmetric.

    Outputs
    -------
    torch.Tensor
        Long tensor of shape (2, num_edges), where row 0 is source node
        indices and row 1 is destination node indices.
    """
    coo = adjacency_with_self_loops.tocoo()
    edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    return edge_index


def segment_softmax(
    scores: torch.Tensor,
    index: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    """
    Compute a numerically stable softmax over `scores`, grouped by `index`.

    This normalizes attention logits so that, for each destination node, the
    attention weights across its incoming edges sum to one.

    Inputs
    ------
    scores : torch.Tensor
        Attention logits of shape (num_edges, num_heads).
    index : torch.Tensor
        Destination node id for each edge, shape (num_edges,), values in
        [0, num_segments).
    num_segments : int
        Number of nodes (segments) to group by.

    Outputs
    -------
    torch.Tensor
        Normalized attention weights, same shape as `scores`.
    """
    n_edges, n_heads = scores.shape
    idx = index.unsqueeze(1).expand(n_edges, n_heads)

    max_per_node = torch.full(
        (num_segments, n_heads), float("-inf"), device=scores.device, dtype=scores.dtype
    )
    max_per_node.scatter_reduce_(0, idx, scores, reduce="amax", include_self=True)

    shifted = scores - max_per_node.gather(0, idx)
    exp_scores = shifted.exp()

    sum_per_node = torch.zeros(num_segments, n_heads, device=scores.device, dtype=scores.dtype)
    sum_per_node.scatter_add_(0, idx, exp_scores)

    return exp_scores / (sum_per_node.gather(0, idx) + 1e-16)


class GraphAttentionLayer(nn.Module):
    """
    Single multi-head graph attention layer (Velickovic et al., 2018),
    computed sparsely over the provided edge index rather than densely
    over all node pairs.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 1,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.out_features = out_features

        self.linear = nn.Linear(in_features, out_features * n_heads, bias=False)
        self.attn_src = nn.Parameter(torch.empty(n_heads, out_features))
        self.attn_dst = nn.Parameter(torch.empty(n_heads, out_features))

        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n_nodes = x.shape[0]
        src, dst = edge_index[0], edge_index[1]

        Wh = self.linear(x).view(n_nodes, self.n_heads, self.out_features)

        src_scores = (Wh * self.attn_src).sum(dim=-1)
        dst_scores = (Wh * self.attn_dst).sum(dim=-1)

        edge_scores = self.leaky_relu(src_scores[src] + dst_scores[dst])
        attention = self.dropout_layer(segment_softmax(edge_scores, dst, n_nodes))

        messages = Wh[src] * attention.unsqueeze(-1)
        out = torch.zeros(
            n_nodes, self.n_heads, self.out_features, device=x.device, dtype=x.dtype
        )
        out = out.index_add(0, dst, messages)

        return out.reshape(n_nodes, self.n_heads * self.out_features)


class GATRegressor(nn.Module):
    """
    Graph Attention Network for regression. Hidden layers use multi-head
    attention with concatenated heads; the output layer uses a single head
    so the final representation matches `out_features` directly.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        out_features: int,
        num_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.dropout_layer = nn.Dropout(dropout)
        self.activation = nn.ELU()

        layers: List[GraphAttentionLayer] = []

        if num_layers == 1:
            layers.append(
                GraphAttentionLayer(in_features, out_features, n_heads=1, dropout=dropout)
            )
        else:
            layers.append(
                GraphAttentionLayer(in_features, hidden_dim, n_heads=n_heads, dropout=dropout)
            )
            for _ in range(num_layers - 2):
                layers.append(
                    GraphAttentionLayer(
                        hidden_dim * n_heads, hidden_dim, n_heads=n_heads, dropout=dropout
                    )
                )
            layers.append(
                GraphAttentionLayer(
                    hidden_dim * n_heads, out_features, n_heads=1, dropout=dropout
                )
            )

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)

            if i < len(self.layers) - 1:
                x = self.activation(x)
                x = self.dropout_layer(x)

        return x


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """
    Build an Adam optimizer for GAT training.
    """
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_gat(
    model: nn.Module,
    edge_index: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: Optional[nn.Module] = None,
    n_epochs: int = 300,
    patience: int = 30,
    verbose: bool = False,
):
    """
    Train a GAT for regression with early stopping, mirroring src.gcn.train_gcn.
    """
    if criterion is None:
        criterion = nn.MSELoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = -1
    wait = 0

    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        y_pred = model(X, edge_index)
        train_loss = criterion(y_pred[train_mask], y[train_mask])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            y_val_pred = model(X, edge_index)
            val_loss = criterion(y_val_pred[val_mask], y[val_mask])

        train_loss_value = float(train_loss.item())
        val_loss_value = float(val_loss.item())
        train_losses.append(train_loss_value)
        val_losses.append(val_loss_value)

        if verbose and (epoch % 25 == 0 or epoch == n_epochs - 1):
            print(
                f"Epoch {epoch:04d} | "
                f"train_loss={train_loss_value:.6f} | "
                f"val_loss={val_loss_value:.6f}"
            )

        if val_loss_value < best_val_loss:
            best_val_loss = val_loss_value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch:04d}.")
            break

    model.load_state_dict(best_state)
    history = TrainHistory(
        train_loss=train_losses,
        val_loss=val_losses,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )
    return model, history


def predict_gat(
    model: nn.Module,
    edge_index: torch.Tensor,
    X: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """
    Generate predictions from a trained GAT.
    """
    model.eval()
    with torch.no_grad():
        preds = model(X, edge_index)
        if mask is not None:
            preds = preds[mask]
    return preds.detach().cpu().numpy()


def run_gat_experiment(
    edge_index: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: Optional[torch.Tensor] = None,
    hidden_dim: int = 64,
    num_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.0,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    n_epochs: int = 300,
    patience: int = 30,
    seed: int = 42,
    target_names: Optional[List[str]] = None,
    scaler_y=None,
    verbose: bool = False,
    evaluate_test: bool = False,
) -> Dict[str, Any]:
    """
    Run one complete GAT experiment from initialization through evaluation,
    mirroring src.gcn.run_gcn_experiment.
    """
    set_seed(seed)
    device = X.device

    model = GATRegressor(
        in_features=X.shape[1],
        hidden_dim=hidden_dim,
        out_features=y.shape[1],
        num_layers=num_layers,
        n_heads=n_heads,
        dropout=dropout,
    ).to(device)

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)

    model, history = train_gat(
        model=model,
        edge_index=edge_index,
        X=X,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        optimizer=optimizer,
        n_epochs=n_epochs,
        patience=patience,
        verbose=verbose,
    )

    val_pred = predict_gat(model, edge_index, X, mask=val_mask)
    y_val = y[val_mask].detach().cpu().numpy()

    val_metrics_scaled = evaluate_regression(y_val, val_pred)
    val_metrics_per_target_scaled = evaluate_regression_per_target(
        y_val, val_pred, target_names
    )

    y_val_original = None
    val_pred_original = None

    if scaler_y is not None:
        y_val_original = scaler_y.inverse_transform(y_val)
        val_pred_original = scaler_y.inverse_transform(val_pred)

        val_metrics = evaluate_regression(y_val_original, val_pred_original)
        val_metrics_per_target = evaluate_regression_per_target(
            y_val_original, val_pred_original, target_names
        )
    else:
        val_metrics = val_metrics_scaled
        val_metrics_per_target = val_metrics_per_target_scaled

    y_test = None
    test_pred = None
    test_metrics_scaled = None
    test_metrics_per_target_scaled = None
    y_test_original = None
    test_pred_original = None
    test_metrics = None
    test_metrics_per_target = None

    if evaluate_test:
        if test_mask is None:
            raise ValueError("test_mask must be provided when evaluate_test=True.")

        test_pred = predict_gat(model, edge_index, X, mask=test_mask)
        y_test = y[test_mask].detach().cpu().numpy()

        test_metrics_scaled = evaluate_regression(y_test, test_pred)
        test_metrics_per_target_scaled = evaluate_regression_per_target(
            y_test, test_pred, target_names
        )

        if scaler_y is not None:
            y_test_original = scaler_y.inverse_transform(y_test)
            test_pred_original = scaler_y.inverse_transform(test_pred)

            test_metrics = evaluate_regression(y_test_original, test_pred_original)
            test_metrics_per_target = evaluate_regression_per_target(
                y_test_original, test_pred_original, target_names
            )
        else:
            test_metrics = test_metrics_scaled
            test_metrics_per_target = test_metrics_per_target_scaled

    return {
        "model": model,
        "history": history,
        "history_df": history_to_dataframe(history),
        "config": {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "n_epochs": n_epochs,
            "patience": patience,
            "seed": seed,
            "n_parameters": count_parameters(model),
        },
        "y_val": y_val,
        "val_pred": val_pred,
        "val_metrics_scaled": val_metrics_scaled,
        "val_metrics_per_target_scaled": val_metrics_per_target_scaled,
        "y_val_original": y_val_original,
        "val_pred_original": val_pred_original,
        "val_metrics": val_metrics,
        "val_metrics_per_target": val_metrics_per_target,
        "y_test": y_test,
        "test_pred": test_pred,
        "test_metrics_scaled": test_metrics_scaled,
        "test_metrics_per_target_scaled": test_metrics_per_target_scaled,
        "y_test_original": y_test_original,
        "test_pred_original": test_pred_original,
        "test_metrics": test_metrics,
        "test_metrics_per_target": test_metrics_per_target,
    }
