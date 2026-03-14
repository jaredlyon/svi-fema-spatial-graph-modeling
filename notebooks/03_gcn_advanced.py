import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import geopandas as gpd

root = Path.cwd()
if not (root / "src").exists():
    root = root.parent
if not (root / "src").exists():
    raise FileNotFoundError("Could not find 'src' folder")
sys.path.insert(0, str(root))
print(f"Project root: {root}")

from src.gcn import (
    ResidualGCNRegressor,
    build_gcn_support,
    build_optimizer,
    count_parameters,
    evaluate_regression,
    get_device,
    make_masks,
    numpy_to_torch_features_targets,
    predict_gcn,
    run_residual_gcn_experiment,
    set_seed,
    stack_split_arrays,
    train_gcn,
)

# Configuration
SEED = 42
set_seed(SEED)
device = get_device()

print(f"Using device: {device}")

processed_dir = root / "data" / "processed"
geo_df = gpd.read_file(processed_dir / "svi_counties.gpkg", layer="counties")
geo_df["FIPS"] = geo_df["FIPS"].astype(str).str.zfill(5)
data = np.load(processed_dir / "svi_processed_splits.npz", allow_pickle=True)

Xlog_train_scaled = data["Xlog_train_scaled"]
Xlog_val_scaled = data["Xlog_val_scaled"]
Xlog_test_scaled = data["Xlog_test_scaled"]

ylog_train_scaled = data["ylog_train_scaled"]
ylog_val_scaled = data["ylog_val_scaled"]
ylog_test_scaled = data["ylog_test_scaled"]

fips_train = pd.Series(data["fips_train"]).astype(str).str.zfill(5).to_numpy()
fips_val = pd.Series(data["fips_val"]).astype(str).str.zfill(5).to_numpy()
fips_test = pd.Series(data["fips_test"]).astype(str).str.zfill(5).to_numpy()

# stacked arrays bc node-level graph representation
(
    X_all,
    y_all,
    train_idx,
    val_idx,
    test_idx,
    node_order,
    split_ids,
    split_sizes,
) = stack_split_arrays(
    Xlog_train_scaled,
    Xlog_val_scaled,
    Xlog_test_scaled,
    ylog_train_scaled,
    ylog_val_scaled,
    ylog_test_scaled,
)

# masks
train_mask, val_mask, test_mask = make_masks(
    n_nodes=X_all.shape[0],
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx,
)

# graph support
fips_all = np.concatenate([fips_train, fips_val, fips_test])
geo_df_aligned = geo_df.set_index("FIPS").loc[fips_all].reset_index()

adjacency_raw, adjacency_norm, adjacency_torch, weights = build_gcn_support(
    geo_df=geo_df_aligned,
    id_column=None,
    add_loops=True,
    use_index=False,
)

# convert
X_torch, y_torch = numpy_to_torch_features_targets(X_all, y_all, device=device)
adjacency_torch = adjacency_torch.to(device)
train_mask = train_mask.to(device)
val_mask = val_mask.to(device)
test_mask = test_mask.to(device)

# config 1 - Match MLP Architecture [128, 64, 32]
print("\nConfiguration 1: Deep Architecture [128, 64, 32] (match MLP)")
advanced_results_1 = run_residual_gcn_experiment(
    adjacency=adjacency_torch,
    X=X_torch,
    y=y_torch,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    hidden_dims=[128, 64, 32],  # <----------
    dropout=0.1,
    use_layer_norm=True,
    use_residual=True,
    lr=1e-3,
    weight_decay=1e-5,
    n_epochs=300,
    patience=30,
    seed=SEED,
    verbose=True,
    evaluate_test=True,
)

print(f"\nParameters: {advanced_results_1['config']['n_parameters']:,}")
print(f"Best epoch: {advanced_results_1['history'].best_epoch}")
print("\nValidation Metrics:")
print(advanced_results_1['val_metrics_scaled'])
print("\nTest Metrics:")
print(advanced_results_1['test_metrics_scaled'])

# config 2 - Extra Deep Architecture [256, 128, 64, 32]
print("\nConfiguration 2: Extra Deep Architecture [256, 128, 64, 32]")
advanced_results_2 = run_residual_gcn_experiment(
    adjacency=adjacency_torch,
    X=X_torch,
    y=y_torch,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    hidden_dims=[256, 128, 64, 32],
    dropout=0.15,
    use_layer_norm=True,
    use_residual=True,
    lr=1e-3,
    weight_decay=1e-4,
    n_epochs=300,
    patience=30,
    seed=SEED,
    verbose=True,
    evaluate_test=True,
)

print(f"\nParameters: {advanced_results_2['config']['n_parameters']:,}")
print(f"Best epoch: {advanced_results_2['history'].best_epoch}")
print("\nValidation Metrics:")
print(advanced_results_2['val_metrics_scaled'])
print("\nTest Metrics:")
print(advanced_results_2['test_metrics_scaled'])

# config 3 - Wide Architecture [256, 256, 128]
print("\nConfiguration 3: Wide Architecture [256, 256, 128]")
advanced_results_3 = run_residual_gcn_experiment(
    adjacency=adjacency_torch,
    X=X_torch,
    y=y_torch,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    hidden_dims=[256, 256, 128],
    dropout=0.2,
    use_layer_norm=True,
    use_residual=True,
    lr=1e-3,
    weight_decay=1e-4,
    n_epochs=300,
    patience=30,
    seed=SEED,
    verbose=True,
    evaluate_test=True,
)

# config 4 - DeepWide Architecture [256, 256, 128, 64, 32]
print("\nConfiguration 4: DeepWide Architecture [256, 256, 128, 64, 32]")
advanced_results_4 = run_residual_gcn_experiment(
    adjacency=adjacency_torch,
    X=X_torch,
    y=y_torch,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    hidden_dims=[256, 256, 128, 64, 32],
    dropout=0.2,
    use_layer_norm=True,
    use_residual=True,
    lr=1e-3,
    weight_decay=1e-4,
    n_epochs=300,
    patience=30,
    seed=SEED,
    verbose=True,
    evaluate_test=True,
)

print(f"\nParameters: {advanced_results_4['config']['n_parameters']:,}")
print(f"Best epoch: {advanced_results_4['history'].best_epoch}")
print("\nValidation Metrics:")
print(advanced_results_4['val_metrics_scaled'])
print("\nTest Metrics:")
print(advanced_results_4['test_metrics_scaled'])

# summary
summary_df = pd.DataFrame({
    "Architecture": [
        "[128, 64, 32]",
        "[256, 128, 64, 32]",
        "[256, 256, 128]",
        "[256, 256, 128, 64, 32]",
    ],
    "Parameters": [
        advanced_results_1['config']['n_parameters'],
        advanced_results_2['config']['n_parameters'],
        advanced_results_3['config']['n_parameters'],
        advanced_results_4['config']['n_parameters'],
    ],
    "Test R²": [
        advanced_results_1['test_metrics_scaled'].iloc[0]['R2'],
        advanced_results_2['test_metrics_scaled'].iloc[0]['R2'],
        advanced_results_3['test_metrics_scaled'].iloc[0]['R2'],
        advanced_results_4['test_metrics_scaled'].iloc[0]['R2'],
    ],
    "Test RMSE": [
        advanced_results_1['test_metrics_scaled'].iloc[0]['RMSE'],
        advanced_results_2['test_metrics_scaled'].iloc[0]['RMSE'],
        advanced_results_3['test_metrics_scaled'].iloc[0]['RMSE'],
        advanced_results_4['test_metrics_scaled'].iloc[0]['RMSE'],
    ],
})

print("\n", summary_df.to_string(index=False))

# print best config
best_idx = summary_df['Test R²'].argmax()
print(f"\nBest: {summary_df.iloc[best_idx]['Architecture']}")
print(f"Test R² = {summary_df.iloc[best_idx]['Test R²']:.4f}")
print(f"Test RMSE = {summary_df.iloc[best_idx]['Test RMSE']:.4f}")
print(f"Parameters = {summary_df.iloc[best_idx]['Parameters']:,}")
