## Comprehensive benchmark across all output heads and UQ methods.
## Runs 6 configurations × 10 clients, evaluates on held-out TEST set.
##
## Usage:
##   python benchmark_all_heads.py --data_path ../LD2011_2014.txt
##   python benchmark_all_heads.py --data_path ../LD2011_2014.txt --num_clients 2 --epochs 10 --num_samples 1000  # quick smoke test

import sys
sys.path.append('../dev')

import argparse
import time
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from OutputHeads import DeterministicHead, GaussianHead, SplineFlowHead, QuantileHead
from BaseModels import TCN
from DeepEnsemble import DeepEnsemble

# ─── CLI args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Benchmark all output heads across multiple clients")
parser.add_argument('--data_path', type=str, required=True, help='Path to LD2011_2014.txt')
parser.add_argument('--num_samples', type=int, default=1000, help='Number of hourly samples per client')
parser.add_argument('--seq_len', type=int, default=64)
parser.add_argument('--horizon', type=int, default=1)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--epochs', type=int, default=20)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--num_members', type=int, default=5)
parser.add_argument('--channels', type=int, nargs='+', default=[64, 64, 64])
parser.add_argument('--kernel_size', type=int, default=5)
parser.add_argument('--mc_dropout_rate', type=float, default=0.1)
parser.add_argument('--num_mc', type=int, default=20)
parser.add_argument('--num_clients', type=int, default=10, help='Number of clients to test (max 10)')
args = parser.parse_args()

# ─── Constants ───────────────────────────────────────────────────────────────
ALL_CLIENTS = [155, 165, 170, 179, 233, 248, 267, 283, 299, 319]
CLIENTS = ALL_CLIENTS[:args.num_clients]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]

CONFIGS = [
    ("deterministic", "ensemble"),
    ("gaussian",      "ensemble"),
    ("spline",        "ensemble"),
    ("quantile",      "ensemble"),
    ("deterministic", "mc_dropout"),
    ("gaussian",      "mc_dropout"),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Data helpers ────────────────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    print(f"Loading dataset from {path}...")
    df = pd.read_csv(path, sep=";", index_col=0, parse_dates=True, decimal=",")
    df = df.resample("1h").sum()
    print(f"Dataset: {df.shape[0]} hours × {df.shape[1]} clients\n")
    return df


def prepare_data(df: pd.DataFrame, client_idx: int):
    """Returns train_loader, val_loader, test_x, test_y and normalization stats."""
    values = torch.tensor(df.iloc[:, client_idx].values, dtype=torch.float32)
    values = values[:args.num_samples]

    mean_val, std_val = values.mean(), values.std()
    if std_val < 1e-8:
        raise ValueError(f"Client {client_idx} has near-zero std")
    values = (values - mean_val) / std_val

    # Create sequences
    x_list, y_list = [], []
    for i in range(len(values) - args.seq_len - args.horizon + 1):
        x_list.append(values[i:i + args.seq_len])
        y_list.append(values[i + args.seq_len:i + args.seq_len + args.horizon])

    x = torch.stack(x_list).unsqueeze(1)  # (N, 1, seq_len)
    y = torch.stack(y_list)                # (N, horizon)

    # 70 / 15 / 15 split
    n = len(x)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_x, train_y = x[:n_train], y[:n_train]
    val_x, val_y = x[n_train:n_train + n_val], y[n_train:n_train + n_val]
    test_x, test_y = x[n_train + n_val:], y[n_train + n_val:]

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size)

    return train_loader, val_loader, test_x, test_y, n_train, n_val, len(test_x)


# ─── Head config ─────────────────────────────────────────────────────────────
def get_head_config(head_name: str):
    ch = args.channels[-1]
    hz = args.horizon
    configs = {
        "deterministic": (DeterministicHead, dict(in_features=ch, out_features=hz)),
        "gaussian":      (GaussianHead,      dict(in_features=ch, out_features=hz)),
        "spline":        (SplineFlowHead,    dict(in_features=ch, out_features=hz, num_bins=8)),
        "quantile":      (QuantileHead,      dict(in_features=ch, out_features=hz)),
    }
    return configs[head_name]


def get_lr(head_name: str) -> float:
    return 1e-4 if head_name == "spline" else args.lr


def get_grad_clip(head_name: str):
    return 1.0 if head_name == "spline" else None


# ─── Build & train ───────────────────────────────────────────────────────────
def build_and_train(head_name: str, mode: str, train_loader, val_loader):
    head_class, head_kwargs = get_head_config(head_name)
    lr = get_lr(head_name)
    grad_clip = get_grad_clip(head_name)
    dropout = args.mc_dropout_rate if mode == "mc_dropout" else 0.0

    if mode == "ensemble":
        model = DeepEnsemble(
            model_class=TCN,
            num_members=args.num_members,
            in_channels=1,
            num_channels_list=args.channels,
            kernel_size=args.kernel_size,
            output_head_class=head_class,
            output_head_kwargs=head_kwargs,
            dropout=dropout,
        )
        model.to(device)
        model.fit(train_loader, val_loader, epochs=args.epochs, lr=lr, grad_clip=grad_clip)
    else:  # mc_dropout
        model = TCN(
            in_channels=1,
            num_channels_list=args.channels,
            kernel_size=args.kernel_size,
            output_head_class=head_class,
            output_head_kwargs=head_kwargs,
            dropout=dropout,
        )
        model.to(device)
        model.fit(train_loader, val_loader, epochs=args.epochs, lr=lr, grad_clip=grad_clip)

    return model


# ─── Evaluation ──────────────────────────────────────────────────────────────
def evaluate(model, head_name: str, mode: str, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    """Evaluate on test set. Returns dict of metrics."""
    test_x_dev = test_x.to(device)
    metrics = {}

    with torch.no_grad():
        if mode == "ensemble":
            metrics = evaluate_ensemble(model, head_name, test_x_dev, test_y)
        else:
            metrics = evaluate_mc_dropout(model, head_name, test_x_dev, test_y)

    return metrics


def evaluate_ensemble(ensemble: DeepEnsemble, head_name: str, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    metrics = {}

    if head_name == "deterministic":
        mean_pred, epistemic = ensemble.predict_deterministic(test_x)
        point_pred = mean_pred.cpu()
        metrics["epistemic"] = epistemic.mean().item()

    elif head_name == "gaussian":
        mean_mu, total_var, aleatoric, epistemic = ensemble.predict_gaussian(test_x)
        point_pred = mean_mu.cpu()
        metrics["aleatoric"] = aleatoric.mean().item()
        metrics["epistemic"] = epistemic.mean().item()
        # NLL on test set
        log_var = torch.log(total_var)
        nll = 0.5 * (log_var + (test_y.to(device) - mean_mu) ** 2 / total_var).mean()
        metrics["nll"] = nll.item()

    elif head_name == "spline":
        # Sample-based evaluation: 50 forward passes per member
        num_sample_passes = 50
        per_member_samples = []  # list of (num_sample_passes, N_test, horizon) per member
        for m in ensemble.members:
            m.eval()
            member_samples = []
            for _ in range(num_sample_passes):
                out = m(test_x)
                member_samples.append(out[0])  # out = (samples, (w, h, s))
            per_member_samples.append(torch.stack(member_samples))  # (50, N_test, horizon)

        # Aleatoric = average within-member variance (spread of samples from same model)
        within_vars = [s.var(dim=0) for s in per_member_samples]  # each (N_test, horizon)
        aleatoric = torch.stack(within_vars).mean(dim=0)  # avg across members
        metrics["aleatoric"] = aleatoric.mean().item()

        # Epistemic = variance of per-member means (disagreement between models)
        member_means = torch.stack([s.mean(dim=0) for s in per_member_samples])  # (members, N_test, horizon)
        epistemic = member_means.var(dim=0)
        metrics["epistemic"] = epistemic.mean().item()

        # Point prediction = grand mean
        point_pred = member_means.mean(dim=0).cpu()

    elif head_name == "quantile":
        mean_q, var_q = ensemble.predict_quantile(test_x)
        # Point prediction = median (Q0.5, index 2)
        point_pred = mean_q[:, 2, :].cpu()
        # Crossing rate
        diffs = mean_q[:, 1:, :] - mean_q[:, :-1, :]
        metrics["crossing_rate"] = (diffs < 0).float().mean().item() * 100
        # Calibration
        calibration = {}
        for j, q in enumerate(QUANTILES):
            coverage = (test_y.unsqueeze(1).to(device) < mean_q[:, j:j+1, :]).float().mean().item()
            calibration[q] = coverage
        metrics["calibration"] = calibration

        # Aleatoric = average prediction interval width (Q0.9 - Q0.1) across members
        # This captures how wide each member thinks the distribution is
        outputs = ensemble.forward(test_x)  # list of (batch, num_q, out) per member
        member_widths = []
        for o in outputs:
            width = o[:, 4, :] - o[:, 0, :]  # Q0.9 - Q0.1
            member_widths.append(width)
        metrics["aleatoric"] = torch.stack(member_widths).mean().item()

        # Epistemic = variance of median (Q0.5) across members
        member_medians = torch.stack([o[:, 2, :] for o in outputs])  # (members, N_test, out)
        metrics["epistemic"] = member_medians.var(dim=0).mean().item()

    # MSE & MAE (all heads)
    metrics["mse"] = ((point_pred - test_y) ** 2).mean().item()
    metrics["mae"] = (point_pred - test_y).abs().mean().item()
    return metrics


def evaluate_mc_dropout(model: TCN, head_name: str, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    metrics = {}
    mc_outputs = model.mc_forward(test_x, num_mc=args.num_mc)

    if head_name == "deterministic":
        stacked = torch.stack(mc_outputs)  # (num_mc, N_test, horizon)
        point_pred = stacked.mean(dim=0).cpu()
        metrics["mc_spread"] = stacked.std(dim=0).mean().item()

    elif head_name == "gaussian":
        mus = torch.stack([o[0] for o in mc_outputs])
        log_vars = torch.stack([o[1] for o in mc_outputs])
        point_pred = mus.mean(dim=0).cpu()
        metrics["epistemic"] = mus.var(dim=0).mean().item()
        metrics["aleatoric"] = torch.exp(log_vars).mean(dim=0).mean().item()
        metrics["mc_spread"] = mus.std(dim=0).mean().item()

    metrics["mse"] = ((point_pred - test_y) ** 2).mean().item()
    metrics["mae"] = (point_pred - test_y).abs().mean().item()
    return metrics


# ─── Reporting ───────────────────────────────────────────────────────────────
def config_label(head_name: str, mode: str) -> str:
    mode_short = "Ens" if mode == "ensemble" else "MC"
    return f"{head_name.capitalize()} {mode_short}"


def print_header():
    print("\n" + "=" * 90)
    print(f"  BENCHMARK: {args.num_clients} clients | {args.num_samples} samples | "
          f"{args.epochs} epochs | {args.num_members} members | device={device}")
    print("=" * 90)


def print_client_result(head_name: str, mode: str, client_idx: int, metrics: dict, n_test: int):
    label = config_label(head_name, mode)
    parts = [f"  Client {client_idx:>3d} | test={n_test:>4d}"]
    parts.append(f"MSE={metrics['mse']:.6f}")
    parts.append(f"MAE={metrics['mae']:.4f}")
    if "aleatoric" in metrics:
        parts.append(f"Alea={metrics['aleatoric']:.6f}")
    if "epistemic" in metrics:
        parts.append(f"Epis={metrics['epistemic']:.6f}")
    if "mc_spread" in metrics:
        parts.append(f"MC_std={metrics['mc_spread']:.6f}")
    if "nll" in metrics:
        parts.append(f"NLL={metrics['nll']:.4f}")
    if "crossing_rate" in metrics:
        parts.append(f"Cross={metrics['crossing_rate']:.1f}%")
    print(" | ".join(parts))


def aggregate_results(client_results: list[dict]) -> dict:
    """Average metrics across clients."""
    agg = {}
    keys = ["mse", "mae", "aleatoric", "epistemic", "mc_spread", "nll", "crossing_rate"]
    for k in keys:
        vals = [r[k] for r in client_results if k in r]
        if vals:
            agg[k] = np.mean(vals)
            agg[k + "_std"] = np.std(vals)

    # Aggregate calibration
    cal_results = [r["calibration"] for r in client_results if "calibration" in r]
    if cal_results:
        agg["calibration"] = {}
        for q in QUANTILES:
            vals = [c[q] for c in cal_results]
            agg["calibration"][q] = np.mean(vals)

    return agg


def print_summary_table(all_results: dict):
    print("\n\n" + "=" * 90)
    print("  SUMMARY TABLE (averaged across clients, ± std)")
    print("=" * 90)

    # Header
    print(f"\n  {'Config':<22s} {'MSE':>16s} {'MAE':>16s} {'Aleatoric':>14s} {'Epistemic':>14s} {'Extra':>18s}")
    print("  " + "-" * 84)

    for (head_name, mode), agg in all_results.items():
        label = config_label(head_name, mode)
        mse_str = f"{agg['mse']:.6f}±{agg.get('mse_std', 0):.4f}" if "mse" in agg else "—"
        mae_str = f"{agg['mae']:.4f}±{agg.get('mae_std', 0):.4f}" if "mae" in agg else "—"

        alea_str = f"{agg['aleatoric']:.6f}" if "aleatoric" in agg else "—"
        epis_str = f"{agg['epistemic']:.6f}" if "epistemic" in agg else "—"

        extra = ""
        if "mc_spread" in agg:
            extra = f"MC_std={agg['mc_spread']:.6f}"
        if "nll" in agg:
            extra = f"NLL={agg['nll']:.4f}"
        if "crossing_rate" in agg:
            extra = f"Cross={agg['crossing_rate']:.1f}%"
        if not extra:
            extra = "—"

        print(f"  {label:<22s} {mse_str:>16s} {mae_str:>16s} {alea_str:>14s} {epis_str:>14s} {extra:>18s}")

    # Quantile calibration table
    for (head_name, mode), agg in all_results.items():
        if "calibration" in agg:
            print(f"\n  Quantile Calibration ({config_label(head_name, mode)}, averaged across clients):")
            for q in QUANTILES:
                actual = agg["calibration"][q]
                diff = actual - q
                print(f"    Q{q:<4.2f}: expected={q:.2f}, actual={actual:.2f} (diff={diff:+.2f})")

    print("\n" + "=" * 90)


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    df = load_dataset(args.data_path)
    print_header()

    all_results = {}
    total_start = time.time()

    for config_idx, (head_name, mode) in enumerate(CONFIGS):
        label = config_label(head_name, mode)
        print(f"\n{'─' * 90}")
        print(f"  [{config_idx+1}/{len(CONFIGS)}] {label}")
        print(f"{'─' * 90}")

        client_results = []
        config_start = time.time()

        for ci, client_idx in enumerate(CLIENTS):
            print(f"\n  Training {label} on client {client_idx} ({ci+1}/{len(CLIENTS)})...")

            train_loader, val_loader, test_x, test_y, n_train, n_val, n_test = \
                prepare_data(df, client_idx)

            if ci == 0:
                print(f"  Split: train={n_train} | val={n_val} | test={n_test}")

            model = build_and_train(head_name, mode, train_loader, val_loader)
            metrics = evaluate(model, head_name, mode, test_x, test_y)
            metrics["n_test"] = n_test
            client_results.append(metrics)

            print_client_result(head_name, mode, client_idx, metrics, n_test)

        elapsed = time.time() - config_start
        agg = aggregate_results(client_results)
        all_results[(head_name, mode)] = agg
        print(f"\n  {label} done in {elapsed:.0f}s — avg MSE={agg['mse']:.6f}, avg MAE={agg['mae']:.4f}")

    total_elapsed = time.time() - total_start
    print(f"\n  Total time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")

    print_summary_table(all_results)


if __name__ == "__main__":
    main()
