## Cross-client benchmark: train ONE model on multiple clients, test on HELD-OUT clients.
## Tests zero-shot generalization — can the model predict for households it has never seen?
##
## Usage:
##   python benchmark_cross_client.py --data_path ../LD2011_2014.txt
##   python benchmark_cross_client.py --data_path ../LD2011_2014.txt --num_train_clients 4 --num_test_clients 1 --epochs 10 --num_samples 1000  # quick smoke test

import sys
sys.path.append('../dev')

import argparse
import time
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from OutputHeads import DeterministicHead, GaussianHead, SplineFlowHead, QuantileHead
from BaseModels import TCN
from DeepEnsemble import DeepEnsemble

# ─── CLI args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Cross-client zero-shot benchmark")
parser.add_argument('--data_path', type=str, required=True, help='Path to LD2011_2014.txt')
parser.add_argument('--num_samples', type=int, default=1000, help='Hourly samples per client')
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
parser.add_argument('--num_train_clients', type=int, default=8)
parser.add_argument('--num_test_clients', type=int, default=2)
args = parser.parse_args()

# ─── Constants ───────────────────────────────────────────────────────────────
# 10 clients with 100% non-zero entries
ALL_CLIENTS = [155, 165, 170, 179, 233, 248, 267, 283, 299, 319]
TRAIN_CLIENTS = ALL_CLIENTS[:args.num_train_clients]
TEST_CLIENTS = ALL_CLIENTS[args.num_train_clients:args.num_train_clients + args.num_test_clients]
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


def make_sequences(df: pd.DataFrame, client_idx: int):
    """Create normalized sequences for a single client. Returns x, y, (mean, std)."""
    values = torch.tensor(df.iloc[:, client_idx].values, dtype=torch.float32)
    values = values[:args.num_samples]

    mean_val, std_val = values.mean(), values.std()
    if std_val < 1e-8:
        raise ValueError(f"Client {client_idx} has near-zero std")
    values = (values - mean_val) / std_val

    x_list, y_list = [], []
    for i in range(len(values) - args.seq_len - args.horizon + 1):
        x_list.append(values[i:i + args.seq_len])
        y_list.append(values[i + args.seq_len:i + args.seq_len + args.horizon])

    x = torch.stack(x_list).unsqueeze(1)  # (N, 1, seq_len)
    y = torch.stack(y_list)                # (N, horizon)
    return x, y, (mean_val.item(), std_val.item())


def prepare_cross_client_data(df: pd.DataFrame):
    """
    Build pooled training data from TRAIN_CLIENTS (with 80/20 train/val split per client),
    and separate test sets for each TEST_CLIENT.
    """
    # --- Training clients: pool data, split each into train/val ---
    all_train_datasets = []
    all_val_datasets = []
    train_info = {}

    for client_idx in TRAIN_CLIENTS:
        x, y, stats = make_sequences(df, client_idx)
        n = len(x)
        n_train = int(0.8 * n)
        all_train_datasets.append(TensorDataset(x[:n_train], y[:n_train]))
        all_val_datasets.append(TensorDataset(x[n_train:], y[n_train:]))
        train_info[client_idx] = {"total": n, "train": n_train, "val": n - n_train, "stats": stats}

    pooled_train = ConcatDataset(all_train_datasets)
    pooled_val = ConcatDataset(all_val_datasets)

    train_loader = DataLoader(pooled_train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(pooled_val, batch_size=args.batch_size)

    # --- Test clients: entirely held out ---
    test_data = {}
    for client_idx in TEST_CLIENTS:
        x, y, stats = make_sequences(df, client_idx)
        test_data[client_idx] = {"x": x, "y": y, "n": len(x), "stats": stats}

    return train_loader, val_loader, train_info, test_data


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
    else:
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
def evaluate_on_client(model, head_name: str, mode: str, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    """Evaluate model on a single held-out client's data."""
    test_x_dev = test_x.to(device)
    metrics = {}

    with torch.no_grad():
        if mode == "ensemble":
            metrics = _eval_ensemble(model, head_name, test_x_dev, test_y)
        else:
            metrics = _eval_mc(model, head_name, test_x_dev, test_y)

    return metrics


def _eval_ensemble(ensemble, head_name, test_x, test_y):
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
        log_var = torch.log(total_var)
        nll = 0.5 * (log_var + (test_y.to(device) - mean_mu) ** 2 / total_var).mean()
        metrics["nll"] = nll.item()

    elif head_name == "spline":
        num_sample_passes = 50
        per_member_samples = []
        for m in ensemble.members:
            m.eval()
            member_samples = []
            for _ in range(num_sample_passes):
                out = m(test_x)
                member_samples.append(out[0])
            per_member_samples.append(torch.stack(member_samples))

        within_vars = [s.var(dim=0) for s in per_member_samples]
        aleatoric = torch.stack(within_vars).mean(dim=0)
        metrics["aleatoric"] = aleatoric.mean().item()

        member_means = torch.stack([s.mean(dim=0) for s in per_member_samples])
        epistemic = member_means.var(dim=0)
        metrics["epistemic"] = epistemic.mean().item()

        point_pred = member_means.mean(dim=0).cpu()

    elif head_name == "quantile":
        mean_q, var_q = ensemble.predict_quantile(test_x)
        point_pred = mean_q[:, 2, :].cpu()

        diffs = mean_q[:, 1:, :] - mean_q[:, :-1, :]
        metrics["crossing_rate"] = (diffs < 0).float().mean().item() * 100

        calibration = {}
        for j, q in enumerate(QUANTILES):
            coverage = (test_y.unsqueeze(1).to(device) < mean_q[:, j:j+1, :]).float().mean().item()
            calibration[q] = coverage
        metrics["calibration"] = calibration

        outputs = ensemble.forward(test_x)
        member_widths = [o[:, 4, :] - o[:, 0, :] for o in outputs]
        metrics["aleatoric"] = torch.stack(member_widths).mean().item()
        member_medians = torch.stack([o[:, 2, :] for o in outputs])
        metrics["epistemic"] = member_medians.var(dim=0).mean().item()

    metrics["mse"] = ((point_pred - test_y) ** 2).mean().item()
    metrics["mae"] = (point_pred - test_y).abs().mean().item()

    # Persistence baseline: predict last value of input sequence
    # (test_x shape is (N, 1, seq_len), last value = test_x[:, 0, -1])
    persistence_pred = test_x[:, 0, -1:].cpu()  # (N, 1)
    metrics["persistence_mse"] = ((persistence_pred - test_y) ** 2).mean().item()
    metrics["persistence_mae"] = (persistence_pred - test_y).abs().mean().item()

    return metrics


def _eval_mc(model, head_name, test_x, test_y):
    metrics = {}
    mc_outputs = model.mc_forward(test_x, num_mc=args.num_mc)

    if head_name == "deterministic":
        stacked = torch.stack(mc_outputs)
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

    persistence_pred = test_x[:, 0, -1:].cpu()
    metrics["persistence_mse"] = ((persistence_pred - test_y) ** 2).mean().item()
    metrics["persistence_mae"] = (persistence_pred - test_y).abs().mean().item()

    return metrics


# ─── Reporting ───────────────────────────────────────────────────────────────
def config_label(head_name: str, mode: str) -> str:
    mode_short = "Ens" if mode == "ensemble" else "MC"
    return f"{head_name.capitalize()} {mode_short}"


def print_setup(train_info, test_data):
    total_train = sum(v["train"] for v in train_info.values())
    total_val = sum(v["val"] for v in train_info.values())
    total_test = sum(v["n"] for v in test_data.values())

    print("\n" + "=" * 90)
    print("  CROSS-CLIENT ZERO-SHOT BENCHMARK")
    print("=" * 90)
    print(f"\n  Training clients ({len(TRAIN_CLIENTS)}): {TRAIN_CLIENTS}")
    for c, info in train_info.items():
        print(f"    Client {c}: {info['train']} train + {info['val']} val sequences "
              f"(mean={info['stats'][0]:.1f}, std={info['stats'][1]:.1f})")
    print(f"  Pooled training set: {total_train} train + {total_val} val sequences")

    print(f"\n  Test clients ({len(TEST_CLIENTS)}): {TEST_CLIENTS}  [NEVER seen during training]")
    for c, info in test_data.items():
        print(f"    Client {c}: {info['n']} test sequences "
              f"(mean={info['stats'][0]:.1f}, std={info['stats'][1]:.1f})")

    print(f"\n  Config: {args.epochs} epochs | {args.num_members} members | "
          f"batch={args.batch_size} | lr={args.lr} | device={device}")
    print("=" * 90)


def print_summary(all_results: dict):
    print("\n\n" + "=" * 90)
    print("  CROSS-CLIENT RESULTS (per held-out client)")
    print("=" * 90)

    # Header
    print(f"\n  {'Config':<22s} {'Client':>7s} {'MSE':>10s} {'MAE':>8s} "
          f"{'Persist MSE':>12s} {'Alea':>10s} {'Epis':>10s} {'Extra':>16s}")
    print("  " + "-" * 96)

    for (head_name, mode), client_metrics in all_results.items():
        label = config_label(head_name, mode)
        for client_idx, m in client_metrics.items():
            mse_str = f"{m['mse']:.6f}"
            mae_str = f"{m['mae']:.4f}"
            pers_str = f"{m['persistence_mse']:.6f}"
            alea_str = f"{m.get('aleatoric', 0):.6f}" if "aleatoric" in m else "—"
            epis_str = f"{m.get('epistemic', 0):.6f}" if "epistemic" in m else "—"

            extra = ""
            if "mc_spread" in m:
                extra = f"MC={m['mc_spread']:.4f}"
            if "nll" in m:
                extra = f"NLL={m['nll']:.4f}"
            if "crossing_rate" in m:
                extra = f"Cross={m['crossing_rate']:.1f}%"
            if not extra:
                extra = "—"

            print(f"  {label:<22s} {client_idx:>7d} {mse_str:>10s} {mae_str:>8s} "
                  f"{pers_str:>12s} {alea_str:>10s} {epis_str:>10s} {extra:>16s}")
        print()

    # Averaged summary
    print("  " + "-" * 96)
    print(f"  {'Config':<22s} {'Avg MSE':>10s} {'Avg MAE':>8s} {'Persist':>12s} "
          f"{'Skill':>8s} {'Alea':>10s} {'Epis':>10s}")
    print("  " + "-" * 96)

    for (head_name, mode), client_metrics in all_results.items():
        label = config_label(head_name, mode)
        mses = [m["mse"] for m in client_metrics.values()]
        maes = [m["mae"] for m in client_metrics.values()]
        pers = [m["persistence_mse"] for m in client_metrics.values()]

        avg_mse = np.mean(mses)
        avg_mae = np.mean(maes)
        avg_pers = np.mean(pers)
        # Skill score: how much better than persistence (1 = perfect, 0 = same, <0 = worse)
        skill = 1.0 - (avg_mse / avg_pers) if avg_pers > 0 else 0.0

        aleas = [m["aleatoric"] for m in client_metrics.values() if "aleatoric" in m]
        episs = [m["epistemic"] for m in client_metrics.values() if "epistemic" in m]
        alea_str = f"{np.mean(aleas):.6f}" if aleas else "—"
        epis_str = f"{np.mean(episs):.6f}" if episs else "—"

        print(f"  {label:<22s} {avg_mse:>10.6f} {avg_mae:>8.4f} {avg_pers:>12.6f} "
              f"{skill:>+8.1%} {alea_str:>10s} {epis_str:>10s}")

    # Quantile calibration
    for (head_name, mode), client_metrics in all_results.items():
        cals = [m["calibration"] for m in client_metrics.values() if "calibration" in m]
        if cals:
            print(f"\n  Quantile Calibration ({config_label(head_name, mode)}, avg across test clients):")
            for q in QUANTILES:
                actual = np.mean([c[q] for c in cals])
                diff = actual - q
                print(f"    Q{q:<4.2f}: expected={q:.2f}, actual={actual:.2f} (diff={diff:+.2f})")

    print("\n" + "=" * 90)


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    df = load_dataset(args.data_path)

    # Prepare data: pool train clients, hold out test clients
    train_loader, val_loader, train_info, test_data = prepare_cross_client_data(df)
    print_setup(train_info, test_data)

    all_results = {}
    total_start = time.time()

    for config_idx, (head_name, mode) in enumerate(CONFIGS):
        label = config_label(head_name, mode)
        print(f"\n{'─' * 90}")
        print(f"  [{config_idx+1}/{len(CONFIGS)}] Training {label} on {len(TRAIN_CLIENTS)} pooled clients...")
        print(f"{'─' * 90}")

        config_start = time.time()

        # Train ONE model on all training clients
        model = build_and_train(head_name, mode, train_loader, val_loader)

        # Test on each held-out client
        client_metrics = {}
        for client_idx, td in test_data.items():
            metrics = evaluate_on_client(model, head_name, mode, td["x"], td["y"])
            client_metrics[client_idx] = metrics
            print(f"  Test client {client_idx}: MSE={metrics['mse']:.6f} | "
                  f"MAE={metrics['mae']:.4f} | Persistence MSE={metrics['persistence_mse']:.6f}")

        all_results[(head_name, mode)] = client_metrics

        elapsed = time.time() - config_start
        avg_mse = np.mean([m["mse"] for m in client_metrics.values()])
        print(f"  {label} done in {elapsed:.0f}s — avg test MSE={avg_mse:.6f}")

    total_elapsed = time.time() - total_start
    print(f"\n  Total time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")

    print_summary(all_results)


if __name__ == "__main__":
    main()
