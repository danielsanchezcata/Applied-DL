## Usage examples:
# python debug_all_heads.py --head deterministic --debug
# python debug_all_heads.py --head gaussian --debug
# python debug_all_heads.py --head spline --lr 1e-4 --debug
# python debug_all_heads.py --head quantile --debug
# python debug_all_heads.py --head gaussian --mc_dropout --dropout 0.1 --num_mc 20 --debug
# Add --data_path ../../LD2011_2014.txt if you have the dataset downloaded locally

import sys
sys.path.append('../dev')

import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from OutputHeads import DeterministicHead, GaussianHead, SplineFlowHead, QuantileHead
from BaseModels import TCN
from DeepEnsemble import DeepEnsemble

parser = argparse.ArgumentParser()
parser.add_argument('--head', type=str, default='deterministic',
                    choices=['deterministic', 'gaussian', 'spline', 'quantile'])
parser.add_argument('--seq_len', type=int, default=64)
parser.add_argument('--horizon', type=int, default=1)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--grad_clip', type=float, default=None)
parser.add_argument('--num_members', type=int, default=3)
parser.add_argument('--channels', type=int, nargs='+', default=[64, 64, 64])
parser.add_argument('--kernel_size', type=int, default=5)
parser.add_argument('--dropout', type=float, default=0.0)
parser.add_argument('--client_idx', type=int, default=233) # 100% non zero entries
parser.add_argument('--data_path', type=str, default=None, help='Path to local LD2011_2014.txt')
parser.add_argument('--debug', action='store_true', help='Limit dataset to 1000 samples')
parser.add_argument('--mc_dropout', action='store_true', help='Test MC Dropout (single model, needs dropout > 0)')
parser.add_argument('--num_mc', type=int, default=20, help='Number of MC forward passes')
args = parser.parse_args()

# --- Head configuration ---
HEAD_CONFIG = {
    "deterministic": (DeterministicHead, dict(in_features=args.channels[-1], out_features=args.horizon)),
    "gaussian":      (GaussianHead,      dict(in_features=args.channels[-1], out_features=args.horizon)),
    "spline":        (SplineFlowHead,    dict(in_features=args.channels[-1], out_features=args.horizon, num_bins=8)),
    "quantile":      (QuantileHead,      dict(in_features=args.channels[-1], out_features=args.horizon)),
}

# Auto-set grad_clip for spline if not specified
if args.head == 'spline' and args.grad_clip is None:
    args.grad_clip = 1.0
    print(f"[Auto] Setting grad_clip=1.0 for SplineFlowHead stability")

# Auto-set lower lr for spline if default
if args.head == 'spline' and args.lr == 1e-3:
    args.lr = 1e-4
    print(f"[Auto] Setting lr=1e-4 for SplineFlowHead stability")

output_head_class, output_head_kwargs = HEAD_CONFIG[args.head]
print(f"\n{'='*60}")
print(f"Head: {args.head} | Members: {args.num_members} | Epochs: {args.epochs}")
print(f"LR: {args.lr} | Grad clip: {args.grad_clip} | Dropout: {args.dropout}")
print(f"MC Dropout: {args.mc_dropout} (num_mc={args.num_mc})" if args.mc_dropout else "")
print(f"{'='*60}\n")

# --- Load data ---
if args.data_path is not None:
    df = pd.read_csv(args.data_path, sep=";", index_col=0, parse_dates=True, decimal=",")
else:
    import zipfile, io, urllib.request
    DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip"
    print("Downloading dataset from UCI...")
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(DATA_URL).read())) as z:
        df = pd.read_csv(z.open("LD2011_2014.txt"), sep=";", index_col=0, parse_dates=True, decimal=",")
df = df.resample("1h").sum()
values = torch.tensor(df.iloc[:, args.client_idx].values, dtype=torch.float32)
if args.debug:
    values = values[:1000]

# Normalize
mean, std = values.mean(), values.std()
if std < 1e-8:
    raise ValueError(f"Client {args.client_idx} has near-zero std ({std:.2e}). Try a different --client_idx.")
values = (values - mean) / std
print(f"Data: {len(values)} samples (mean={mean:.4f}, std={std:.4f})")

# --- Create sequences ---
x_list, y_list = [], []
for i in range(len(values) - args.seq_len - args.horizon + 1):
    x_list.append(values[i:i + args.seq_len])
    y_list.append(values[i + args.seq_len:i + args.seq_len + args.horizon])

x = torch.stack(x_list).unsqueeze(1)  # (N, 1, SEQ_LEN)
y = torch.stack(y_list)                # (N, HORIZON)

# --- Split ---
n_train = int(0.8 * len(x))
train_ds = TensorDataset(x[:n_train], y[:n_train])
val_ds = TensorDataset(x[n_train:], y[n_train:])
train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=args.batch_size)
print(f"Train: {n_train} | Val: {len(x) - n_train}\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== MC Dropout mode: single model =====
if args.mc_dropout:
    if args.dropout <= 0:
        print("WARNING: MC Dropout requires dropout > 0. Set --dropout 0.1 or higher.")

    print(f"--- MC Dropout mode (single TCN, dropout={args.dropout}) ---\n")
    model = TCN(
        in_channels=1,
        num_channels_list=args.channels,
        kernel_size=args.kernel_size,
        output_head_class=output_head_class,
        output_head_kwargs=output_head_kwargs,
        dropout=args.dropout,
    )
    model.to(device)
    model.fit(train_loader, val_loader, epochs=args.epochs, lr=args.lr, grad_clip=args.grad_clip)

    # MC inference
    sample_x = x[:8].to(device)
    mc_outputs = model.mc_forward(sample_x, num_mc=args.num_mc)

    print(f"\n--- MC Dropout Inference ({args.num_mc} passes) ---")
    if args.head == "gaussian":
        mus = torch.stack([o[0] for o in mc_outputs])       # (num_mc, batch, out)
        log_vars = torch.stack([o[1] for o in mc_outputs])   # (num_mc, batch, out)
        epistemic = mus.var(dim=0)
        aleatoric = torch.exp(log_vars).mean(dim=0)
        print(f"Mean mu: {mus.mean(dim=0).squeeze().tolist()}")
        print(f"Epistemic (mu var across MC passes): {epistemic.mean():.6f}")
        print(f"Aleatoric (mean predicted var): {aleatoric.mean():.6f}")
    elif args.head == "spline":
        samples = torch.stack([o[0] for o in mc_outputs])  # (num_mc, batch, out)
        print(f"Mean prediction: {samples.mean(dim=0).squeeze().tolist()}")
        print(f"MC spread (std): {samples.std(dim=0).mean():.6f}")
    elif args.head == "quantile":
        stacked = torch.stack(mc_outputs)  # (num_mc, batch, num_q, out)
        print(f"Median prediction (mean across MC): {stacked[:, :, 2, :].mean(dim=0).squeeze().tolist()}")
        print(f"MC spread (std of median): {stacked[:, :, 2, :].std(dim=0).mean():.6f}")
    else:
        stacked = torch.stack(mc_outputs)  # (num_mc, batch, out)
        print(f"Mean prediction: {stacked.mean(dim=0).squeeze().tolist()}")
        mc_spread = stacked.std(dim=0).mean()
        print(f"MC spread (std): {mc_spread:.6f}")
        if mc_spread < 1e-6:
            print("WARNING: MC spread is near-zero. Dropout may be 0 or too small.")

# ===== Ensemble mode =====
else:
    ensemble = DeepEnsemble(
        model_class=TCN,
        num_members=args.num_members,
        in_channels=1,
        num_channels_list=args.channels,
        kernel_size=args.kernel_size,
        output_head_class=output_head_class,
        output_head_kwargs=output_head_kwargs,
        dropout=args.dropout,
    )
    ensemble.to(device)
    ensemble.fit(train_loader, val_loader, epochs=args.epochs, lr=args.lr, grad_clip=args.grad_clip)

    # Inference
    sample_x = x[:8].to(device)
    sample_y = y[:8]

    print(f"\n--- Ensemble Inference ({args.head} head, {args.num_members} members) ---")

    if args.head == "gaussian":
        mean_mu, total_var, aleatoric, epistemic = ensemble.predict_gaussian(sample_x)
        mean_std = torch.sqrt(total_var)
        print(f"Mean mu: {mean_mu.squeeze().tolist()}")
        print(f"Mean std: {mean_std.squeeze().tolist()}")
        print(f"Aleatoric (mean): {aleatoric.mean():.6f}")
        print(f"Epistemic (mean): {epistemic.mean():.6f}")
        print(f"Target:   {sample_y.squeeze().tolist()}")

    elif args.head == "spline":
        outputs = ensemble.forward(sample_x)
        # Each output is (samples, (widths, heights, slopes))
        # Run multiple forward passes to get sample-based uncertainty
        all_samples = []
        for _ in range(50):
            outs = ensemble.forward(sample_x)
            for o in outs:
                all_samples.append(o[0])
        stacked = torch.stack(all_samples)  # (50*members, batch, out)
        print(f"Mean prediction: {stacked.mean(dim=0).squeeze().tolist()}")
        print(f"Std prediction:  {stacked.std(dim=0).squeeze().tolist()}")
        print(f"Target:          {sample_y.squeeze().tolist()}")

    elif args.head == "quantile":
        mean_q, var_q = ensemble.predict_quantile(sample_x)
        # mean_q: (batch, num_quantiles, out)
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        for j, q in enumerate(quantiles):
            print(f"  Q{q}: {mean_q[:, j, :].squeeze().tolist()}")
        print(f"  Target: {sample_y.squeeze().tolist()}")
        # Check quantile ordering
        diffs = mean_q[:, 1:, :] - mean_q[:, :-1, :]
        crossing_pct = (diffs < 0).float().mean() * 100
        print(f"  Quantile crossing rate: {crossing_pct:.1f}%")

        # Calibration check on validation set
        print("\n--- Quantile Calibration (validation set) ---")
        ensemble.eval()
        all_q_preds = []
        all_targets = []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                mean_vq, _ = ensemble.predict_quantile(vx)
                all_q_preds.append(mean_vq.cpu())
                all_targets.append(vy)
        all_q_preds = torch.cat(all_q_preds)  # (N_val, num_q, out)
        all_targets = torch.cat(all_targets)    # (N_val, out)
        for j, q in enumerate(quantiles):
            coverage = (all_targets.unsqueeze(1) < all_q_preds[:, j:j+1, :]).float().mean()
            print(f"  Q{q}: expected={q:.2f}, actual={coverage:.2f}")

    else:  # deterministic
        mean_pred, epistemic = ensemble.predict_deterministic(sample_x)
        print(f"Mean pred: {mean_pred.squeeze().tolist()}")
        print(f"Epistemic: {epistemic.squeeze().tolist()}")
        print(f"Target:    {sample_y.squeeze().tolist()}")

print("\nDone!")
