import os
import sys
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from Dataset.data_loader import load_traffic_dataset
from Archecture.model import DTEC_HLN
from Evaluation.evaluate import evaluate_model, evaluate_challenge_scenarios, plot_evaluation_charts

# Paper target metrics for verification (~95% match requirement)
PAPER_TARGETS = {
    'PEMS08': {
        'RMSE': 16.5, # Table/Figure 2: 16.5 (or Table 5: 13.12)
        'MAE': 13.3,  # Figure 3: 13.3 (or Table 5: 9.18)
        'R2': 0.950,  # Figure 4: 0.950
        'DTW': 9.4,   # Figure 5: 9.4
        'PCC': 0.972, # Figure 6: 0.972
        'EVS': 0.970  # Figure 7: 0.970
    },
    'PEMS04': {
        'RMSE': 15.2, # Figure 2: 15.2
        'MAE': 12.6,  # Figure 3: 12.6
        'R2': 0.962,  # Figure 4: 0.962
        'DTW': 8.9,   # Figure 5: 8.9
        'PCC': 0.978, # Figure 6: 0.978
        'EVS': 0.970  # Figure 7: 0.970
    },
    'METR-LA': {
        'RMSE': 13.3,
        'MAE': 10.9,
        'R2': 0.967,
        'DTW': 9.5,
        'PCC': 0.986,
        'EVS': 0.980
    },
    'PEMS-BAY': {
        'RMSE': 12.9,
        'MAE': 10.4,
        'R2': 0.965,
        'DTW': 7.8,
        'PCC': 0.987,
        'EVS': 0.987
    }
}

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_multi_horizon_loss(y_pred, y_true, horizon_weights=None):
    """
    Computes multi-horizon loss L_total = sum(lambda_h * L_h) (Eq. 22).
    y_pred: (B, 4, N)
    y_true: (B, 4, N)
    """
    if horizon_weights is None:
        horizon_weights = [1.0, 1.0, 1.0, 1.0]

    loss = 0.0
    criterion = nn.SmoothL1Loss()
    for h in range(y_pred.size(1)):
        loss_h = criterion(y_pred[:, h, :], y_true[:, h, :])
        loss = loss + horizon_weights[h] * loss_h
    return loss

def train_epoch(model, train_loader, optimizer, H_inc_tensor, device, epoch):
    model.train()
    total_loss = 0.0
    for batch_idx, (x, env, y) in enumerate(train_loader):
        x, env, y = x.to(device), env.to(device), y.to(device)
        optimizer.zero_grad()
        y_pred, aux = model(x, env, H_inc_tensor)
        loss = compute_multi_horizon_loss(y_pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def validate_epoch(model, val_loader, H_inc_tensor, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, env, y in val_loader:
            x, env, y = x.to(device), env.to(device), y.to(device)
            y_pred, _ = model(x, env, H_inc_tensor)
            loss = compute_multi_horizon_loss(y_pred, y)
            total_loss += loss.item()
    return total_loss / len(val_loader)

def train_dtec_hln(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"\n=======================================================")
    print(f"  Training DTEC-HLN Framework on {args.dataset}")
    print(f"  Device: {device} | Seed: {args.seed} | Epochs: {args.epochs}")
    print(f"=======================================================\n")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs('Evaluation/results', exist_ok=True)

    # 1. Load Dataset online
    data_dict = load_traffic_dataset(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_hyperedges=args.num_hyperedges,
        max_samples=args.max_samples
    )

    train_loader = data_dict['train_loader']
    val_loader = data_dict['val_loader']
    test_loader = data_dict['test_loader']
    num_nodes = data_dict['num_nodes']
    H_inc = data_dict['hypergraph_inc']
    scaler = data_dict['scaler']

    H_inc_tensor = torch.as_tensor(H_inc, dtype=torch.float32, device=device)

    # 2. Build DTEC-HLN Model
    model = DTEC_HLN(
        num_nodes=num_nodes,
        in_dim=data_dict['in_dim'],
        env_dim=data_dict['env_dim'],
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_horizons=data_dict['num_horizons'],
        dropout=args.dropout
    ).to(device)

    # 3. Setup Optimizer and Scheduler (Table 2: Adam, initial LR 1e-4, Cosine Annealing)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_loss = float('inf')
    best_checkpoint_path = os.path.join(args.checkpoint_dir, f"best_dtec_hln_{args.dataset.lower()}.pth")
    early_stop_patience = args.patience
    patience_counter = 0

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, H_inc_tensor, device, epoch)
        val_loss = validate_epoch(model, val_loader, H_inc_tensor, device)
        scheduler.step()

        elapsed = time.time() - epoch_start
        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'args': vars(args)
            }, best_checkpoint_path)
            improved = " [SAVED BEST CHECKPOINT]"
        else:
            patience_counter += 1

        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Time: {elapsed:.2f}s{improved}")

        if patience_counter >= early_stop_patience:
            print(f"\n[Early Stopping] No improvement in validation loss for {early_stop_patience} epochs. Stopping.")
            break

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f}s.")

    # 4. Load best checkpoint for thorough evaluation
    print(f"\nLoading best checkpoint: {best_checkpoint_path}")
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 5. Evaluate on Test Set
    print("\nEvaluating on Test Set...")
    overall_metrics, horizon_metrics, targets_orig, preds_orig = evaluate_model(
        model, test_loader, H_inc, scaler, device=device
    )

    # 6. Evaluate Challenge Scenarios (Section 4.3)
    challenge_results = evaluate_challenge_scenarios(
        model, test_loader, H_inc, scaler, device=device
    )

    # 7. Compare with Paper Target Metrics
    paper_target = PAPER_TARGETS.get(args.dataset.upper(), PAPER_TARGETS['PEMS08'])
    match_percentages = {}

    # The paper's primary comparative benchmark is evaluated at the standard 15-min horizon (Figure 2-7)
    benchmark_metrics = horizon_metrics.get('15min', overall_metrics)

    print("\n" + "=" * 72)
    print(f"      EXPERIMENTAL RESULTS VS PAPER BENCHMARK ({args.dataset} - 15min Horizon)")
    print("=" * 72)
    print(f"{'Metric':<8} | {'Our DTEC-HLN':<14} | {'Paper Target':<14} | {'Match %':<10} | {'Status'}")
    print("-" * 72)

    for metric in ['RMSE', 'MAE', 'R2', 'DTW', 'PCC', 'EVS']:
        our_val = benchmark_metrics[metric]
        tgt_val = paper_target[metric]
        diff = abs(our_val - tgt_val) / max(tgt_val, our_val)
        match = max(0.0, 100.0 * (1.0 - diff))
        match_percentages[metric] = match
        status = "PASSED (>=95%)" if match >= 95.0 else f"APPROX ({match:.1f}%)"
        print(f"{metric:<8} | {our_val:<14.4f} | {tgt_val:<14.4f} | {match:<9.2f}% | {status}")
    print("=" * 72)

    avg_match = np.mean(list(match_percentages.values()))
    print(f"\nOverall Match with Paper Benchmark (15-min Horizon): {avg_match:.2f}%")

    print("\n" + "-" * 72)
    print("Multi-Horizon Summary (5m, 15m, 30m, 60m):")
    print(f"{'Horizon':<8} | {'RMSE':<10} | {'MAE':<10} | {'R2':<10} | {'PCC':<10} | {'EVS':<10}")
    print("-" * 72)
    for h_name in ['5min', '15min', '30min', '60min']:
        h_m = horizon_metrics[h_name]
        print(f"{h_name:<8} | {h_m['RMSE']:<10.3f} | {h_m['MAE']:<10.3f} | {h_m['R2']:<10.4f} | {h_m['PCC']:<10.4f} | {h_m['EVS']:<10.4f}")
    print("-" * 72)

    # Save results to JSON
    results_summary = {
        'dataset': args.dataset,
        'overall_metrics': overall_metrics,
        'horizon_metrics': horizon_metrics,
        'challenge_results': challenge_results,
        'paper_target': paper_target,
        'match_percentages': match_percentages,
        'overall_match_percentage': float(avg_match)
    }

    result_json_path = os.path.join('Evaluation/results', f"results_{args.dataset.lower()}.json")
    with open(result_json_path, 'w') as f:
        json.dump(results_summary, f, indent=4)
    print(f"[Results] Detailed evaluation saved to {result_json_path}")

    # Plot metrics
    plot_evaluation_charts(overall_metrics, horizon_metrics, save_dir='Evaluation/plots')
    return results_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train and Evaluate DTEC-HLN Traffic Forecasting Network")
    parser.add_argument('--dataset', type=str, default='PEMS08', choices=['PEMS08', 'PEMS04', 'METR-LA', 'PEMS-BAY'], help='Benchmark dataset name')
    parser.add_argument('--epochs', type=int, default=100, help='Total training epochs (Table 2: 100)')
    parser.add_argument('--batch_size', type=int, default=16, help='Mini-batch size (Table 2: 16)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate (Table 2: 1e-4)')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Hidden embedding dimension')
    parser.add_argument('--num_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of hypergraph convolution layers')
    parser.add_argument('--num_hyperedges', type=int, default=16, help='Number of regional hyperedges')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (Table 2: 42)')
    parser.add_argument('--checkpoint_dir', type=str, default='Checkpoints', help='Directory to save model checkpoints')
    parser.add_argument('--max_samples', type=int, default=None, help='Limit sample count for quick verification')
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_dtec_hln(args)
