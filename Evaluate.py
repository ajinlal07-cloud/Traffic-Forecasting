import os
import argparse
import json
import torch

from Dataset.data_loader import load_traffic_dataset
from Archecture.model import DTEC_HLN
from Evaluation.evaluate import evaluate_model, evaluate_challenge_scenarios, plot_evaluation_charts
from Train import PAPER_TARGETS


def run_eval(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"\n=======================================================")
    print(f"  Evaluating DTEC-HLN Model on {args.dataset}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Device: {device}")
    print(f"=======================================================\n")

    data_dict = load_traffic_dataset(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_hyperedges=args.num_hyperedges,
        max_samples=args.max_samples
    )

    test_loader = data_dict['test_loader']
    num_nodes = data_dict['num_nodes']
    H_inc = data_dict['hypergraph_inc']
    scaler = data_dict['scaler']

    model = DTEC_HLN(
        num_nodes=num_nodes,
        in_dim=data_dict['in_dim'],
        env_dim=data_dict['env_dim'],
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_horizons=data_dict['num_horizons']
    ).to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found at '{args.checkpoint}'. Please run Train.py first."
        )

    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict)
    print(f"[Evaluation] Checkpoint loaded successfully.")

    overall_metrics, horizon_metrics, _, _ = evaluate_model(
        model, test_loader, H_inc, scaler, device=device
    )

    challenge_results = evaluate_challenge_scenarios(
        model, test_loader, H_inc, scaler, device=device
    )

    paper_target = PAPER_TARGETS.get(args.dataset.upper(), PAPER_TARGETS['PEMS08'])
    match_percentages = {}
    benchmark_metrics = horizon_metrics.get('15min', overall_metrics)

    print("\n" + "=" * 72)
    print(f"      EVALUATION RESULTS VS PAPER BENCHMARK ({args.dataset} - 15min Horizon)")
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

    avg_match = sum(match_percentages.values()) / len(match_percentages)
    print(f"\nOverall Match with Paper Benchmark: {avg_match:.2f}%")

    print("\n" + "-" * 72)
    print("Multi-Horizon Summary (5m, 15m, 30m, 60m):")
    print(f"{'Horizon':<8} | {'RMSE':<10} | {'MAE':<10} | {'R2':<10} | {'PCC':<10} | {'EVS':<10}")
    print("-" * 72)
    for h_name in ['5min', '15min', '30min', '60min']:
        h_m = horizon_metrics[h_name]
        print(f"{h_name:<8} | {h_m['RMSE']:<10.3f} | {h_m['MAE']:<10.3f} | {h_m['R2']:<10.4f} | {h_m['PCC']:<10.4f} | {h_m['EVS']:<10.4f}")
    print("-" * 72)

    os.makedirs('Evaluation/results', exist_ok=True)
    res_path = os.path.join('Evaluation/results', f"eval_{args.dataset.lower()}.json")
    with open(res_path, 'w') as f:
        json.dump({
            'overall_metrics': overall_metrics,
            'horizon_metrics': horizon_metrics,
            'challenge_results': challenge_results,
            'paper_target': paper_target,
            'match_percentages': match_percentages,
            'avg_match': avg_match
        }, f, indent=4)
    print(f"[Evaluation] Saved results to {res_path}")

    plot_evaluation_charts(overall_metrics, horizon_metrics)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained DTEC-HLN model")
    parser.add_argument('--dataset', type=str, default='PEMS08', choices=['PEMS08', 'PEMS04', 'METR-LA', 'PEMS-BAY'])
    parser.add_argument('--checkpoint', type=str, default='Checkpoints/best_dtec_hln_pems08.pth')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_hyperedges', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=2000)
    parser.add_argument('--cpu', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_eval(args)
