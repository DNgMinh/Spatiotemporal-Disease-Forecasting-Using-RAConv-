import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg") # Use Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
import numpy as np

# Paths relative to the script location
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
MODELS_DIR = ROOT_DIR / "Models"

def load_metrics(metrics_path: Path):
    """Loads metrics from metrics.json, handling case-insensitive keys."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    try:
        with open(metrics_path, "r") as f:
            data = json.load(f)
            # Normalize keys to uppercase for robust lookup
            metrics_upper = {k.upper(): v for k, v in data.items()}
            return metrics_upper
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        raise ValueError(f"Error reading or parsing {metrics_path}: {e}")

def get_metrics_for_p(base_dir: Path, p_value: int):
    """Collects specific metrics for a given P value from a model directory."""
    metrics_path = base_dir / f"P{p_value}" / "metrics.json"
    
    try:
        metrics = load_metrics(metrics_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Warning: Could not load metrics for P={p_value} in {base_dir}: {e}", file=sys.stderr)
        return None

    extracted_metrics = {}
    # Mapping requested names to potential keys in the JSON (case-insensitive)
    key_map = {
        "MSE": ["MSE", "TEST_MSE"],
        "MAE": ["MAE", "TEST_MAE"],
        "RMSE": ["RMSE", "TEST_RMSE"],
        "REAL_RMSE": ["REAL_RMSE", "RMSE_REAL", "TEST_RMSE_REAL"]
    }
    
    for target, options in key_map.items():
        found = False
        for opt in options:
            if opt.upper() in metrics:
                extracted_metrics[target] = float(metrics[opt.upper()])
                found = True
                break
        if not found:
            print(f"Warning: Missing metric '{target}' (tried {options}) in {metrics_path}", file=sys.stderr)
            return None
        
    return extracted_metrics

def plot_p8_comparison_bars(
    p_value: int,
    raconv_metrics: dict,
    aconvlstm_metrics: dict,
    output_path: Path,
):
    """Generates a bar chart comparing AConvLSTM and RAConv for P=8 across specified metrics."""

    norm_metrics = ["MSE", "MAE", "RMSE"]
    norm_labels = ["MSE (Norm)", "MAE (Norm)", "RMSE (Norm)"]
    real_metrics = ["REAL_RMSE"]
    real_labels = ["RMSE (Real)"]

    x_norm = np.arange(len(norm_metrics))
    x_real = np.arange(len(real_metrics)) + len(norm_metrics) + 0.5 # Add gap for visual separation
    
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax2 = ax1.twinx() # Secondary axis for the real-scale RMSE

    # Plot Normalized Metrics on ax1 (Left Y-axis)
    rects1_norm = ax1.bar(x_norm - width/2, [aconvlstm_metrics[m] for m in norm_metrics], width, 
                         label='AConvLSTM (Norm)', color='#FF9999', edgecolor='black')
    rects2_norm = ax1.bar(x_norm + width/2, [raconv_metrics[m] for m in norm_metrics], width, 
                         label='RAConv (Norm)', color='#99CCFF', edgecolor='black')

    # Plot Real-Scale Metric on ax2 (Right Y-axis)
    rects1_real = ax2.bar(x_real - width/2, [aconvlstm_metrics[m] for m in real_metrics], width, 
                         label='AConvLSTM (Real)', color='#FF4444', edgecolor='black', hatch='//')
    rects2_real = ax2.bar(x_real + width/2, [raconv_metrics[m] for m in real_metrics], width, 
                         label='RAConv (Real)', color='#4444FF', edgecolor='black', hatch='//')

    ax1.set_ylabel('Normalized Metric Value', fontsize=12)
    ax2.set_ylabel('Real Scale Metric Value', fontsize=12)
    ax1.set_title(f'Model Comparison for P={p_value}', fontsize=14, pad=20)
    
    all_xticks = np.concatenate([x_norm, x_real])
    all_labels = norm_labels + real_labels
    ax1.set_xticks(all_xticks)
    ax1.set_xticklabels(all_labels, fontsize=10)
    
    # Combine legends from both axes
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=10)
    
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # Add value labels on top of bars
    def autolabel(rects, ax_obj):
        for rect in rects:
            height = rect.get_height()
            ax_obj.annotate(f'{height:.4f}' if height < 1 else f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    autolabel(rects1_norm, ax1)
    autolabel(rects2_norm, ax1)
    autolabel(rects1_real, ax2)
    autolabel(rects2_real, ax2)
    
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved P={p_value} comparison plot to: {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Generate a bar chart comparing AConvLSTM and RAConv for a specific P value."
    )
    parser.add_argument(
        "--p",
        type=int,
        default=8, # Default to P=8 as requested
        help="Lookback window P to compare (default: 8)",
    )
    parser.add_argument(
        "--raconv-dir",
        type=Path,
        default=MODELS_DIR / "results_fullmodel",
        help="Directory containing RAConv result folders Px/metrics.json",
    )
    parser.add_argument(
        "--aconvlstm-dir",
        type=Path,
        default=MODELS_DIR / "results_ablation",
        help="Directory containing AConvLSTM result folders Px/metrics.json",
    )
    parser.add_argument(
        "--output-image",
        type=Path,
        default=SCRIPT_DIR / "p8_model_comparison.png",
        help="Path to save the comparison bar chart image.",
    )
    
    args = parser.parse_args()
    
    print(f"Generating comparison plot for P={args.p}...")

    raconv_metrics = get_metrics_for_p(args.raconv_dir, args.p)
    aconvlstm_metrics = get_metrics_for_p(args.aconvlstm_dir, args.p)

    if raconv_metrics is None or aconvlstm_metrics is None:
        print("Error: Could not retrieve all necessary metrics for comparison. Aborting.", file=sys.stderr)
        return
    
    plot_p8_comparison_bars(args.p, raconv_metrics, aconvlstm_metrics, args.output_image)

if __name__ == "__main__":
    main()