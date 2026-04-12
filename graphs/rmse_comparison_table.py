import argparse
import json
from pathlib import Path

import sys # Added for stderr
import matplotlib
matplotlib.use("Agg") # Use Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
# Paths relative to the script location
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
MODELS_DIR = ROOT_DIR / "Models"

def load_rmse(metrics_path: Path):
    """Loads RMSE from metrics.json, handling case-insensitive keys."""
    if not metrics_path.exists():
        return None
    try:
        with open(metrics_path, "r") as f:
            data = json.load(f)
            # Normalize keys to uppercase for robust lookup
            metrics_upper = {k.upper(): v for k, v in data.items()}
            if "RMSE" in metrics_upper:
                return float(metrics_upper["RMSE"])
    except (json.JSONDecodeError, ValueError, KeyError):
        pass
    return None

def generate_rmse_table_image(
    data_rows: list,
    output_path: Path,
    title: str = "RMSE Comparison: AConvLSTM vs. RAConv"
):
    """Generates and saves an image of the RMSE comparison table."""
    col_labels = ['P', 'AConvLSTM RMSE', 'RAConv RMSE', '% Improvement']
    
    # Create figure and axes
    # Adjust figsize dynamically based on number of rows
    fig, ax = plt.subplots(figsize=(10, len(data_rows) * 0.8 + 1)) 
    ax.axis('off') # Hide axes

    # Create the table
    table = ax.table(
        cellText=data_rows,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2) # Scale up for better readability

    # Style cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('lightgray') # Apply light borders to all cells
        if row == 0: # Header row
            cell.set_text_props(weight='bold', color='black')
            cell.set_facecolor('#e0e0e0') # Darker grey for header

    ax.set_title(title, fontsize=14, pad=20) # Add title above the table

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved RMSE comparison table image to: {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Generate a comparison table for RMSE between AConvLSTM and RAConv."
    )
    parser.add_argument(
        "--p", 
        type=int, 
        nargs="+", 
        default=[4, 6, 8, 14],
        help="Lookback windows P to compare."
    )
    parser.add_argument(
        "--raconv-dir", 
        type=Path, 
        default=MODELS_DIR / "results_fullmodel",
        help="Path to RAConv (Full Model) results."
    )
    parser.add_argument(
        "--aconvlstm-dir", 
        type=Path, 
        default=MODELS_DIR / "results_ablation",
        help="Path to AConvLSTM (Ablation) results."
    )
    parser.add_argument(
        "--output-image",
        type=Path,
        default=SCRIPT_DIR / "rmse_comparison_table.png", # Default output image path
        help="Path to save the RMSE comparison table image."
    )
    
    args = parser.parse_args()
    p_values = sorted(args.p)
    table_data_for_image = []
    for p in p_values:
        r_path = args.raconv_dir / f"P{p}" / "metrics.json"
        a_path = args.aconvlstm_dir / f"P{p}" / "metrics.json"

        r_rmse = load_rmse(r_path)
        a_rmse = load_rmse(a_path)

        if r_rmse is not None and a_rmse is not None:
            # Improvement calculation: (Baseline - Proposed) / Baseline
            improvement = ((a_rmse - r_rmse) / a_rmse) * 100
            table_data_for_image.append([
                str(p),
                f"{a_rmse:.6f}",
                f"{r_rmse:.6f}",
                f"{improvement:.2f}%"
            ])
        else:
            missing = []
            if r_rmse is None: missing.append("RAConv")
            if a_rmse is None: missing.append("AConvLSTM")
            print(f"Skipping P={p}: metrics.json missing for {', '.join(missing)}", file=sys.stderr)

    if not table_data_for_image:
        print(f"Error: No valid metrics.json pairs found. Check --raconv-dir and --aconvlstm-dir.", file=sys.stderr)
        return

    generate_rmse_table_image(table_data_for_image, args.output_image)

if __name__ == "__main__":
    main()