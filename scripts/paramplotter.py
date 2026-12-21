#!/usr/bin/env python3
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from collections import defaultdict
from matplotlib.ticker import ScalarFormatter

# --- Configuration ---
METRIC_NAMES = {
    "0": "Vreme (ms)",
    "1": "GPU iskorišćenje (%)",
    "2": "CPU iskorišćenje (%)",
    "3": "GPU Memorija (MB)",
    "4": "CPU Memorija (MB)",
    "5": "GPU Temperatura (°C)",
    "6": "CPU Temperatura (°C)",
}

def safe_float(x):
    """Safely convert a value to a float."""
    try:
        return float(x)
    except (ValueError, TypeError):
        return None

def parse_averaged_file(path):
    """
    Parses the points file containing averaged data.
    Format: N k localsize1 localsize2 device metric averagedval
    """
    # FIX: Added 'lss' and 'lssc' to store local sizes from the file
    data = {'N': [], 'lss': [], 'lssc': [], 'dev': [], 'metric': []}
    
    if not os.path.exists(path):
        print(f"Error: Averaged data file not found: {path}", file=sys.stderr)
        return None

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            parts = line.split()
            if len(parts) < 7:
                print(f"Warning: Skipping malformed line {i+1} in {path}", file=sys.stderr)
                continue

            n_val = safe_float(parts[0])
            # FIX: Parse local sizes directly from the file columns
            lss_val = safe_float(parts[2])
            lssc_val = safe_float(parts[3])
            dev_val = safe_float(parts[4])
            metric_val = safe_float(parts[6])

            if all(v is not None for v in [n_val, lss_val, lssc_val, dev_val, metric_val]):
                data['N'].append(n_val)
                data['lss'].append(lss_val)
                data['lssc'].append(lssc_val)
                data['dev'].append(int(dev_val))
                data['metric'].append(metric_val)
            else:
                print(f"Warning: Could not parse numeric values on line {i+1} in {path}", file=sys.stderr)
    
    return data

def parse_raw_file(path):
    """
    Parses the file containing raw measurement data.
    Format: raw_measure N k localsize1 localsize2 device metric
    """
    data = {'N': [], 'lss': [], 'lssc': [], 'dev': [], 'raw_metric': []}

    if not os.path.exists(path):
        print(f"Error: Raw data file not found: {path}", file=sys.stderr)
        return None

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            parts = line.split()
            if len(parts) < 7:
                print(f"Warning: Skipping malformed line {i+1} in {path}", file=sys.stderr)
                continue
            
            raw_measure = safe_float(parts[0])
            n_val = safe_float(parts[1])
            lss_val = safe_float(parts[3])
            lssc_val = safe_float(parts[4])
            dev_val = safe_float(parts[5])

            if all(v is not None for v in [raw_measure, n_val, lss_val, lssc_val, dev_val]):
                data['raw_metric'].append(raw_measure)
                data['N'].append(n_val)
                data['lss'].append(lss_val)
                data['lssc'].append(lssc_val)
                data['dev'].append(int(dev_val))
            else:
                print(f"Warning: Could not parse numeric values on line {i+1} in {path}", file=sys.stderr)

    return data


def generate_plot(avg_x, avg_y, avg_dev, raw_x, raw_y, raw_dev, x_label, y_label, title, metric_name):
    """
    Generates a plot with raw data as a shaded region and averaged data as a line plot.
    """
    savedir = "./results"
    os.makedirs(savedir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8))

    # --- Plotting Data Structures ---
    raw_plot_data = {
        1: {'x': [], 'y': [], 'label': 'Opseg GPU merenja', 'color': 'lightblue'},
        2: {'x': [], 'y': [], 'label': 'Opseg CPU merenja', 'color': 'lightgreen'},
        3: {'x': [], 'y': [], 'label': 'Opseg hibridnih merenja', 'color': 'lightcoral'}
    }
    avg_plot_data = {
        1: {'x': [], 'y': [], 'label': 'GPU (usrednjen)', 'marker': 'o', 'color': 'blue'},
        2: {'x': [], 'y': [], 'label': 'CPU (usrednjen)', 'marker': 's', 'color': 'green'},
        3: {'x': [], 'y': [], 'label': 'hibrid (usrednjen)', 'marker': '^', 'color': 'red'}
    }

    # --- Populate Data for Plotting ---
    for i, dev in enumerate(raw_dev):
        if dev in raw_plot_data:
            raw_plot_data[dev]['x'].append(raw_x[i])
            raw_plot_data[dev]['y'].append(raw_y[i])

    for i, dev in enumerate(avg_dev):
        if dev in avg_plot_data:
            avg_plot_data[dev]['x'].append(avg_x[i])
            avg_plot_data[dev]['y'].append(avg_y[i])

    # --- Plot raw data as a shaded region ---
    for dev_id in sorted(raw_plot_data.keys()):
        dev_data = raw_plot_data[dev_id]
        if dev_data['x']:
            grouped_y = defaultdict(list)
            for i, x_coord in enumerate(dev_data['x']):
                grouped_y[x_coord].append(dev_data['y'][i])

            sorted_x = sorted(grouped_y.keys())
            if not sorted_x:
                continue
                
            y_mins = [min(grouped_y[x]) for x in sorted_x]
            y_maxs = [max(grouped_y[x]) for x in sorted_x]

            ax.fill_between(sorted_x, y_mins, y_maxs,
                            color=dev_data['color'],
                            alpha=0.5,
                            label=dev_data['label'])

    # Plot averaged data (foreground)
    for dev_id in sorted(avg_plot_data.keys()):
        dev_data = avg_plot_data[dev_id]
        if dev_data['x']:
            points = sorted(zip(dev_data['x'], dev_data['y']))
            if points:
                sorted_x, sorted_y = zip(*points)
                ax.plot(sorted_x, sorted_y,
                        label=dev_data['label'],
                        marker=dev_data['marker'],
                        color=dev_data['color'],
                        linestyle='-', markersize=5)

    # --- Finalize Plot ---
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.legend()
    
    # --- VISUALIZATION FIX ---
    if "N" not in x_label:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ScalarFormatter())
    # --- END OF FIX ---

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_metric_name = metric_name.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "").replace("°", "")
    safe_xlabel = x_label.replace(" ", "_")
    savepath = os.path.join(savedir, f"{safe_metric_name}_vs_{safe_xlabel}_{ts}.png")
    
    try:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {savepath}")
    except Exception as e:
        print(f"Error saving plot: {e}", file=sys.stderr)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 8:
        print(f"Usage: {sys.argv[0]} <averaged_points_file> <raw_data_file> <metric_idx> <incr> <k> '<local_sizes>' '<local_sizes_ch>'", file=sys.stderr)
        print("NOTE: For <incr>=0, <local_sizes> command-line argument is ignored for plotting but is still required.", file=sys.stderr)
        sys.exit(1)

    points_file_path = sys.argv[1]
    raw_data_file_path = sys.argv[2]
    metric_code = sys.argv[3]
    incr = int(sys.argv[4])
    k = int(sys.argv[5])
    lss_str = sys.argv[6]
    lssc_str = sys.argv[7]

    if not metric_code.isdigit() or not (0 <= int(metric_code) <= 6):
        print(f"Error: Invalid metric index '{metric_code}'. Must be between 0 and 6.", file=sys.stderr)
        sys.exit(1)

    metric_name = METRIC_NAMES.get(metric_code, f"Metric_{metric_code}")
    
    parsed_avg_data = parse_averaged_file(points_file_path)
    parsed_raw_data = parse_raw_file(raw_data_file_path)

    if not parsed_avg_data or not parsed_avg_data.get('metric') or not parsed_raw_data or not parsed_raw_data.get('raw_metric'):
        print("Error: No valid data could be parsed from one or both data files.", file=sys.stderr)
        sys.exit(1)

    if incr == 0:
        n_for_title = parsed_avg_data['N'][0] if parsed_avg_data['N'] else 'Unknown'

        # --- MAJOR FIX: Use the 'lss' and 'lssc' lists parsed directly from the data files ---
        # The old mismatch check and list extension logic are no longer needed.
        
        # Plot 1: Metric vs. local_size
        title1 = f"{metric_name} i lokalna veličina, N={n_for_title}, k={k}"
        generate_plot(avg_x=parsed_avg_data['lss'], avg_y=parsed_avg_data['metric'], avg_dev=parsed_avg_data['dev'],
                      raw_x=parsed_raw_data['lss'], raw_y=parsed_raw_data['raw_metric'], raw_dev=parsed_raw_data['dev'],
                      x_label="lokalna veličina", y_label=metric_name, title=title1, metric_name=metric_name)
        
        # Plot 2: Metric vs. local_size_ch
        title2 = f"{metric_name} i lokalna veličina za hibrid, N={n_for_title}, k={k}"
        generate_plot(avg_x=parsed_avg_data['lssc'], avg_y=parsed_avg_data['metric'], avg_dev=parsed_avg_data['dev'],
                      raw_x=parsed_raw_data['lssc'], raw_y=parsed_raw_data['raw_metric'], raw_dev=parsed_raw_data['dev'],
                      x_label="lokalna veličina za CPU hibrid", y_label=metric_name, title=title2, metric_name=metric_name)
    else:
        # Original behavior: plot Metric vs. N
        title_original = f"{metric_name} i N, korak={incr}, k={k}, lokalna veličina GPU={lss_str}, lokalna veličina CPU={lssc_str}"
        generate_plot(avg_x=parsed_avg_data['N'], avg_y=parsed_avg_data['metric'], avg_dev=parsed_avg_data['dev'],
                      raw_x=parsed_raw_data['N'], raw_y=parsed_raw_data['raw_metric'], raw_dev=parsed_raw_data['dev'],
                      x_label="N", y_label=metric_name, title=title_original, metric_name=metric_name)