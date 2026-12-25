"""Render one raw/averaged CSV pair using the original paramplotter style."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

STYLES = {
    "GPU": ("blue", "lightblue", "o", "GPU (usrednjen)", "Opseg GPU merenja"),
    "CPU": ("green", "lightgreen", "s", "CPU (usrednjen)", "Opseg CPU merenja"),
    "HYBRID": ("red", "lightcoral", "^", "hibrid (usrednjen)", "Opseg hibridnih merenja"),
}


def read_csv(path, value):
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = (int(row["K"]), int(row["N"]), int(row["CPU_BLOCK"]),
                   int(row["GPU_BLOCK"]), row["DEVICE"])
            yield key, float(row[value])


def plot(points, column, label, title, destination):
    fig, ax = plt.subplots(figsize=(12, 8))
    for device, (_, shade, _, _, legend) in STYLES.items():
        ranges = defaultdict(list)
        for key, _, samples in points:
            if key[4] == device:
                ranges[key[column]].extend(samples)
        if ranges:
            xs = sorted(ranges)
            ax.fill_between(xs, [min(ranges[x]) for x in xs],
                            [max(ranges[x]) for x in xs], color=shade,
                            alpha=0.5, label=legend)
    for device, (color, _, marker, legend, _) in STYLES.items():
        series = sorted((key[column], avg) for key, avg, _ in points if key[4] == device)
        if series:
            ax.plot(*zip(*series), color=color, marker=marker, markersize=5,
                    linestyle="-", label=legend)
    ax.set(xlabel=label, ylabel="Vreme (ms)", title=title)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax.legend()
    if column != 1:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticks(sorted({key[column] for key, _, _ in points}))
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("averaged", type=Path)
    args = parser.parse_args()
    if args.raw.name != args.averaged.name or args.raw.resolve().parent.parent != args.averaged.resolve().parent.parent:
        parser.error("Choose matching raw and averaged files from the same run")
    samples = defaultdict(list)
    for key, value in read_csv(args.raw, "TIME_MS"):
        samples[key].append(value)
    points = []
    for key, avg in read_csv(args.averaged, "AVG_TIME_MS"):
        if len(samples[key]) != 15 or key[4] not in STYLES:
            parser.error(f"Invalid measurement group: {key}")
        points.append((key, avg, samples[key]))
    if not points:
        parser.error("No completed measurement groups")
    k, n, cpu, gpu, _ = points[0][0]
    out = args.raw.parent.parent / "plots"
    out.mkdir(exist_ok=True)
    if "_Nconst_" in args.raw.stem:
        plot(points, 3, "lokalna veličina",
             f"Vreme (ms) i lokalna veličina, N={n}, k={k}",
             out / f"{args.raw.stem}_Vreme_ms_vs_lokalna_veličina.png")
        plot(points, 2, "lokalna veličina za CPU hibrid",
             f"Vreme (ms) i lokalna veličina za hibrid, N={n}, k={k}",
             out / f"{args.raw.stem}_Vreme_ms_vs_lokalna_veličina_CPU_hibrid.png")
    else:
        ns = sorted({key[1] for key, _, _ in points})
        step = ns[1] - ns[0] if len(ns) > 1 else "—"
        plot(points, 1, "N", f"Vreme (ms) i N, korak={step}, k={k}, "
             f"lokalna veličina GPU={gpu}, lokalna veličina CPU={cpu}",
             out / f"{args.raw.stem}_Vreme_ms_vs_N.png")


if __name__ == "__main__":
    main()
