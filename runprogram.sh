#!/bin/bash
set -Eeuo pipefail
cd -- "$(dirname -- "$0")"

mode=run
case ${1:-} in
    --dry-run|--detach|--worker) mode=$1; shift ;;
esac
config=${1:-configs.json}
BINARY="$PWD/build/project"
REPETITIONS=15
devices=("" GPU CPU HYBRID)

# Validate the entire queue before touching the dataset or creating results.
plan=$(python3 - "$config" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf8") as f:
    experiments = json.load(f)["experiments"]
if not isinstance(experiments, list) or not experiments:
    sys.exit("Expected a nonempty experiments array")
seen = set()
for i, exp in enumerate(experiments, 1):
    def require(ok, message):
        if not ok:
            sys.exit(f"Experiment {i}: {message}")
    k, cpu, gpu, n, step = (exp[key] for key in ("K","CPUBLOCK","GPBLOCK","N","N_STEP"))
    require(all(type(x) is int for x in (k,n,step)), "expected integer K, N and N_STEP")
    require(1 <= k <= 64 and k <= n <= 5000000 and 0 <= step <= 5000000,
            "invalid K, N or N_STEP")
    def blocks(value):
        values = value if isinstance(value, list) else [value]
        require(values and all(type(v) is int and 1 <= v <= 512 for v in values),
                "block sizes must be integers from 1 to 512")
        return values
    cpu, gpu = blocks(cpu), blocks(gpu)
    require(len(cpu) == len(gpu), "CPU and GPU arrays must have equal lengths")
    require(not step or len(cpu) == 1, "N sweep requires fixed blocks")
    require(len(set(zip(cpu,gpu))) == len(cpu), "duplicate block pair")
    label = f"BLconst_CPU{cpu[0]}_GPU{gpu[0]}" if step else f"Nconst_{n}"
    name = f"K_{k}_{label}"
    require(name not in seen, "duplicate output group")
    seen.add(name)
    print(k, n, step, ",".join(map(str,cpu)), ",".join(map(str,gpu)), name)
PY
)
mapfile -t experiments <<< "$plan"

if [[ $mode == --detach ]]; then
    session=maturski
    if tmux has-session -t "=maturski" 2>/dev/null; then
        session="maturski-$(date +%Y%m%d_%H%M%S_%6N)"
    fi
    tmux new-session -d -s "$session" -c "$PWD" bash ./runprogram.sh --worker "$config"
    echo "Started $session. Check with: tmux attach -t $session"
    exit 0
fi
if [[ $mode == --worker ]]; then
    tmux set-option -p remain-on-exit on
fi
if [[ $mode != --dry-run ]]; then
    # Preparation and verification use shared working files.
    exec 9<./runprogram.sh
    flock -n 9 || { echo "An experiment is already running." >&2; exit 1; }
    trap 'echo "Stopped (status $?). Completed CSV rows are preserved." >&2' ERR
    trap 'echo "Cancelled. Completed CSV rows are preserved."; exit 130' INT TERM HUP
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel 4
    mkdir -p results/experiments
    run_id=$(date +%Y%m%d_%H%M%S_%6N)
    run_dir="$PWD/results/experiments/$run_id"
    mkdir "$run_dir"
    mkdir "$run_dir"/{raw,averaged,plots}
    echo "Results: $run_dir"
fi

save_average() {
    local file=$1 n=$2 k=$3 cpu=$4 gpu=$5 device=$6
    tail -n "$REPETITIONS" "$file" | awk -F, -v count="$REPETITIONS" \
        -v key="$k,$n,$cpu,$gpu,$device" '
        NF != 7 || ($1 FS $2 FS $3 FS $4 FS $5) != key || $6 != NR ||
            $7 !~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ { bad=1 }
        { sum += $7 }
        END {
            if (bad || NR != count) {
                print "Incomplete or inconsistent measurement group: " key > "/dev/stderr"
                exit 1
            }
            printf "%s,%d,%.17g\n", key, count, sum/count
        }'
}

plot_errors=0
run_experiments() {
    local k=$1 N_start=$2 increment=$3 name=$6
    local -a cpu_blocks gpu_blocks
    IFS=, read -ra cpu_blocks <<< "$4"
    IFS=, read -ra gpu_blocks <<< "$5"
    local NumberOfNs=${#cpu_blocks[@]}
    if (( increment )); then
        NumberOfNs=$(( (5000000 - N_start) / increment + 1 ))
    fi
    if [[ $mode == --dry-run ]]; then
        echo "$name start=$N_start step=$increment points=$NumberOfNs CPU=$4 GPU=$5 measurements=$((NumberOfNs * 3 * REPETITIONS))"
        return
    fi

    local raw="$run_dir/raw/${name}_$run_id.csv"
    local averaged="$run_dir/averaged/${name}_$run_id.csv"
    echo 'K,N,CPU_BLOCK,GPU_BLOCK,DEVICE,REPETITION,TIME_MS' > "$raw"
    echo 'K,N,CPU_BLOCK,GPU_BLOCK,DEVICE,SAMPLES,AVG_TIME_MS' > "$averaged"

    # Warm up all points first, then measure each device in separate processes.
    local warmup idx block_idx N cpu gpu device z
    for warmup in 1 0; do
        for ((idx=0; idx<NumberOfNs; idx++)); do
            N=$((N_start + idx * increment))
            block_idx=$((increment ? 0 : idx))
            cpu=${cpu_blocks[block_idx]}
            gpu=${gpu_blocks[block_idx]}
            for device in 1 2 3; do
                echo "[$index/${#experiments[@]}] K=$k N=$N CPU=$cpu GPU=$gpu ${devices[device]} warmup=$warmup"
                ./execute.sh "$N" "$k" "$gpu" "$cpu" "$device"
                local -a args=("$N" "$k" "$gpu" "$cpu" "$device" 0)
                if (( warmup )); then
                    "$BINARY" "${args[@]}" 1 0 "$raw"
                else
                    for ((z=1; z<=REPETITIONS; z++)); do
                        echo "[$index/${#experiments[@]}] K=$k N=$N ${devices[device]} $z/$REPETITIONS"
                        "$BINARY" "${args[@]}" 0 "$z" "$raw"
                    done
                    save_average "$raw" "$N" "$k" "$cpu" "$gpu" "${devices[device]}" >> "$averaged"
                fi
            done
        done
    done
    if ! python3 scripts/csvplotter.py "$raw" "$averaged"; then
        echo "Plotting failed for $name. CSVs saved. Continuing." >&2
        plot_errors=$((plot_errors+1))
    fi
}

index=0
for experiment in "${experiments[@]}"; do
    index=$((index+1))
    read -r k n step cpu_list gpu_list group <<< "$experiment"
    run_experiments "$k" "$n" "$step" "$cpu_list" "$gpu_list" "$group"
done
if [[ $mode != --dry-run ]]; then
    if [[ $mode == --worker && $plot_errors == 0 ]]; then
        tmux set-option -p remain-on-exit off
    fi
    echo "Finished ${#experiments[@]} experiments. Plot failures: $plot_errors. Results: $run_dir"
fi
