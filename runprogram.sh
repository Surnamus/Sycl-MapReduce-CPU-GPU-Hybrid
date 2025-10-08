#!/bin/bash
set -euo pipefail

# pad_array utility
file3="/home/user/project/points.txt"
RAWFILE="/home/user/project/DATA.txt"

pad_array() {
  local -n arr=$1
  local target_len=$2
  while [ "${#arr[@]}" -lt "$target_len" ]; do
    arr+=("${arr[-1]}")
  done
}

run_experiments() {
    local N_start=$1
    local increment=$2
    local NumberOfNs=$3
    local metric=$4
    local average=${5:-0}    # 0 or 1
    shift 5
    local -a Karr=("${!1}")
    local -a localsizearr=("${!2}")
    local -a localsizearrcpuhyb=("${!3}")

    pad_array localsizearr "$NumberOfNs"
    pad_array localsizearrcpuhyb "$NumberOfNs"
    POINTS_FILE="/home/user/project/points.txt"
    AVRGS_FILE="/home/user/project/avrg.txt"   # binary will append here when avrg=true
    : > "$POINTS_FILE"
    : > "$AVRGS_FILE"   # create/truncate so tail picks latest runs (optional; keep if you want fresh file)

    file4="/home/user/project/logs/measurements.log"
    truncate -s 0 "$file4"

    local BINARY="/home/user/project/build/project"

    for k in "${Karr[@]}"; do
        if [ "$increment" -eq 0 ]; then
            for idx in "${!localsizearr[@]}"; do
                localsize_elem="${localsizearr[$idx]}"
                localsizecpu_elem="${localsizearrcpuhyb[$idx]}"
                N=$N_start

                for device in 1 2 3; do
                    echo "Running with N=$N, K=$k, LS=$localsize_elem, BS=$localsizecpu_elem, dev=$device..." | tee -a "$file4"
                    ./execute.sh "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"

                    if [ "$average" -eq 1 ]; then
                        # run 15 times with avrg flag set (1)
                        truncate -s 0 "$AVRGS_FILE" 
                        for z in $(seq 1 15); do
                            "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                        done
                        # compute average from last 15 lines of avrg.txt
                        avg="$(tail -n 15 "$AVRGS_FILE" | awk '{sum+=$1} END{ if (NR>0) printf "%.10g", sum/NR; else print "0"}')"
                        printf '%s %s %s %s %s %s %s\n' "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" "$avg" >> "$POINTS_FILE"
                    else
                        # single run with avrg=0
                        "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                        # binary in non-avrg mode is expected to write the appropriate line(s) to points.txt itself
                    fi
                done
            done

            # expand arrays and call plotter (same as before)
            local expanded_ls=()
            local expanded_lscpu=()
            local idx2=0
            for ls_val in "${localsizearr[@]}"; do
                lscpu_val="${localsizearrcpuhyb[$idx2]}"
                expanded_ls+=("$ls_val" "$ls_val" "$ls_val")
                expanded_lscpu+=("$lscpu_val" "$lscpu_val" "$lscpu_val")
                idx2=$((idx2 + 1))
            done

            localsize_elem_str="${expanded_ls[*]}"
            localsizecpu_elem_str="${expanded_lscpu[*]}"

            ./scripts/paramplotter.py "$POINTS_FILE" "$metric" "$increment" "$k" "$localsize_elem_str" "$localsizecpu_elem_str"

        else
            local N="$N_start"
            local Ncount="$NumberOfNs"

            while [ "$Ncount" -gt 0 ]; do
                local idx=$((NumberOfNs - Ncount))
                localsize_elem="${localsizearr[$idx]}"
                localsizecpu_elem="${localsizearrcpuhyb[$idx]}"

                for device in 1 2 3; do
                    echo "Running with N=$N, K=$k, LS=$localsize_elem, BS=$localsizecpu_elem, dev=$device..." | tee -a "$file4"
                    ./execute.sh "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"

                    if [ "$average" -eq 1 ]; then
                        for z in $(seq 1 15); do
                            "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                        done
                        avg="$(tail -n 15 "$AVRGS_FILE" | awk '{sum+=$1} END{ if (NR>0) printf "%.10g", sum/NR; else print "0"}')"
                        printf '%s %s %s %s %s %s %s\n' "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" "$avg" >> "$POINTS_FILE"
                    else
                        "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                    fi
                done

                N=$((N + increment))
                Ncount=$((Ncount - 1))
            done
        fi
        truncate -s 0 "$POINTS_FILE"
    done

    cat "$POINTS_FILE" >> "$RAWFILE"
    echo "Done. All data points written to: $POINTS_FILE"
}

echo 'N start (initial N):'
read N_start
echo 'increment:'
read increment
echo 'NumberOfNs:'
read NumberOfNs

echo 'K(s) (space-separated):'
read -a Karr
echo 'local_size,only one:'
read -a localsizearr
echo 'local_size if hybrid, for cpu,only one:'
read -a localsizearrcpuhyb
echo 'metric (single number, e.g. 0..6):'
read metric

echo "the second case, input the localsizes for gpu (up to 512) :"
read -a bs
echo "the second case, input the localizes for cpu (up to 512), same size as bsc:"
read -a bsc
truncate -s 0 "$file3"

#rm -rf build/* && cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 4
printf "BEGIN" >> "$RAWFILE"
# call using your variable values; average = 0 (no averaging)
run_experiments "$N_start" "$increment" "$NumberOfNs" "$metric" 1 Karr[@] localsizearr[@] localsizearrcpuhyb[@]
printf ".....\n"

# example concrete call; average = 1 (do averaging)
#run_experiments 5000000 0 "${#bs[@]}" "$metric" 1 Karr[@] bs[@] bsc[@]
printf "END">>"$RAWFILE"
    truncate -s 0 "$"
    truncate -s 0 "$file4"  
    ./scripts/outcleaner.sh