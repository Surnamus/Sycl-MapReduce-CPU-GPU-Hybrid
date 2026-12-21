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
    : > "$AVRGS_FILE"   

    file4="/home/user/project/logs/measurements.log"
    truncate -s 0 "$file4"

    local BINARY="/home/user/project/build/project"

    # Warmup config (tweak if needed)
    local DO_WARMUP=1       # set to 0 to disable warmup phase
    local WARMUP_REPEATS=1   # how many times to call the binary for warmup per combo

    for k in "${Karr[@]}"; do

        if [ "$DO_WARMUP" -eq 1 ]; then
            if [ "$increment" -eq 0 ]; then
                # iterate all local sizes (non-incremental warmup)
                for idx in "${!localsizearr[@]}"; do
                    localsize_elem="${localsizearr[$idx]}"
                    localsizecpu_elem="${localsizearrcpuhyb[$idx]}"
                    N=$N_start
                    for device in 1 2 3; do
                        echo "WARMUP: N=$N K=$k LS=$localsize_elem LScpu=$localsizecpu_elem dev=$device" | tee -a "$file4"
                        ./execute.sh "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"
                        for ((w=1; w<=WARMUP_REPEATS; w++)); do
                            # warmup flag = 1, average flag = 0
                            "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 1 0
                        done
                    done
                done
            else
                # incrementing case: iterate N values and corresponding local sizes
                local Ntmp="$N_start"
                local Ncounttmp="$NumberOfNs"
                local idxtmp=0
                while [ "$Ncounttmp" -gt 0 ]; do
                    localsize_elem="${localsizearr[$idxtmp]}"
                    localsizecpu_elem="${localsizearrcpuhyb[$idxtmp]}"
                    for device in 1 2 3; do
                        echo "WARMUP: N=$Ntmp K=$k LS=$localsize_elem LScpu=$localsizecpu_elem dev=$device" | tee -a "$file4"
                        ./execute.sh "$Ntmp" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"
                        for ((w=1; w<=WARMUP_REPEATS; w++)); do
                            "$BINARY" "$Ntmp" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 1 0
                        done
                    done
                    Ntmp=$((Ntmp + increment))
                    Ncounttmp=$((Ncounttmp - 1))
                    idxtmp=$((idxtmp + 1))
                done
            fi
        fi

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
                        "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                    fi
                done
            done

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

            #./scripts/paramplotter.py "$POINTS_FILE" "$metric" "$increment" "$k" "$localsize_elem_str" "$localsizecpu_elem_str"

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
                        truncate -s 0 "$AVRGS_FILE"
                        for z in $(seq 1 15); do
                            "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                        done
                        #fix averaging by truncating for each run
                        avg="$(tail -n 15 "$AVRGS_FILE" | awk '{sum+=$1} END{ if (NR>0) printf "%.10g", sum/NR; else print "0"}')"
                        printf '%s %s %s %s %s %s %s\n' "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" "$avg" >> "$POINTS_FILE"
                        printf '%s %s %s %s %s %s %s\n' "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" "$avg" >> "$RAWFILE"
                        printf '%s %s %s %s %s %s %s\n' "-----" >> "/home/user/project/avrgdata.txt"


                    else
                        "$BINARY" "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0 "$average"
                    fi
                done

                N=$((N + increment))
                Ncount=$((Ncount - 1))
            done
        fi
        cat "$POINTS_FILE" >> "$RAWFILE"
        truncate -s 0 "$POINTS_FILE"
    done

    cat "$POINTS_FILE" >> "$RAWFILE"
    echo "Done. All data points written to: $RAWFILE"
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
# call using  variable values; average = 0 (no averaging)
#run_experiments "$N_start" "$increment" "$NumberOfNs" "$metric" 1 Karr[@] localsizearr[@] localsizearrcpuhyb[@]
printf ".....\n"

# example concrete call; average = 1 (do averaging)
run_experiments 5000000 0 "${#bs[@]}" "$metric" 1 Karr[@] bs[@] bsc[@]
printf "END">>"$RAWFILE"
    truncate -s 0 "$"
    truncate -s 0 "$file4"  
    ./scripts/outcleaner.sh