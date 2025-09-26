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
  shift 4
  local -a Karr=("${!1}")
  local -a localsizearr=("${!2}")
  local -a localsizearrcpuhyb=("${!3}")
  pad_array localsizearr "$NumberOfNs"
  pad_array localsizearrcpuhyb "$NumberOfNs"
  POINTS_FILE="/home/user/project/points.txt"
  truncate -s 0 "$POINTS_FILE"
if [ "$increment" -eq 0 ]; then
  for warmup_round in 1 2 ; do
    echo "Warmup round $warmup_round"
    for k in "${Karr[0]}"; do
        for i in "${!localsizearr[@]}"; do
            for device in 1 2 3; do
                echo "First runs, they iterate over K, get rid of JIT warning"
                 t=$(( warmup_round * 10000 ))
                echo "Running warmup with N=$t, K=$k, LS=${localsizearr[i]}, BS=${localsizearrcpuhyb[i]}, dev=$device..."
                # Compute big N
               

                ./execute.sh "$t" "$k" "${localsizearr[i]}" "${localsizearrcpuhyb[i]}" "$device"
                /home/user/project/build/project "$t" "$k" "${localsizearr[i]}" "${localsizearrcpuhyb[i]}" "$device" "$metric" 1
            done
        done
    done
done

else
  for k in "${Karr[@]}"; do
    for i in 1 2 3 4 5; do
      for device in 1 2 3; do
        echo "First runs, they iterate over K, get rid of JIT warning"
        t=$(( warmup_round * 1000000 ))
        echo "Running warmup with N=$t, K=$k, LS=${localsizearr[i]}, BS=${localsizearrcpuhyb[i]}, dev=$device..."

        # big N
        ((t=i*1000000))

        ./execute.sh "$t" "$k" "${localsizearr[0]}" "${localsizearrcpuhyb[0]}" "$device"
        /home/user/project/build/project "$t" "$k" "${localsizearr[0]}" "${localsizearrcpuhyb[0]}" "$device" "$metric" 1
      done
    done
  done
fi
    
truncate -s 0 "$POINTS_FILE"
file4="/home/user/project/logs/measurements.log"
truncate -s 0 "$file4"

for k in "${Karr[@]}"; do
    local BINARY="/home/user/project/build/project"

    if [ "$increment" -eq 0 ]; then
        # Use all indices of localsizearr for non-incremental runs
        for idx in "${!localsizearr[@]}"; do
            localsize_elem="${localsizearr[$idx]}"
            localsizecpu_elem="${localsizearrcpuhyb[$idx]}"
            N=$N_start  # or some fixed N if needed

            for device in 1 2 3; do
                echo "Running with N=$N, K=$k, LS=$localsize_elem, BS=$localsizecpu_elem, dev=$device..."
                ./execute.sh "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"
                $BINARY "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0
            done
        done
    else
        # Use NumberOfNs and increment as before
        local N="$N_start"
        local Ncount="$NumberOfNs"
        while [ "$Ncount" -gt 0 ]; do
            local idx=$(( NumberOfNs - Ncount ))
            localsize_elem="${localsizearr[$idx]}"
            localsizecpu_elem="${localsizearrcpuhyb[$idx]}"

            for device in 1 2 3; do
                echo "Running with N=$N, K=$k, LS=$localsize_elem, BS=$localsizecpu_elem, dev=$device..."
                ./execute.sh "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device"
                $BINARY "$N" "$k" "$localsize_elem" "$localsizecpu_elem" "$device" "$metric" 0
            done

            N=$(( N + increment ))
            Ncount=$(( Ncount - 1 ))
        done
    fi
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

rm -rf build/* && cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 4
printf "BEGIN" >> "$RAWFILE"
#run_experiments "$N_start" "$increment" "$NumberOfNs" "$metric" Karr[@] localsizearr[@] localsizearrcpuhyb[@]
printf "....."
run_experiments 5000000 0 "${#bs[@]}" "$metric" Karr[@] bs[@] bsc[@]
printf "END">>"$RAWFILE"
    truncate -s 0 "$file3"
    truncate -s 0 "$file4"  
    ./scripts/outcleaner.sh