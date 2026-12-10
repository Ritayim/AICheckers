#!/bin/bash
# Run kingsrow_scores.py over every game file in the three matchup folders.
# Resumable: skips games whose *_scores.json already exists.
set -u
cd "C:/kingsrow_test" || exit 1

DLL="C:/Program Files (x86)/CheckerBoard/engines/Kingsrow64.dll"
UNITS=111.5
TIME=2.0
PAR=${1:-4}

mkdir -p results/lamma_vs_gemma results/qwen_vs_llama results/qwen_vs_gemma logs

job() {
    folder="$1"
    id="$2"
    out="results/${folder}/${id}"
    log="logs/${folder}_${id}.log"
    if [ -f "${out}_scores.json" ]; then
        echo "SKIP ${folder}/${id} (already scored)"
        return 0
    fi
    echo "START ${folder}/${id}"
    python kingsrow_scores.py "${folder}/games/${id}.json" --dll "$DLL" \
        --units-per-man "$UNITS" --time "$TIME" --out "$out" > "$log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "FAIL  ${folder}/${id} (rc=$rc) see $log"
    else
        echo "DONE  ${folder}/${id}"
    fi
}
export -f job
export DLL UNITS TIME

for folder in lamma_vs_gemma qwen_vs_llama qwen_vs_gemma; do
    for game in "$folder"/games/*.json; do
        id=$(basename "$game" .json)
        printf '%s\n%s\n' "$folder" "$id"
    done
done | xargs -P "$PAR" -n 2 bash -c 'job "$1" "$2"' _
