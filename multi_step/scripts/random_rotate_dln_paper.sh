#!/usr/bin/env bash
source "$(dirname "$0")/dln_common.sh"
# Shared old models and the same rank/depth/new-seed grid as multistep training.
for i in ${Is:-1 2 3 4 5}; do
for D in ${DEPTHS:-4 6 8 10}; do
for rank in ${RANKS:-2 4 6 8 10}; do
    (( D >= 4 && D % 2 == 0 ))
    depth=$((D/2-1))
    lr=$("$dln_python" -c "print(.1 * min(5.0, $rank / 2.0 * (1.0 + max(0, 5 - $depth))))")
    checkpoint="$dln_root/old/D${D}_r${rank}_s${i}/checkpoint.pt"
    [[ -f "$checkpoint" ]] || { echo "Missing old model: $checkpoint" >&2; exit 2; }
    old_output="$dln_root/paper/old/D${D}_r${rank}_s${i}"
    for new_seed in ${NEW_SEEDS:-11100}; do
    for inc_lr in ${INC_LRS:-1e-1}; do
    for training in ${PAPER_TRAININGS:-gd sgd}; do
        output="$dln_root/paper/D${D}_r${rank}_s${i}/n${new_seed}/lr${inc_lr}/$training"
        full_batch=0
        run="$output/training"
        if [[ "$training" == gd ]]; then
            full_batch=1
            long_run="$dln_root/new/D${D}_r${rank}_s${i}/n${new_seed}/lr${inc_lr}/DLNFinetune_none"
            # Reuse the long GD trajectory when it already contains the paper fields.
            if [[ -f "$long_run/done.json" ]] && head -n 1 "$long_run/metrics.csv" | rg -q 'old_forgetting'; then
                run="$long_run"
            fi
        elif [[ "$training" != sgd ]]; then
            echo "Unknown paper training: $training" >&2; exit 2
        fi
        if [[ "$run" == "$output/training" ]]; then
            dln_run "$run" --seed "$i" --dln-new-seed "$new_seed" \
              --backbone.kwargs.depth "$depth" --tasks.mnist.rank "$rank" \
              --dln-old-checkpoint "$checkpoint" --optimizer.kwargs.lr "$lr" \
              --optimizer.kwargs.inc-lr "$inc_lr" --inc-step 200 \
              --classifier.name DLNFinetune --classifier.kwargs.full-batch "$full_batch" "$@"
        fi
        if [[ ! -f "$output/done.json" ]]; then dln_wait_for_space; fi
        "$dln_python" tools/analyze_dln_paper.py "$run" --output "$output" \
          --skip-completed \
          --old-output "$old_output" --device "cuda:${DLN_DEVICE:-0}" \
          --trace-probes "${TRACE_PROBES:-400}" --cdf-probes "${CDF_PROBES:-8}" \
          --cdf-steps "${CDF_STEPS:-150}"
    done
    done
    done
done
done
done
