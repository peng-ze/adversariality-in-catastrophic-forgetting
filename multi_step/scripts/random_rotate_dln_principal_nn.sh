#!/usr/bin/env bash
source "$(dirname "$0")/dln_common.sh"
# Existence experiment: old-input PP rotation + added rank-128 pure-NN target.
# Default old LR .13 is a documented departure; old WD .001 and 200 epochs stay fixed.
for i in ${Is:-1 2}; do
for D in ${DEPTHS:-4}; do
    (( D >= 4 && D % 2 == 0 ))
    depth=$((D / 2 - 1))
    rank=${RANK:-10}
    (( rank > 4 ))
    old_lr=${OLD_LR:-.13}
    checkpoint="${OLD_ROOT:-$dln_root/old}/D${D}_r${rank}_s${i}/checkpoint.pt"
    if [[ ! -f "$checkpoint" ]]; then
        dln_run "$(dirname "$checkpoint")" --seed "$i" --backbone.kwargs.depth "$depth" \
          --tasks.mnist.rank "$rank" --optimizer.kwargs.lr "$old_lr" \
          --dln-stop-after-old 1 --dln-save-old-checkpoint "$checkpoint" "$@"
    fi
    # Every old principal channel gets the same background multiplier except the weakest.
    channels=""
    for (( channel=0; channel<rank; channel++ )); do
        multiplier=${BACKGROUND_SCALE:-1.1}
        if (( channel == rank-1 )); then multiplier=${WEAK_MODE_SCALE:-4}; fi
        channels+="${channels:+,}${channel}:${multiplier}"
    done
    for new_seed in ${NEW_SEEDS:-11100}; do
    for scale in ${NN_SCALES:-.2 .4}; do
    for training in ${TRAININGS:-gd quadratic principal no_nn}; do
        method=DLNFinetune
        constraint=none
        principal_start=0
        case "$training" in
          gd) ;;
          quadratic) method=SecondOrderApproximatedLossLandscape ;;
          principal) method=PrincipalSpaceOnly; principal_start=${SWITCH_STEP:-1000} ;;
          no_nn) constraint=no_nn ;;
          *) echo "Unknown training $training" >&2; exit 2 ;;
        esac
        directory="$dln_root/new/D${D}_r${rank}_s${i}/n${new_seed}/scale${scale}/$training"
        dln_run "$directory" --seed "$i" --dln-new-seed "$new_seed" \
          --dln-old-checkpoint "$checkpoint" --backbone.kwargs.depth "$depth" \
          --tasks.mnist.rank "$rank" --optimizer.kwargs.lr "$old_lr" \
          --optimizer.kwargs.inc-lr "${INC_LR:-5}" --inc-step "${INC_STEPS:-120000}" \
          --classifier.name "$method" --classifier.kwargs.update-constraint "$constraint" \
          --classifier.kwargs.constraint-start-step "${SWITCH_STEP:-1000}" \
          --classifier.kwargs.principal-start-step "$principal_start" \
          --dln-rotation-angle 0 --dln-principal-rotation-angle .03 --dln-principal-partner 4 \
          --dln-channel-scales "$channels" --dln-nn-rank "${NN_RANK:-128}" --dln-nn-scale "$scale" \
          --dln-diagnostic-steps 1000,1001,10000,20000,40000 --dln-dense-steps 200 "$@"
    done
    done
    done
done
done
