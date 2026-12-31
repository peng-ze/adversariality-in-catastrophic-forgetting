#!/usr/bin/env bash
source "$(dirname "$0")/dln_common.sh"
base_lr=1e-1
base_wd=1e-3
# D is the actual number of linear layers; block depth = D/2 - 1.
# Remove duplicate/empty original loop entries and honor the explicit no-D2 constraint.
Is="${Is:-1 2 3 4 5}"
for inc_lr in ${INC_LRS:-1e-1}; do
for i in $Is; do
for D in ${DEPTHS:-4 6 8 10}; do
for rank in ${RANKS:-2 4 6 8 10}; do
    (( D >= 4 && D % 2 == 0 ))
    depth=$((D / 2 - 1))
    lr=$("$dln_python" -c "print($base_lr * min(5.0, $rank / 2.0 * (1.0 + max(0, 5 - $depth))))")
    old_directory="$dln_root/old/D${D}_r${rank}_s${i}"
    checkpoint="$old_directory/checkpoint.pt"
    # Train each old task once: original 200 epochs, batch 512, all-step WD .001.
    dln_run "$old_directory" --seed "$i" --backbone.kwargs.depth "$depth" \
      --tasks.mnist.rank "$rank" --optimizer.kwargs.lr "$lr" \
      --optimizer.kwargs.init-weight-decay "$base_wd" --init-epoch 200 \
      --dln-stop-after-old 1 --dln-save-old-checkpoint "$checkpoint" "$@"
    # Optional first pass prepares the complete old-model grid for all paper analyses.
    if [[ "${DLN_STAGE:-all}" == old ]]; then continue; fi
    for new_seed in ${NEW_SEEDS:-11100}; do
    for training in ${TRAININGS:-DLNFinetune SecondOrderApproximatedLossLandscape PrincipalSpaceOnly}; do
    for constraint in ${CONSTRAINTS:-none input_nonprincipal input_layer}; do
        # PrincipalOnly is a separate PP training comparison, with no extra freeze.
        if [[ "$training" == PrincipalSpaceOnly && "$constraint" != none ]]; then continue; fi
        directory="$dln_root/new/D${D}_r${rank}_s${i}/n${new_seed}/lr${inc_lr}/${training}_${constraint}"
        dln_run "$directory" --seed "$i" --dln-new-seed "$new_seed" \
          --backbone.kwargs.depth "$depth" --tasks.mnist.rank "$rank" \
          --dln-old-checkpoint "$checkpoint" --optimizer.kwargs.lr "$lr" \
          --optimizer.kwargs.inc-lr "$inc_lr" --classifier.name "$training" \
          --classifier.kwargs.update-constraint "$constraint" \
          --inc-step "${INC_STEPS:-8000}" --dln-dense-steps 200 "$@"
        if [[ "$training" == SecondOrderApproximatedLossLandscape && "${DLN_MODES:-1}" == 1 && ! -f "$directory/negative_modes/modes.json" ]]; then
            dln_wait_for_space
            "$dln_python" tools/analyze_dln_modes.py "$directory" \
              --device "cuda:${DLN_DEVICE:-0}" --count "${MODE_COUNT:-3}"
            # Include newly completed mode archives, keeping all tensors and source hashes.
            dln_compact "$directory"
        fi
    done
    done
    done
done
done
done
done
