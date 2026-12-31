#!/usr/bin/env bash
# Full original Trainer; first-step higher-order diagnostics use local logging.
# Use the original Whitener and TaskDataLoader, including regression targets.
export DLN_CACHE=""
source "$(dirname "$0")/dln_common.sh"
# The project's YAML includes merge whole sections, not nested kwargs. Expand
# the small higher-order override without duplicating the base protocol in git.
mkdir -p "$dln_root"
higher_order_config="$dln_root/higher_orders_shard${SHARD_INDEX:-0}.yaml"
"$dln_python" - "$higher_order_config" <<'PYCONFIG'
import sys, yaml
from core.config import Config
base = Config._load_config_files('config/dln_ready.yaml')
patch = yaml.safe_load(open('config/dln_higher_orders.yaml'))
base.pop('includes', None)
base['dln_uniform_phi'] = patch['dln_uniform_phi']
for key in ('dln_old_decay_switch_epoch', 'dln_old_final_weight_decay'):
    base[key] = patch[key]
base['backbone']['kwargs'].update(patch['backbone']['kwargs'])
base['classifier']['name'] = patch['classifier']['name']
base['classifier']['kwargs'].update(patch['classifier']['kwargs'])
base['tasks']['mnist'].update(patch.get('tasks', {}).get('mnist', {}))
with open(sys.argv[1], 'w') as handle:
    yaml.safe_dump(base, handle, sort_keys=False)
PYCONFIG
# One process trains a fresh old model and measures its new tasks in memory.
# Shards partition the same grid; completed matching cases can be reused later.
shard_index=${SHARD_INDEX:-0}
shard_count=${SHARD_COUNT:-1}
(( shard_count > 0 && shard_index >= 0 && shard_index < shard_count ))
job=0
for seed in ${Is:-1 2 3}; do
for L in ${DEPTHS:-2 3 4 5 6 7 8}; do
for rank in ${RANKS:-2 4 6 8 10}; do
    assigned=$((job % shard_count)); job=$((job + 1))
    [[ $assigned -eq $shard_index ]] || continue
    depth=$("$dln_python" -c "print($L/2-1)")
    lr=$("$dln_python" -c "print(.1*min(5.,$rank/2*(1+max(0,5-$depth))))")
    case_root="$dln_root"
    case_decay=${OLD_WEIGHT_DECAY:-0.0001}
    case_switch=${OLD_DECAY_SWITCH_EPOCH:-0}
    # Optional policy chosen by the L=12,r=2 paired decay pilot. Separate roots
    # retain the original staged observation as a control, without overwriting it.
    if [[ -n ${DEEP_R2_FIXED_ROOT:-} ]] && (( L >= 12 && rank == 2 )); then
        case_root="$DEEP_R2_FIXED_ROOT"
        case_decay=0.001
        case_switch=0
    fi
    for mode in ${MODES:-1}; do
    for new_seed in ${NEW_SEEDS:-11100}; do
        directory="$case_root/new/D${L}_r${rank}_s${seed}/expected${mode}_n${new_seed}"
        args=(--config "$higher_order_config" --seed "$seed" --dln-new-seed "$new_seed"
          --backbone.kwargs.depth "$depth" --tasks.mnist.rank "$rank"
          --optimizer.kwargs.lr "$lr" --optimizer.kwargs.inc-lr "${INC_LR:-0.1}"
          --init-epoch 200 --optimizer.kwargs.init-weight-decay "$case_decay"
          --dln-old-decay-switch-epoch "$case_switch"
          --dln-old-final-weight-decay "${OLD_FINAL_WEIGHT_DECAY:-0.0001}"
          --optimizer.kwargs.inc-weight-decay 0.0 --inc-step 1
          --inc-random-rotate true --dln-data-cache ""
          --tasks.mnist.uniform-phi "${UNIFORM_PHI:-true}"
          --dln-stop-after-old 0 --dln-save-old-checkpoint "$directory/old_checkpoint.pt"
          --classifier.name HigherOrderAlignmentRecordedFinetune
          --classifier.kwargs.average-new-tasks "$mode"
          --classifier.kwargs.new-task-samples "${TASK_SAMPLES:-512}"
          --classifier.kwargs.trace-max-steps "${TRACE_SAMPLES:-512}"
          --classifier.kwargs.trace-min-steps 1
          --classifier.kwargs.trace-batch-size "${BATCH_SIZE:-8}"
          --classifier.kwargs.higher-order-seed "$new_seed"
          --classifier.kwargs.measurement-dir "$directory/measurements"
          --classifier.kwargs.p-max "${P_MAX:-12}")
        state=$("$dln_python" scripts/internal/run_state.py "$directory" -- "${args[@]}" "$@")
        [[ $state != complete ]] || { echo "Already complete: $directory"; continue; }
        echo "Starting L=$L rank=$rank seed=$seed; old epochs=200, old weight decay=$case_decay; switch after $case_switch epochs to ${OLD_FINAL_WEIGHT_DECAY:-0.0001} (0 disables switch)"
        dln_run "$directory" "${args[@]}" "$@" >"$directory/trainer.log" 2>&1
        "$dln_python" scripts/internal/run_state.py "$directory" -- "${args[@]}" "$@"
    done
    done
done
done
done
