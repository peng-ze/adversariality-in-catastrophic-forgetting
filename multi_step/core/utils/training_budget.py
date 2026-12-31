"""Resolve an opt-in new-task step budget without changing epoch defaults."""


def task_epoch_budget(task_idx, configured_epochs, batches_per_epoch, config):
    if task_idx == 0 or not config.get('inc_step_controls_epochs', False):
        return configured_epochs
    steps = int(config['inc_step'])
    if steps < 0:
        raise ValueError('inc_step must be nonnegative when it controls epochs')
    batches = min(batches_per_epoch, int(config.get('step_per_epoch', batches_per_epoch)))
    if batches <= 0 and steps > 0:
        raise ValueError('a positive new-task step budget requires a nonempty epoch')
    return 0 if steps == 0 else max(configured_epochs, (steps + batches - 1) // batches)
