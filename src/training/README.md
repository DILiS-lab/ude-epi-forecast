# Training

This module defines the training of the framework.

-train_orchestrator
-train_runner
-train_step
-training_utils
-loss_functions
-optimizers

## Design

The orchestrator assembles  the components using the config files and then calls the runner.
The runner implements the stage and epoch loops. Standard training uses the full dataset
every epoch; adding a `curriculum` block to the training config reveals the data in fixed
stages instead.
The train_step implements one update step

## Optimizer per parameter group

`optimizers.build_optimizer` builds the optimizer from `training.optimizer`. The model's
trainable arrays fall into groups that can need very different step sizes:

| Group | Model field | Holds |
|---|---|---|
| `kinetic` | `prior` | kinetic parameters (`KineticParameter.raw`) |
| `initial_values` | `z0_params` (z0 block) or `z0_free` (old z0 path) | initial values |
| `default` | everything else | network weights, trainable readouts |

An optional `training.param_groups` block gives a group its own settings; without it one
optimizer updates everything. Each entry is merged over `training.optimizer`, so it lists only
what differs; an entry with its own `_target_` replaces the optimizer for that group.

```yaml
training:
  optimizer: {...}                 # default group
  param_groups:
    kinetic:
      learning_rate: {init_value: 1e-2}
    initial_values:
      learning_rate: {init_value: 1e-2}
```

From the command line: `+training.param_groups.kinetic.learning_rate.init_value=1e-2`.
Each group's schedule counts steps on its own; curriculum stages reset every group's state.
