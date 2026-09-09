# Training

This module defines the training of the framework.

-train_orchestrator
-train_runner
-train_step
-training_utils
-loss_functions

## Design

The orchestrator assembles  the components using the config files and then calls the runner.
The runner implements the stage and epoch loops. Standard training uses the full dataset
every epoch; adding a `curriculum` block to the training config reveals the data in fixed
stages instead.
The train_step implements one update step
