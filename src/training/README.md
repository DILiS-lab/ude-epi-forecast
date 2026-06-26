# Training

This module defines the training of the framework.

-train_orchestrator
-train_runner
-training_strategies
-train_step
-training_utils
-loss_functions

## Design

The orchestrator assembles  the components using the config files and then calls the runner.
The runner implements the training loop adhering to the strategy function called from the strategies script
The train_step implements one update step
