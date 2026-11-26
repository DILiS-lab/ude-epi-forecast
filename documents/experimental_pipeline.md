# Experimental pipeline

The experiment has two levels. The lower level is a single fit: one dataset, prior, forecast origin, model and starting point, trained and saved by one call of `run_forecast.py` (next section). The upper level, described here, decides which fits are run.

Code that does not exist yet is marked *(not in the code)*; values that are not decided yet are marked `???`.

## Things we decide after seeing the data

Some choices can only be made per dataset. To keep them blind, the data holders give us facts, and fixed rules turn these facts into config values. For every dataset we need:

- the disease, the country and the period, and the population size;
- what is measured (reported cases, hospitalisations, wastewater, ...) and how often;
- whether a value is the count on its day, or a total over the period since the previous observation
- the time column in days, because all kinetic parameters are rates per day;

From these, the rules below set the prior, the origins and horizons, the noise model, the prediction map, the starting ranges of the initial conditions, and the validity ranges.

### What is swept

For every dataset, every combination of the following is one fit:

| what                            | values                                                                                                                                      | decided |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| prior                           | several per dataset; which ones by disease: `???` (Does it make sense to use all priors for each dataset)                                 | partly  |
| forecast origin `train_end`   | Needs to be determined per dataset based on the number of data points, and the minimum context length that makes sense for a given dataset. | no      |
| model                           | UDE constructions `???`, pure prior, neural ODE (`mlp`), statistical baselines `???` *(not in the code)*                            | partly  |
| starting point `ode_init.row` | 0 to `n_starts` − 1, at least 1000                                                                                                       | yes     |

The forecast horizon is not swept. Each fit can forecast up to the longest horizon, and the error at each shorter horizon is read off afterwards.

Each fit is one call of `run_forecast.py`. The neural ODE uses no prior, so it is run once per origin rather than once per prior. The number of calls is

N = Σ over datasets of origins × (priors × 4 + 1) × starts,

where 4 counts the models that use a prior (three UDE constructions and the pure prior) and 1 the neural ODE. Statistical baselines are not counted. With 10 priors and 1000 starts, this is 41,000 calls per dataset and origin, or about 450,000 per origin over the 11 datasets. The number of origins is only known once the data are released: 10 origins per dataset give about 4.5 million calls, 30 origins about 13.5 million.

One call currently takes about 19 s on a laptop, of which 8 s are training, so 4.5 million calls are about 24,000 CPU-hours. Allegro also accepts at most 15,000 jobs at a time, so one call per job is not possible at this scale. One call will have to train many starts at once *(not in the code)*.

## `run_forecast.py`

At the center of the Experimental pipeline lies the `run_forecast.py` script. The job of this script is to load the data, split and scale it, generate values of the differnt the ensemle members, initialize the models using these values, train the model, and save the predictions. A config file that goes into his script contains all the information required to execute the steps above.

`???` means we haven't decided yet; the comment lists the options. `PR #n` means the setting only exists in that pull request so far. Everything else is what we use now.

This script executes the following steps sequentially:

### Import data

Reads a single time series from a CSV file: the column `col` of the file at `path`. Time is either an integer column of the file (`time_col`) or the row number; there are no calendar dates. The rows are sorted by time, rows with a missing value are dropped without shifting the time axis, and only the part of the series inside `window` is kept. If `observation_space` is `fractions`, the values are divided by `population`.

```YAML
data:                          # one config per dataset
  path: ???                    # CSV file
  col: ???                     # column with the observations
  time:
    time_col: ???              # integer time column, or null for the row number
  window:                      # part of the series that is used, on the time axis
    start: ???
    end: ???
  population: ???              # needed by the prior
  modelling_space:
    observation_space: ???     # counts | fractions
```

### Data split and preprocessing

Based on the chosen origin (`train_end`) and the forecast horizon, the data is divided into a training and a forecast split. The training split holds every point with time from `train_start` to `train_end`, and the forecast split every point after `train_end` up to `train_end + horizon`. If specified, a scaler is fitted to the training split only and applied to both splits. Time is divided by `train_end`, so the model gets no information about how long the series continues. The ODE is also solved in this scaled time; the rates and the solver's first step `dt0` are given per day and converted. (I need to talk about the unit of time in the dataset)

```YAML
experiments:
  mode: forecast
  train_start: 0               # expanding window: training always starts at the beginning
  train_end: ???               # origin; swept over the data points from the 10th on
  horizon: ???                 # longest horizon, in units of the time axis

data:
  time:
    time_scaling: max          # max (time / train_end) | none
  modelling_space:
    y_scaler: ???              # identity | max | minmax | standard | log_standard
```

### Starting values of the ensemble members

The number of members in the ensemble is determined by `n_starts`. Each member of this ensemble has a randomly sampled initial value for kinetic parameters (KP), initial conditions (IC), and neural netweok weights. KPs and ICs are sampled from predifined distributions using Latin Hypercube sampling. The distributions must lie inside the bounds of each parameter (see Model). NN weights are initialised using the default Equinox distributions and samplers, and the weights of the last layer are then multiplied by 1e-4. The network's correction therefore starts at almost zero, and every UDE starts almost exactly as its pure prior.

```YAML
ode_init:
  method: multistart_latin_hyper_cube
  n_starts: 1000             # at least 1000
  ode_init_seed: 0           # which table
  row: 0                     # set per run by the sweep
  # kinetic parameters and all initial values in the hypercube (PR #97)

experiments:
  seed: ???                  # plan: seed = row (needs a sweep that sets both)
```

### Model

A model is made of a mechanistic prior and an architecture. The prior is a compartment model chosen by `priors`, and it defines the compartments and the kinetic parameters. The architecture decides how a neural network is combined with the prior. In a UDE, the network corrects some of the prior's kinetic parameters or processes; `construction` sets where and how the correction enters, and `alpha` sets which parameters or processes are corrected. The baselines are the pure prior, which has no network, and a neural ODE, where the network replaces the prior entirely. The size of the network and it's activations is set by `nn`, its input by `nn_input_mode`, and the ODE is solved with the Tsit5 solver.

What is compared with the data is one flow of the prior, chosen by `pred_flow_index`: new infections S→I in SIR-type priors, E→I in SEIR-type priors, and P→I in SEPIAR. The flow is the rate per day at the time of each observation, not a sum over the day. In a UDE the flow includes the network's correction. The neural ODE has no flows; a learned readout maps its state to a positive prediction.

Every kinetic parameter has a lower and an upper bound. A trainable parameter is stored as an unbounded raw value, and its value is `lower + (upper − lower) · sigmoid(raw)`, so the optimizer works without constraints and the value can never leave its bounds. Whether a parameter is trained or fixed is set per parameter (`trainable`). The network's correction respects the same bounds in the parameter-level UDEs: `parameter_perturbative` uses a logit link and `parameter_additive` a two-sided softplus, both keeping the corrected value inside (lower, upper). `process_perturbative` multiplies a process by `1 + expm1(nn)`, which keeps it positive but has no upper bound (PR #73 changes this to the identity, which also drops positivity).

The population N is fixed to `data.population`. The initial conditions are set by the `z0` block of the prior: S is N minus all other compartments, R starts at 0 and is fixed, and the other compartments (E and I in SEIR) are trained, bounded the same way, between 1 and 10% of N.

The solver uses an adaptive step size (PID controller, rtol 1e-3, atol 1e-6), and gradients are computed through the solver by recursive checkpointing. A solve that needs more than `max_steps` steps raises an error and the run stops; what to do with such fits is `???`. All computations are in 32-bit floats.

```YAML
# chosen with priors=<config>, several per dataset; which ones not decided: ???
#   si | sis | sir | sirs | seir | seirs | seis | seiar | siar | sepiar
#   literature ranges and bounds: PR #102
priors:                      # seir on main shown as an example
  pred_flow_index: 1         # observed flow; seir: E -> I
  prior:
    beta:                    # one kinetic parameter, seir on main
      lower: 0.05
      upper: 2.0
      trainable: true
  z0:                        # initial conditions, seir
    S: MassConservation      # S = N - E - I - R
    E: {lower: 1, upper: 0.1 * N, trainable: true}
    I: {lower: 1, upper: 0.1 * N, trainable: true}
    R: {value: 0, trainable: false}

# chosen with architecture=<config>:
#   parameter_perturbative | parameter_additive | process_perturbative (UDEs)
#   pure_prior | mlp (neural ODE)
architecture:
  model:
    construction: ???        # fixed by the chosen config; pure_prior: none, mlp: no such key
    alpha: ???               # which parameters / processes the network corrects
    nn_input_mode: ???       # time | full_state | normalized_state | fourier_time (PR #90)
    autonomous: false

nn: standard                 # small | standard | large
                             # standard: width 64, depth 2, tanh

solvers:                     # solvers=tsit5
  solver: diffrax.Tsit5
  stepsize_controller:       # PIDController
    rtol: 1e-3
    atol: 1e-6
  dt0: 0.1                   # first step, in days
  max_steps: 100000
  # adjoint: RecursiveCheckpointAdjoint (in the code)
  # failed solves: ???       # now: error, the run stops
  # precision: float32 (jax_enable_x64 not set)
```

### Training

Each model is trained on its training split for `num_epochs` epochs with Adam and an exponentially decaying learning rate. The network, the kinetic parameters, the initial conditions and the noise model each have their own learning rate (`param_groups`). Training has two phases. In the warm-up, only the mean is fitted with log-MSE for `warmup.epochs` epochs. The noise model's parameters are then set from the residuals of this fit, the optimizer is reset, and for the remaining epochs everything is trained with the negative log-likelihood of the noise model (`obs_nll`). The noise model (`noise`) depends on the data type. There is no early stopping, no gradient clipping and no weight decay. Log-MSE adds 1e-8 to predictions and data before taking the log.

```YAML
training:
  num_epochs: ???            # main: 4000
  patience: null             # no early stopping
  loss: obs_nll              # PR #107

  optimizer:
    _target_: optax.adam
    learning_rate:
      _target_: optax.exponential_decay
      init_value: ???        # network; main: 2e-2, pilot: 1e-3
      transition_steps: 1
      decay_rate: 0.9995

  param_groups:              # PR #103
    kinetic:
      learning_rate:
        init_value: ???      # pilot: 5e-2
    initial_values:
      learning_rate:
        init_value: ???      # pilot: 5e-2
    noise:
      learning_rate:
        init_value: ???

  warmup:                    # PR #108
    epochs: ???              # part of num_epochs
    loss: log_mse
    noise_init: ???          # residuals | config

noise: ???                   # per data type (PR #107)
                             # gaussian | gaussian_hetero | negative_binomial | log_normal | poisson
```
