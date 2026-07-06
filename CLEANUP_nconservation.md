# N-conservation experiment — cleanup checklist

Files added/changed in commit `dfdcf5e` ("wip - Add an experiment dmonstrating the
importance of conserving N."). Check items off as we review them together; unchecked
= not yet discussed.

Make sure the whole experiment runs with a single click.

## Generator (ground truth)

- [X] `configs/priors/sir_quad.yaml` — KEEP
- [X] `src/priors/sir_quad.py` — KEEP
- [X] `src/priors/__init__.py` (registration of `PriorSirQuad`) — KEEP
- [X] `tests/test_sir_quad.py` — REMOVED
- [X] `configs/scripts/gen_prior.yaml` — KEEP
- [X] `scripts/gen_synth_from_prior.py` — KEEP, incl. generator sanity print block
- [X] `data/synth_from_this_repo/sir_quad_nconservation.csv` — KEEP (data, not code)

## UDE training side

- [X] `configs/priors/sir_const.yaml` — KEEP as-is
- [X] `configs/data/sir_quad_nconservation.yaml`
- [X] `configs/presets/nconservation.yaml` — KEEP, changed the output dir
- [X] `configs/presets/nconservation_repair.yaml` — KEEP, updated to inline the training-loss override
- [X] `configs/training/standard_conserving.yaml` — REMOVED (folded into an inline `training.loss` override in `nconservation_repair.yaml`; was ~90% duplicate of `standard.yaml`)
- [X] `src/models/ude.py` (`clamp_state` flag)

## Experiment write-up

- [X] `experiments/n_conservation/run.sh` — KEEP, updated to pass fixed explicit result paths
- [X] `experiments/n_conservation/collect_and_plot.py` — KEEP, removed mtime-based auto-discovery (was silently picking newest run, could grab stale results); now requires explicit paths
- [X] `experiments/n_conservation/n_conservation.md` — RENAMED to `README.md`, rewritten as an entry-point doc (purpose, design w/ links to every config, single-command run instructions, embedded figures + interpretation)
- [X] `experiments/n_conservation/figures/fig1_conservation.png` — KEEP
- [X] `experiments/n_conservation/figures/fig2_fit.png` — KEEP
- [X] `experiments/n_conservation/figures/fig3_correction.png` — KEEP
- [X] `experiments/n_conservation/figures/fig4_compartments.png` — KEEP
- [X] `experiments/n_conservation/figures/.gitkeep` — REMOVED (redundant now that figures are committed)






* I want the NNs to be time independent.
*
