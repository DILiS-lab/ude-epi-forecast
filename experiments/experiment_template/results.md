# Results: TODO title

TODO One sentence: what was compared, how many runs and starts. How it was done: [experiment_design.md](experiment_design.md).

## Answer

**TODO The answer in one sentence.** TODO The main reason, and when it doesn't hold.

## How to read the numbers

- **Good fit:** training R² of at least 0.8.
- **Score:** Mean Absolute Error (MAE) of the forecast ÷ MAE of persistence, the forecast that repeats the last training value.
  Below 1 the model beats persistence. We show the median over the good fits.
- **Too few fits:** fewer than 5 good fits, so no median.

## TODO First finding, as a heading

TODO A small table from `tables/summary.csv`:

| variant | dataset | good fits | score |
|---|---|---|---|
| | | | |

TODO One figure that shows it, with a bold first sentence that says what to see. In the forecast figures, the bands show how
much the starts disagree. They are not uncertainty intervals of the forecast.

**Start by start (optional).** TODO from `tables/comparisons.csv`: how many cut-offs are better, a tie or worse, and how many
single starts change. A tie in the median can hide that many starts change.

## Limits

- TODO what the data can't show, and what was not tested
- TODO share of good fits, and how many runs crashed

## Tables and figures

- [summary.csv](tables/summary.csv): good fits and scores of every variant, dataset, model and cut-off. `score_best_r2` is the
  score of the run with the highest training R²
- [comparisons.csv](tables/comparisons.csv): pairs of variants, start by start
- [overview.png](figures/overview.png): good fits and scores at a glance
- [scores.png](figures/scores.png): scores at every cut-off

TODO table with links to all forecast figures: one row per model, one column per dataset.
