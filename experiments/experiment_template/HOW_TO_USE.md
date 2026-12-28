# How to run a small experiment

The template compares variants of a model on the same data, with the same starts. It works as it is: the example compares
standard and curriculum training. Everything to change is marked `TODO`.

## Which kind of experiment is it?

| kind | example | in `run.sh` | in `analyze.py` | figure to look at first |
|---|---|---|---|---|
| Is X useful? | curriculum, multiple shooting | one variant with X, one without | `COMPARISONS = {"with": "without"}` | `scores.png` |
| Are these the same? | UDE constructions | one variant `scan` without overrides, all constructions in `MODELS` | `SCAN = {"architecture": ""}` | `forecasts/` |
| Which setting works best? | architecture scan | one variant `scan` with a sweep: `nn.width_size=16,64 nn.depth=1,2` | `SCAN = {"nn.width_size": "width", "nn.depth": "depth"}` | `overview.png` |

## Steps

**1. Write down the question** and what you need the answer for. Then the size:
datasets × variants × models × cut-offs × starts = number of runs.

**2. Copy the template,** from the repo root (`NAME` = folder name, also the name of the results folder):

```bash
NAME=my_experiment
cp -R experiments/experiment_template experiments/$NAME && rm experiments/$NAME/HOW_TO_USE.md
cp configs/presets/experiment_template.yaml configs/presets/$NAME.yaml
```

**3. Fill in the settings:** the preset, the settings block in `run.sh` (preset, models, datasets, variants) and the one in
`analyze.py`.

**4. Test on a laptop.** The first command only prints, the second does everything with tiny runs:

```bash
DRY_RUN=1 bash experiments/$NAME/run.sh
LOCAL=1 bash experiments/$NAME/run.sh
```

Then make the tables and figures (step 6) with `--name laptop_test`, look at them, and delete these folders again. The score
panels stay empty in this test, because a median needs at least 5 good fits.

**5. Run on the cluster,** in tmux. First a pilot with 20 starts: how many runs fit, how long do the jobs take? Then the full
run, e.g. `N_STARTS=100`. Commit before it and note the commit in the design. Don't copy new code to the cluster while jobs
are waiting, they would start with it.

**6. Make the tables and figures.** Copy the analysis folder to the laptop, then:

```bash
R=multirun/$NAME/<stamp>
mkdir -p $R && rsync -az <cluster>:<repo on the cluster>/$R/analysis $R/
uv run python experiments/$NAME/analyze.py tables $R/analysis
uv run python experiments/$NAME/analyze.py figures $R/analysis
```

Extra runs (another dataset, another loss) get `--name <extra>`, so they don't overwrite the main run.

**7. Write the documents:** design, then results, then the README.

## One job per document

| file | job | about |
|---|---|---|
| `README.md` | what did we find? Abstract, main figure, links | 300 to 450 words |
| `experiment_design.md` | what was done, and how to do it again | up to 2,000 words |
| `results.md` | what came out: tables, plots, limits | up to 1,300 words |

Each fact lives in one of them, the others link to it. For a small experiment, one README with all three parts is enough.
Write for a colleague who has never seen the experiment: explain a word where it first appears, and use short sentences.

## Before the PR

- [ ] `grep -rn TODO experiments/$NAME configs/presets/$NAME.yaml` finds nothing
- [ ] the numbers in the text match the tables
- [ ] the commands in the design work, and so do all links
- [ ] every figure in the text has a sentence that says what to see
- [ ] someone who doesn't know the experiment has read the README
