#!/usr/bin/env python3
"""Generate a visual directory-tree diagram for the neural_ode repository."""

FOLDERS_ONLY = True   # set False to also show files

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

# ── Palette ──────────────────────────────────────────────────────────────────
EXT_COLORS = {
    'py':    '#3572A5',
    'yaml':  '#D9230F',
    'yml':   '#D9230F',
    'csv':   '#237346',
    'ipynb': '#F37726',
    'md':    '#366994',
    'pdf':   '#C00000',
    'tex':   '#3D8B37',
    'bib':   '#8B7336',
}
FOLDER_MAIN = '#F6C93E'
FOLDER_TAB  = '#E0A820'
FOLDER_EDGE = '#C9A020'
FILE_BG     = '#F5F5F5'
FILE_EDGE   = '#BBBBBB'
LINE_COLOR  = '#444444'


def get_ext(name):
    if '.' in name:
        ext = name.rsplit('.', 1)[-1].lower()
        return EXT_COLORS.get(ext, '#888888'), ext.upper()[:4]
    return '#888888', '?'


# ── Tree structure ────────────────────────────────────────────────────────────
def F(name, children=None):
    return {'label': name, 'type': 'folder', 'children': children or []}


def f(name):
    return {'label': name, 'type': 'file', 'children': []}


TREE = F('neural_ode', [
    f('run_forecast.py'),
    f('pyproject.toml'),
    F('configs', [
        f('config.yaml'),
        F('data', [
            f('covid_counts_max.yaml'),
            f('seir_syn.yaml'),
            f('sir_synthetic.yaml'),
        ]),
        F('models', [
            f('mlp.yaml'), f('flow_seir.yaml'), f('ncde_node.yaml'),
            F('priors', [f('sir.yaml'), f('seir.yaml'), f('seiar.yaml')]),
            F('transforms', [f('log.yaml'), f('no_transform.yaml')]),
        ]),
        F('presets', [f('default.yaml'), f('covid_seir.yaml'), f('ude_synth.yaml')]),
        F('training', [f('standard.yaml'), f('curriculum.yaml'), f('adaptive_curriculum.yaml')]),
    ]),
    F('data', [
        F('covid',            [f('small_covid_data.csv')]),
        F('pred_prey',        [f('lynx_hare_data.csv'), f('download_data.py')]),
        F('simbaml_synthetic', [f('SEIR_0.csv'), f('SIR_full_0.csv'), f('SIR_N_germany.csv')]),
    ]),
    F('src', [
        F('data', [
            f('data_structures.py'), f('experiment_setup.py'),
            f('preprocess.py'), f('window.py'),
        ]),
        F('models', [
            f('base_ode.py'), f('base_ude.py'), f('mlp.py'), f('ncde.py'),
            F('model_utils', [
                f('initial_conditions.py'),
                f('model_transform.py'),
                f('prediction_maps.py'),
            ]),
            F('priors', [
                f('sir.py'), f('seir.py'), f('seiar.py'), f('lotka_volterra.py'),
            ]),
        ]),
        F('training', [
            f('train_orchestrator.py'), f('training_strategies.py'),
            f('loss_functions.py'), f('train_step.py'),
        ]),
        F('utils', [
            f('plotting.py'), f('run_logging.py'),
            f('save_run.py'), f('load_run.py'),
        ]),
    ]),
    F('hydra_aggregators', [
        f('local_aggregator.py'), f('load_aggregated_from_df.py'), f('plotting_aggregate.py'),
    ]),
    F('wandb_sweeps', [
        f('mlp_horizon.yaml'), f('ude_seed_sweep.yaml'), f('sweep_aggregator.py'),
    ]),
    F('notebooks', [
        f('covid_small_data_analysis.ipynb'),
        f('sweep_analysis.ipynb'),
        f('synethetic_analysis.ipynb'),
    ]),
    F('documents', [f('node_guide.pdf'), f('node_guide.tex'), f('node.bib')]),
    F('tests',     [f('test_sir_prior.py')]),
])

# ── Layout ────────────────────────────────────────────────────────────────────
COL_W = 3.8   # horizontal distance between depth levels
ROW_H = 0.52  # vertical space per leaf node


def assign_positions(node, depth=0, y_start=0.0):
    """Returns ([(node, x, y), ...], total_y_span)."""
    x = depth * COL_W

    if not node['children']:
        return [(node, x, y_start)], ROW_H

    all_pos  = []
    child_y  = y_start
    child_ys = []

    for child in node['children']:
        child_pos, child_h = assign_positions(child, depth + 1, child_y)
        child_ys.append(child_pos[0][2])
        all_pos.extend(child_pos)
        child_y += child_h

    node_y = (child_ys[0] + child_ys[-1]) / 2.0
    all_pos.insert(0, (node, x, node_y))
    return all_pos, child_y - y_start


# strip file nodes when FOLDERS_ONLY is True
# was: positions, total_h = assign_positions(TREE)
def strip_files(node):
    if node['type'] == 'file':
        return None
    children = [strip_files(c) for c in node['children']]
    return {**node, 'children': [c for c in children if c is not None]}

render_tree = strip_files(TREE) if FOLDERS_ONLY else TREE
positions, total_h = assign_positions(render_tree)
pos_map = {id(node): (x, y) for node, x, y in positions}

# ── Figure setup ──────────────────────────────────────────────────────────────
IW, IH   = 0.58, 0.38      # icon width / height
LABEL_DX = IW + 0.14       # label x-offset from node x

fig_w = 22.0
fig_h = total_h + 1.4

fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.set_xlim(-0.4, fig_w - 0.4)
ax.set_ylim(-0.7, total_h + 0.7)
ax.invert_yaxis()
ax.axis('off')
fig.patch.set_facecolor('#FFFFFF')
ax.set_facecolor('#FFFFFF')


# ── Icon drawing ──────────────────────────────────────────────────────────────
def draw_folder(ax, x, y):
    ax.add_patch(FancyBboxPatch(
        (x, y - IH / 2), IW, IH,
        boxstyle='round,pad=0.03', lw=0.9,
        facecolor=FOLDER_MAIN, edgecolor=FOLDER_EDGE, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (x + 0.04, y - IH / 2 - IH * 0.28), IW * 0.44, IH * 0.28,
        boxstyle='round,pad=0.02', lw=0.7,
        facecolor=FOLDER_TAB, edgecolor=FOLDER_EDGE, zorder=3,
    ))


def draw_file(ax, x, y, color, ext):
    fw, fh = IW * 0.82, IH
    ax.add_patch(FancyBboxPatch(
        (x, y - fh / 2), fw, fh,
        boxstyle='round,pad=0.02', lw=0.6,
        facecolor=FILE_BG, edgecolor=FILE_EDGE, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y - fh / 2), fw, fh * 0.37,
        boxstyle='round,pad=0.02', lw=0,
        facecolor=color, edgecolor='none', zorder=3,
    ))
    ax.text(
        x + fw / 2, y - fh / 2 + fh * 0.185, ext,
        ha='center', va='center',
        fontsize=4.5, color='white', fontweight='bold', zorder=4,
    )


# ── Connector lines ───────────────────────────────────────────────────────────
def draw_connectors(ax, node):
    if not node['children']:
        return
    px, py   = pos_map[id(node)]
    child_ys = [pos_map[id(c)][1] for c in node['children']]
    child_xs = [pos_map[id(c)][0] for c in node['children']]
    bus_x    = px + COL_W * 0.47

    ls_kw = dict(color=LINE_COLOR, lw=0.9, ls='--', dashes=(5, 3), zorder=1)
    # parent → bus
    ax.plot([px + IW + 0.06, bus_x], [py, py], **ls_kw)
    # bus vertical
    ax.plot([bus_x, bus_x], [min(child_ys), max(child_ys)], **ls_kw)
    # bus → each child
    for cx, cy in zip(child_xs, child_ys):
        ax.plot([bus_x, cx - 0.06], [cy, cy], **ls_kw)

    for child in node['children']:
        draw_connectors(ax, child)


# was: draw_connectors(ax, TREE)
draw_connectors(ax, render_tree)

# ── Nodes ─────────────────────────────────────────────────────────────────────
for node, x, y in positions:
    if node['type'] == 'folder':
        draw_folder(ax, x, y)
        fs = 10 if node['label'] == 'neural_ode' else 8.5
        ax.text(x + LABEL_DX, y, node['label'],
                ha='left', va='center', fontsize=fs,
                color='#111111', fontweight='bold')
    # was: else:
    elif not FOLDERS_ONLY:
        color, ext = get_ext(node['label'])
        draw_file(ax, x, y, color, ext)
        ax.text(x + LABEL_DX, y, node['label'],
                ha='left', va='center', fontsize=7.5, color='#222222')

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(
    fig_w / 2 - 0.3, -0.42,
    'neural_ode  ·  Repository Structure',
    ha='center', va='center', fontsize=13, fontweight='bold', color='#1A1A1A',
)

# ── Legend (only shown with files) ───────────────────────────────────────────
if not FOLDERS_ONLY:
    legend_items = [
        ('PY',   '#3572A5', 'Python source'),
        ('YAML', '#D9230F', 'YAML config'),
        ('CSV',  '#237346', 'CSV data'),
        ('IPYN', '#F37726', 'Jupyter notebook'),
        ('PDF',  '#C00000', 'PDF document'),
    ]
    lx = 0.2
    ly = total_h + 0.45
    for ext, color, label in legend_items:
        fw_l, fh_l = IW * 0.62, IH * 0.82
        ax.add_patch(FancyBboxPatch(
            (lx, ly - fh_l / 2), fw_l, fh_l,
            boxstyle='round,pad=0.02', lw=0.5,
            facecolor=FILE_BG, edgecolor=FILE_EDGE, zorder=2,
        ))
        ax.add_patch(FancyBboxPatch(
            (lx, ly - fh_l / 2), fw_l, fh_l * 0.37,
            boxstyle='round,pad=0.02', lw=0,
            facecolor=color, edgecolor='none', zorder=3,
        ))
        ax.text(lx + fw_l / 2, ly - fh_l / 2 + fh_l * 0.185, ext,
                ha='center', va='center', fontsize=4.2,
                color='white', fontweight='bold', zorder=4)
        ax.text(lx + fw_l + 0.14, ly, label,
                ha='left', va='center', fontsize=7.5, color='#333333')
        lx += 2.8

# ── Save ──────────────────────────────────────────────────────────────────────
# was: plt.savefig('documents/repo_tree.png', ...)
out_path = Path(__file__).parent / 'repo_tree.png'
plt.savefig(
    out_path,
    dpi=150, bbox_inches='tight', facecolor='#FFFFFF',
)
print(f'Saved → {out_path}')
