# Differentiable Evo-Devo for Truss Design

A graph neural network learns to "grow" a 2D truss into a better one, trained
end-to-end by gradient descent **(no evolutionary search)**.

Starting from a seed truss, a GNN controller (GCN, GAT, or GraphSAGE) runs a few
*developmental* steps. At each step it reads the current structure as a graph and
nudges the **node coordinates** and **member cross-sectional areas**. The truss
physics (equilibrium, strain energy, volume) is implemented in PyTorch and is
fully differentiable, so the loss backpropagates through the physics and through
every developmental step straight into the GNN weights. Adam does the rest.

This is the gradient-based counterpart to my earlier evolutionary project,
[Cartesian Genetic Programming for Truss Optimization](https://github.com/Tahernezhad/Cartesian-Genetic-Programming-for-Truss-Optimization),
which solves the same problem by evolving developmental rules with CGP. Here the
controller is a neural network and the developmental rules are learned by
gradients instead of evolution, hence `no_ea`.

![Developmental rollout](assets/best_devo.gif)

*The seed truss (step 0) developing over 10–15 steps. Member colour/thickness
tracks cross-sectional area; the heat map shows per-member strain energy.*

## How it works

The loop for one training epoch:

1. Build a seed truss (`src/trusses.py`) and sense its physical state.
2. For each developmental step:
   - turn the current truss into a PyG `Data` graph, node features are the
     (x, y) coordinates, edge features are per-member strain energy and volume,
     both running-normalised;
   - the GNN predicts a coordinate delta per node and an area delta per member,
     each passed through `tanh` and scaled by `node_delta_scale` /
     `area_delta_scale` so a single step can't blow the geometry up;
   - apply the deltas (support nodes are masked so they stay put), then re-solve
     the physics.
3. The loss is the normalised total strain energy plus the normalised total
   volume at the final step, where "normalised" means divided by the seed
   truss's own values, so the number is comparable across problems.
4. `loss.backward()`, clip the gradient norm, `optimizer.step()`.

The physics lives in `src/environment.py`. It assembles the equilibrium system
for a pin-jointed truss and solves it with `torch.linalg.solve`, which keeps the
whole thing differentiable. Member forces give stresses, and strain energy is
`0.5 * stress^2 * volume / E`. If a truss becomes singular (mechanism), the step
returns a large penalty while keeping the autograd graph intact.

One consequence of the solve being a square system: each problem has to be
statically determinate (`2N = E + R`, where `R` is the number of constrained
support DOFs). `src/trusses.py` checks this up front so a bad truss fails with a
clear message instead of silently hitting the penalty branch.

## Repository layout

```
.
├── main.py                 # train a controller on one truss problem
├── replay.py               # load a trained model, replay it, export GIF/plots/CSVs
├── environment.yml         # conda environment (CPU or CUDA)
├── src/
│   ├── trusses.py          # the truss problems (Warren, Pratt, cantilever, ...)
│   ├── environment.py      # differentiable truss statics
│   ├── organism.py         # truss state + developmental updates + fitness
│   ├── gnn_model.py        # GCN / GAT(v2) / GraphSAGE backbones with node+edge heads
│   ├── network.py          # picks a backbone, runs the developmental rollout
│   ├── trainer.py          # gradient-descent training loop, checkpointing
│   ├── visualization.py    # truss plots, trajectories, metric curves
│   └── utils.py            # run-dir helper, running-stat normaliser
├── assets/                 # sample outputs used in this README
└── data/                   # created per run (gitignored)
```

## Truss problems

Pick one by setting `problem_name` in `main.py`:

| name                 | what it is                                                           |
| -------------------- |----------------------------------------------------------------------|
| `warren_9node`       | 9-node Warren bridge, single 17 kN point load at mid-span (baseline) |
| `pratt_8node`        | 8-node Pratt bridge, same supports/load, handy for A/B vs Warren     |
| `warren_distributed` | Warren geometry with 5 kN at each top-chord node (deck dead-load)    |
| `cantilever_tip`     | 6-node cantilever, pinned at the wall, 17 kN at the tip              |

Adding your own is just another function in `src/trusses.py` registered in the
`PROBLEMS` dict.

## Setup

```bash
conda env create -f environment.yml
conda activate gnn
```

`environment.yml` defaults to a CUDA 12.1 PyTorch build; there's a commented
CPU block (and a CUDA 11.8 one) in the file if you need them. If you'd rather use
pip:

```bash
pip install numpy matplotlib imageio torch torch_geometric
```

## Running

Train:

```bash
python main.py
```

This writes a timestamped folder under `data/`, e.g.
`data/23-06-2026-14-02-10/`, containing `loss_plot.csv` and `best_model.pt`
(the best epoch's weights plus the config needed to reproduce the rollout).

Replay the best model to generate visualisations:

```bash
python replay.py
```

Set `run_dir` at the bottom of `replay.py` to the run you want. It re-rolls the
saved controller and writes a `results/` subfolder with `best_devo.gif`, the
per-frame PNGs, node-position and edge-area CSVs, the loss curve, and the
strain-energy / volume / cost-per-step plots.

## Knobs worth knowing

All of these live near the top of `main.py`:

- `model_name`: `"gcn"`, `"gat"`, or `"sage"`. For GAT, `hidden_dim` must be
  divisible by the number of heads.
- `num_devo_steps`: how many growth steps per rollout. Longer rollouts allow
  more change but drift more.
- `node_delta_scale` / `area_delta_scale`: the per-step caps on how far a node
  can move and how much a member area can change. These matter a lot: too large
  and the geometry destabilises, too small and nothing happens. Node coordinates
  live on a ~0–100 scale and areas on a ~1 scale, so they're tuned separately.
- `learning_rate`, `grad_clip`, `weight_decay`: standard Adam settings.

## A couple of sample outputs

| Training loss                         | Per-step metrics                          |
| ------------------------------------- | ----------------------------------------- |
| ![loss](assets/loss_curve.jpg)        | ![metrics](assets/devo_metrics.jpg)       |

![node trajectories](assets/node_trajectories.jpg)

## Acknowledgements

The truss / developmental-environment modelling started from concepts in the
[RIED project](https://gitlab.com/riedproject). This repo reimplements the
controller in PyTorch Geometric, makes the physics differentiable so it can be
trained by gradient descent, and adds the logging and visualisation around it.

Built with [PyTorch](https://pytorch.org/) and
[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/).
