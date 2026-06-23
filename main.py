import random
import numpy as np
import torch
from time import time

from src.utils import make_run_dir
from src.trusses import get_problem
from src.trainer import Trainer


def main():
    # --- Truss problem (defined in src/trusses.py)
    # Available options:
    #   "warren_9node"       — 9-node Warren bridge, single 17 kN mid-span point load (baseline)
    #   "pratt_8node"        — 8-node Pratt bridge, same supports/load as Warren (A/B vs Warren)
    #   "warren_distributed" — Warren geometry, 5 kN at each top-chord node (deck dead-load)
    #   "cantilever_tip"     — 6-node cantilever, fully pinned at wall, 17 kN downward at tip
    problem_name = "warren_9node"


    # --- Model / GNN parameters
    model_name = "gcn"        # backbone: "gcn", "gat", or "sage"
    hidden_dim = 500          # hidden width of the GNN; must be divisible by `heads` for GAT
    num_layers = 2            # number of message-passing layers (GCN/SAGE only)
    dropout_rate = 0.1        # dropout applied inside the GNN; 0 disables it

    # --- Training parameters
    num_epochs = 500          # gradient-descent epochs over the developmental rollout
    learning_rate = 1e-3      # Adam LR; lower if loss oscillates after raising delta scales
    weight_decay = 0.0        # L2 regularization on GNN weights
    grad_clip = 1.0           # max grad norm; set to None or 0 to disable
    num_devo_steps = 10       # developmental steps per epoch (longer rollout = more drift)

    # --- Developmental update magnitudes (per devo step, after tanh in [-1,1])
    # Max coord displacement per step = node_delta_scale; max cs_area change
    # per step = area_delta_scale. Bigger -> more visible changes per frame
    # and stronger gradients, but risk of unstable/exploding geometry.
    node_delta_scale = 0.8    # node-coord scale (truss spans ~0–100, so 1.0 is ~1% per step)
    area_delta_scale = 0.5    # cs_area scale (seed area=1.0, so 0.1 is ~10% per step)

    random_seed = 2           # reproducibility seed for python/numpy/torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(f"Random seed: {random_seed}")

    model_config = {
        "model": model_name, "hidden": hidden_dim,
        "layers": num_layers, "heads": 4, "dropout": dropout_rate,
    }

    seedling, environment = get_problem(problem_name, device=device)
    run_dir = make_run_dir()
    start_time = time()

    trainer = Trainer(
        seedling=seedling,
        environment=environment,
        model_config=model_config,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        run_dir=run_dir,
        verbose=True,
        print_every=1,
        num_devo_steps=num_devo_steps,
        node_delta_scale=node_delta_scale,
        area_delta_scale=area_delta_scale,
        device=device,
        problem_name=problem_name,
    )

    trainer.fit()
    print(f"Finished in {round((time() - start_time) / 60.0, 3)} minutes")


if __name__ == "__main__":
    main()
