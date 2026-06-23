import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import torch

from src.organism import Organism, Fitness
from src.network import NeuralNet
from src.trusses import get_problem
from src.visualization import (
    plot_truss,
    plot_edge_evolution,
    plot_node_trajectories,
    plot_performance_metrics,
)


def _t2np(t):
    return t.detach().cpu().numpy()


@torch.no_grad()
def replay_best_gnn(run_dir: str, devo_steps: int, problem_name: str = None):
    """
    Loads the best-trained GNN from a run and replays its developmental
    process, generating visualizations and data logs.

    If `problem_name` is None, it is read from the checkpoint (newer runs).
    Pre-existing checkpoints without that field fall back to "warren_9node".
    """
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] {ckpt_path} not found. Run main.py first.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_config = ckpt["model_config"]
    net = NeuralNet(model_config=model_config, device=device)
    net.model.load_state_dict(ckpt["state_dict"])
    net.model.eval()

    node_delta_scale = float(ckpt.get("node_delta_scale", 1.0))
    area_delta_scale = float(ckpt.get("area_delta_scale", 0.1))

    if problem_name is None:
        problem_name = ckpt.get("problem_name") or "warren_9node"
    print(f"Replaying problem: {problem_name}")

    results_dir = os.path.join(run_dir, "results")
    frames_dir = os.path.join(results_dir, "best_devo_frames")
    os.makedirs(frames_dir, exist_ok=True)
    print(f"Results will be saved in: {results_dir}")

    seed, env = get_problem(problem_name, device=device)

    org = Organism(
        seedling=seed,
        device=device,
        node_delta_scale=node_delta_scale,
        area_delta_scale=area_delta_scale,
    )
    org.sense_environment(env)

    initial_fitness: Fitness = org.get_fitness()

    n_nodes = org.nodes.shape[0]
    n_edges = org.edges.shape[0]
    node_hist = np.zeros((devo_steps + 1, n_nodes, 2))
    area_hist = np.zeros((devo_steps + 1, n_edges))
    se_hist = np.zeros((devo_steps + 1, n_edges))

    node_hist[0, :, :] = _t2np(org.nodes)
    area_hist[0, :] = _t2np(org.cs_areas)
    se_hist[0, :] = _t2np(org.physical_state.strain_energies)

    E_hist, V_hist, C_hist = [], [], []

    print("Starting developmental replay...")
    for step in range(1, devo_steps + 1):
        e_pred, n_pred = net.model(org.get_graph_data())
        e_pred_undirected = 0.5 * (e_pred[:n_edges] + e_pred[n_edges:])
        org.update_with_cell_outputs(e_pred_undirected, n_pred, step)
        org.sense_environment(env)

        current = org.get_fitness(initial_fitness.components)
        se = float(current.components[0].detach().cpu())
        vol = float(current.components[1].detach().cpu())
        score = float(current.score.detach().cpu())
        E_hist.append(se)
        V_hist.append(vol)
        C_hist.append(score)

        node_hist[step, :, :] = _t2np(org.nodes)
        area_hist[step, :] = _t2np(org.cs_areas)
        se_hist[step, :] = _t2np(org.physical_state.strain_energies)

        print(f"  ... Step {step} complete.")

    edges_np = _t2np(org.edges)
    loads_np = _t2np(env.loads)
    reactions_np = _t2np(env.reactions)
    node_constraints = np.asarray(seed["node_constraints"])

    # Consistent color scales across all frames for a stable GIF.
    area_vmax = max(float(area_hist.max()), 1e-3)
    se_positive = se_hist[se_hist > 0]
    se_vmin = float(se_positive.min()) if se_positive.size else 1e-9
    se_vmax = float(se_hist.max()) if se_hist.size else se_vmin * 10.0

    frame_paths = []
    print("Rendering frames...")
    for step in range(devo_steps + 1):
        if step == 0:
            caption = "Step 0 (Seedling)"
        else:
            caption = (f"Step {step} | E={E_hist[step - 1]:.3e}, "
                       f"V={V_hist[step - 1]:.2f}, Cost={C_hist[step - 1]:.3f}")
        fig, ax = plt.subplots(figsize=(9, 6))
        plot_truss(
            ax, node_hist[step], edges_np, area_hist[step],
            title=caption,
            strain_energies=se_hist[step],
            loads=loads_np,
            reactions=reactions_np,
            node_constraints=node_constraints,
            area_vmax=area_vmax, se_vmin=se_vmin, se_vmax=se_vmax,
            fig=fig, log_scale=True,
        )
        p = os.path.join(frames_dir, f"frame_{step:03d}.png")
        fig.savefig(p, dpi=100, bbox_inches="tight")
        plt.close(fig)
        frame_paths.append(p)

    if frame_paths:
        gif_path = os.path.join(results_dir, "best_devo.gif")
        imageio.mimsave(gif_path, [imageio.imread(p) for p in frame_paths], fps=2, loop=0)
        print(f"Saved developmental GIF -> {gif_path}")

    header_nodes = ["step"] + [f"x{i}" for i in range(n_nodes)] + [f"y{i}" for i in range(n_nodes)]
    with open(os.path.join(results_dir, "node_positions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header_nodes)
        for s in range(devo_steps + 1):
            row = [s] + node_hist[s, :, 0].tolist() + node_hist[s, :, 1].tolist()
            w.writerow(row)

    with open(os.path.join(results_dir, "edge_areas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + [f"edge{e}" for e in range(n_edges)])
        for s in range(devo_steps + 1):
            w.writerow([s] + area_hist[s, :].tolist())
    print("Saved node position and edge area data to CSVs.")

    plot_edge_evolution(area_hist, os.path.join(results_dir, "edge_evolution.jpg"))
    print(f"Saved edge-evolution plot -> {os.path.join(results_dir, 'edge_evolution.jpg')}")

    plot_node_trajectories(node_hist, os.path.join(results_dir, "node_trajectories.jpg"))
    print(f"Saved node-trajectory plot -> {os.path.join(results_dir, 'node_trajectories.jpg')}")

    plot_performance_metrics(E_hist, V_hist, C_hist, os.path.join(results_dir, "gnn_devo_plot.jpg"))
    print(f"Saved performance plot -> {os.path.join(results_dir, 'gnn_devo_plot.jpg')}")


def plot_training_loss(run_dir: str):
    """Plots the training loss curve from loss_plot.csv."""
    csv_path = os.path.join(run_dir, "loss_plot.csv")
    if not os.path.exists(csv_path):
        print(f"[WARN] {csv_path} missing; skipping loss plot.")
        return

    epochs, losses = [], []
    with open(csv_path) as f:
        r = csv.reader(f)
        next(r)
        for ep, ls in r:
            epochs.append(int(ep))
            losses.append(float(ls))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, losses, '-', label="Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Normalized Fitness, log scale)")
    plt.title("Gradient-Descent Training Progress")
    plt.yscale("log")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend()

    out_path = os.path.join(run_dir, "results", "loss_curve.jpg")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"Saved loss curve -> {out_path}")


def main():
    run_dir = "data/15-06-2026-16-06-34"
    devo_steps = 15
    # Set to None to auto-pick from the checkpoint; override with a registered
    # name (see src/trusses.py PROBLEMS) only when replaying older runs.
    problem_name = None

    if not os.path.isdir(run_dir):
        print(f"\n[ERROR] The specified run directory does not exist: '{run_dir}'")
        print("Please make sure you have run the main.py training script first,")
        print("and that the path is correct.\n")
        return

    replay_best_gnn(run_dir, devo_steps, problem_name=problem_name)
    plot_training_loss(run_dir)


if __name__ == "__main__":
    main()
