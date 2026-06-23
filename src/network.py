import torch
from .organism import Organism, Fitness
from .gnn_model import GATModel, GCNModel, SAGEModel


class NeuralNet:
    """Thin wrapper around the chosen GNN backbone."""

    def __init__(self, model_config: dict, device: str = "cpu"):
        self.device = torch.device(device)
        self.model_config = model_config

        model_name = model_config.get("model", "gcn").lower()
        hidden = int(model_config.get("hidden", 64))
        layers = int(model_config.get("layers", 3))
        heads = int(model_config.get("heads", 4))
        dropout = float(model_config.get("dropout", 0.1))

        if model_name == "gat":
            self.model = GATModel(hidden_dim=hidden, heads=heads, dropout=dropout)
        elif model_name == "gcn":
            self.model = GCNModel(hidden_dim=hidden, num_layers=layers, dropout=dropout)
        else:
            self.model = SAGEModel(hidden_dim=hidden, num_layers=layers, dropout=dropout)

        self.model.to(self.device)

    def rollout(
        self,
        seedling,
        environment,
        num_devo_steps,
        node_delta_scale: float = 1.0,
        area_delta_scale: float = 0.1,
    ):
        """
        Differentiable developmental rollout.

        `node_delta_scale` / `area_delta_scale` cap the per-step change applied
        to node coords and edge cs_areas respectively (tanh-bounded outputs
        are multiplied by these). Returns (final_fitness, organism). Caller is
        responsible for choosing train() vs eval() mode and managing grad
        context. The returned `final_fitness.score` is the scalar to minimize.
        """
        org = Organism(
            seedling=seedling,
            device=str(self.device),
            node_delta_scale=node_delta_scale,
            area_delta_scale=area_delta_scale,
        )
        org.sense_environment(environment)
        initial_fitness: Fitness = org.get_fitness()

        E = org.edges.shape[0]
        current_fitness = initial_fitness
        for step in range(1, num_devo_steps + 1):
            graph_data = org.get_graph_data()
            e_pred_dir, n_pred = self.model(graph_data)
            # edge_index_undirected = [forward | reverse]; average both
            # directions so the per-edge delta is symmetric in src/dst.
            e_pred = 0.5 * (e_pred_dir[:E] + e_pred_dir[E:])
            org.update_with_cell_outputs(e_pred, n_pred, step)
            org.sense_environment(environment)
            current_fitness = org.get_fitness(initial_fitness.components)

        return current_fitness, org
