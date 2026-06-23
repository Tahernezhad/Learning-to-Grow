import numpy as np
import torch
from torch_geometric.data import Data
from dataclasses import dataclass, field
from typing import Any, List

from .utils import Normalizer

# Defaults if the caller doesn't pass scales to Organism. tanh outputs span
# [-1, 1], so the max per-step coord change is ±NODE_DELTA_SCALE and the max
# per-step area change is ±AREA_DELTA_SCALE. Node coords live on a much
# larger scale (~0–100) than cs_areas (~1), so they need separate caps.
DEFAULT_NODE_DELTA_SCALE = 1.0
DEFAULT_AREA_DELTA_SCALE = 0.1
MIN_AREA = 0.01


@dataclass
class Fitness:
    score: Any = None  # torch.Tensor (scalar)
    initial_components: List[Any] = field(default_factory=list)  # list of scalar tensors
    components: List[Any] = field(default_factory=list)


@dataclass
class MaterialProperties:
    name: str = "Steel"
    young_mods: np.ndarray = field(default_factory=lambda: np.full((15,), 7e10))
    densities: np.ndarray = field(default_factory=lambda: np.full((15,), 7872))
    poisson_ratios: np.ndarray = field(default_factory=lambda: np.full((15,), 0.3))


@dataclass
class PhysicalState:
    forces: Any = None
    stresses: Any = None
    volumes: Any = None
    strains: Any = None
    strain_energies: Any = None


class Organism:
    """
    Truss organism with tensor-valued state. Per-devo-step updates use
    out-of-place tensor ops so the autograd graph from GNN outputs ->
    nodes/cs_areas -> physics -> loss stays intact.
    """

    def __init__(
        self,
        seedling,
        dtype=torch.float32,
        device="cpu",
        node_delta_scale: float = DEFAULT_NODE_DELTA_SCALE,
        area_delta_scale: float = DEFAULT_AREA_DELTA_SCALE,
    ):
        self.dtype = dtype
        self.device = torch.device(device)
        self.devo_step = 0
        self.node_delta_scale = float(node_delta_scale)
        self.area_delta_scale = float(area_delta_scale)

        nodes_np = np.asarray(seedling["nodes"], dtype=np.float32)
        cs_np = np.asarray(seedling["cs_areas"], dtype=np.float32)
        edges_np = np.asarray(seedling["edges"], dtype=np.int64)
        node_constraints = np.asarray(seedling["node_constraints"], dtype=np.int64)

        self.nodes = torch.from_numpy(nodes_np).to(dtype=dtype, device=self.device)
        self.cs_areas = torch.from_numpy(cs_np).to(dtype=dtype, device=self.device)
        self.edges = torch.from_numpy(edges_np).to(device=self.device)
        self.material = seedling["materials"]
        self.physical_state = PhysicalState()

        # Mask that zeroes coord deltas at constrained nodes.
        N = self.nodes.shape[0]
        mask = torch.ones((N, 2), dtype=dtype, device=self.device)
        mask[node_constraints, :] = 0.0
        self._constraint_mask = mask

        # Topology is constant: cache the undirected edge_index.
        edge_index = self.edges.t().contiguous()
        self._edge_index_undirected = torch.cat([edge_index, edge_index.flip(0)], dim=1)

        self.normalizer_node = Normalizer(2, dtype=dtype, device=self.device)
        self.normalizer_edge = Normalizer(2, dtype=dtype, device=self.device)

    def sense_environment(self, environment):
        self.physical_state = environment.update_physical_state(
            self.nodes, self.edges, self.cs_areas, self.physical_state, self.material
        )

    def get_graph_data(self) -> Data:
        """
        Build the PyG Data object for the current state. Inputs to the
        normalizer are detached for running-stat updates, but the tensors
        passed to the GNN preserve grad history.
        """
        N_feat = self.nodes  # [N, 2]

        E_feat = torch.stack(
            [self.physical_state.strain_energies, self.physical_state.volumes],
            dim=1,
        )  # [E, 2]

        self.normalizer_node.observe(N_feat)
        self.normalizer_edge.observe(E_feat)

        x = self.normalizer_node.normalize(N_feat)
        edge_attr = self.normalizer_edge.normalize(E_feat)
        edge_attr_undirected = torch.cat([edge_attr, edge_attr], dim=0)

        return Data(
            x=x,
            edge_index=self._edge_index_undirected,
            edge_attr=edge_attr_undirected,
        )

    def update_with_cell_outputs(self, e_out, n_out, devo_step):
        """
        e_out: [E] tensor (undirected, averaged from both directions).
        n_out: [N, 2] tensor.
        """
        self.devo_step = devo_step
        coord_deltas = n_out * self.node_delta_scale * self._constraint_mask
        self.nodes = self.nodes + coord_deltas
        area_deltas = e_out * self.area_delta_scale
        self.cs_areas = torch.clamp(self.cs_areas + area_deltas, min=MIN_AREA)

    def get_fitness(self, initial_components=None) -> Fitness:
        total_strain_energy = self.physical_state.strain_energies.sum()
        total_volume = self.physical_state.volumes.sum()

        if initial_components is None:
            # Detach so the *denominator* for later steps is a constant.
            initial_components = [total_strain_energy.detach(), total_volume.detach()]

        se_norm = total_strain_energy / (initial_components[0] + 1e-8)
        vol_norm = total_volume / (initial_components[1] + 1e-8)

        score = se_norm + vol_norm
        return Fitness(
            score=score,
            initial_components=initial_components,
            components=[total_strain_energy, total_volume],
        )
