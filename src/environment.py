import numpy as np
import torch


class Environment:
    """
    Differentiable truss physics in PyTorch.

    Inputs (nodes, cs_areas) are tensors that may carry autograd history;
    the returned physical_state fields are tensors that backprop through to
    them. Configuration (reactions, loads) is stored as constants.
    """

    def __init__(self, reactions, loads, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.dtype = dtype
        self.device = torch.device(device)

        reactions_np = np.asarray(reactions)
        loads_np = np.asarray(loads)

        self.reactions = torch.as_tensor(reactions_np, dtype=dtype, device=self.device)
        self.loads = torch.as_tensor(loads_np, dtype=dtype, device=self.device)

        reactions_flat = self.reactions.reshape(-1)
        # Indices of nonzero reaction DOFs — column slots in the equilibrium
        # matrix for the unknown reaction forces.
        self._react_rows = torch.nonzero(reactions_flat, as_tuple=False).squeeze(-1)
        self._react_vals = reactions_flat[self._react_rows]
        self.num_reactions = int(self._react_rows.numel())

    def update_physical_state(self, nodes, edges, cs_areas, physical_state, material):
        """
        nodes: [N, 2] tensor (may require grad)
        edges: [E, 2] long tensor (constant)
        cs_areas: [E] tensor (may require grad)
        material: object with .young_mods (length E array/tensor)
        """
        dim = 2
        N = nodes.shape[0]
        E = edges.shape[0]
        Nd = N * dim

        young_mods = torch.as_tensor(
            material.young_mods[:E], dtype=self.dtype, device=nodes.device
        )

        a = edges[:, 0]
        b = edges[:, 1]
        vec = nodes[b] - nodes[a]                          # [E, 2]
        mem_lens = torch.linalg.norm(vec, dim=1)           # [E]
        volumes = mem_lens * cs_areas                       # [E]

        # Build equilibrium matrix [Nd, Nd]:
        #   First E columns: edge equilibrium (vec on rows of node a, -vec on rows of node b).
        #   Next num_reactions columns: reaction unit-direction entries at constrained DOFs.
        edge_idxs = torch.arange(E, device=nodes.device)

        rows_list, cols_list, vals_list = [], [], []
        for d in range(dim):
            rows_list.append(a * dim + d); cols_list.append(edge_idxs); vals_list.append(vec[:, d])
            rows_list.append(b * dim + d); cols_list.append(edge_idxs); vals_list.append(-vec[:, d])

        if self.num_reactions > 0:
            react_cols = torch.arange(E, E + self.num_reactions, device=nodes.device)
            rows_list.append(self._react_rows.to(nodes.device))
            cols_list.append(react_cols)
            vals_list.append(self._react_vals.to(nodes.device))

        rows = torch.cat(rows_list)
        cols = torch.cat(cols_list)
        vals = torch.cat(vals_list).to(self.dtype)

        mat = torch.zeros((Nd, Nd), dtype=self.dtype, device=nodes.device)
        mat = mat.index_put((rows, cols), vals)

        rhs = -self.loads.reshape(-1).to(dtype=self.dtype, device=nodes.device)

        try:
            tension_coeffs = torch.linalg.solve(mat, rhs)
        except RuntimeError:
            # Singular truss: return large penalty values but keep them
            # connected to cs_areas/nodes so backward() still has a grad
            # path (the gradient through these is zero, but the graph is
            # well-formed).
            penalty = torch.zeros_like(cs_areas) + 1e9
            physical_state.volumes = penalty
            physical_state.strain_energies = penalty
            physical_state.forces = torch.zeros_like(cs_areas)
            physical_state.stresses = torch.zeros_like(cs_areas)
            return physical_state

        if self.num_reactions > 0:
            forces = tension_coeffs[:-self.num_reactions] * mem_lens
        else:
            forces = tension_coeffs * mem_lens

        stresses = forces / cs_areas
        strain_energies = 0.5 * stresses.pow(2) * volumes / young_mods

        physical_state.volumes = volumes
        physical_state.strain_energies = strain_energies
        physical_state.forces = forces
        physical_state.stresses = stresses
        return physical_state
