import numpy as np

from src.organism import MaterialProperties
from src.environment import Environment


def _validate(seedling, env):
    """Sanity-check a problem against the environment's solve rules.

    Why: Environment.update_physical_state builds a square [2N, 2N] system
    where unknowns are E member-tension coefficients + R reaction entries.
    A mismatch silently triggers the singular-matrix penalty branch instead
    of failing loudly, which makes new trusses very hard to debug.
    """
    nodes = np.asarray(seedling["nodes"])
    edges = np.asarray(seedling["edges"])
    cs_areas = np.asarray(seedling["cs_areas"])
    nc = np.asarray(seedling["node_constraints"])

    N, E = nodes.shape[0], edges.shape[0]

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(f"nodes must be [N, 2], got {nodes.shape}")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"edges must be [E, 2], got {edges.shape}")
    if cs_areas.shape != (E,):
        raise ValueError(f"cs_areas must be [E={E}], got {cs_areas.shape}")
    if edges.size and (edges.min() < 0 or edges.max() >= N):
        raise ValueError(
            f"edge endpoints must lie in [0, {N}), got [{edges.min()}, {edges.max()}]"
        )
    if nc.size and (nc.min() < 0 or nc.max() >= N):
        raise ValueError(f"node_constraints must lie in [0, {N})")

    reactions = env.reactions.detach().cpu().numpy()
    loads = env.loads.detach().cpu().numpy()
    if reactions.shape != (N, 2):
        raise ValueError(f"reactions must be [N={N}, 2], got {reactions.shape}")
    if loads.shape != (N, 2):
        raise ValueError(f"loads must be [N={N}, 2], got {loads.shape}")

    R = int((reactions != 0).sum())
    if 2 * N != E + R:
        raise ValueError(
            f"Truss is not statically determinate: 2N={2*N} but E+R={E + R} "
            f"(N={N} nodes, E={E} edges, R={R} constrained DOFs). "
            f"Need E + R = 2N for the equilibrium solve to be square."
        )


# -- Warren 9-node bridge: original baseline ----------------------------------
def warren_9node(device="cpu"):
    """9-node Warren bridge, 100 units wide, single point load at mid-span."""
    nodes = np.array([[0.0, 0.0],
                      [12.5, 21.650635],
                      [25.0, 0.0],
                      [37.5, 21.650635],
                      [50.0, 0.0],
                      [62.5, 21.650635],
                      [75.0, 0.0],
                      [87.5, 21.650635],
                      [100.0, 0.0]])

    edges = np.array([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [2, 4], [3, 4],
                      [3, 5], [4, 5], [4, 6], [5, 6], [5, 7], [6, 7],
                      [6, 8], [7, 8]])

    cs_areas = np.full((edges.shape[0],), 1.0)
    node_constraints = np.array([0, 2, 4, 6, 8])

    seedling = {
        "nodes": nodes, "edges": edges, "cs_areas": cs_areas,
        "materials": MaterialProperties(),
        "node_constraints": node_constraints,
    }

    reactions = np.array([[1, 1], [0, 0], [0, 0], [0, 0], [0, 0],
                          [0, 0], [0, 0], [0, 0], [0, 1]])
    loads = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, -17000],
                      [0, 0], [0, 0], [0, 0], [0, 0]])
    env = Environment(reactions=reactions, loads=loads, device=device)
    return seedling, env


# -- Pratt 8-node bridge: same supports, different topology -------------------
def pratt_8node(device="cpu"):
    """8-node Pratt bridge: 4 panels, parallel chords with verticals + Pratt diagonals.

    Lets you A/B Warren vs Pratt under the same pin-roller supports and
    mid-span point load.
    """
    h = 21.650635
    nodes = np.array([[0.0, 0.0],     # 0  bottom
                      [25.0, 0.0],    # 1  bottom
                      [50.0, 0.0],    # 2  bottom (mid-span)
                      [75.0, 0.0],    # 3  bottom
                      [100.0, 0.0],   # 4  bottom
                      [25.0, h],      # 5  top
                      [50.0, h],      # 6  top
                      [75.0, h]])     # 7  top

    edges = np.array([
        # bottom chord
        [0, 1], [1, 2], [2, 3], [3, 4],
        # top chord
        [5, 6], [6, 7],
        # inclined end posts
        [0, 5], [4, 7],
        # verticals
        [1, 5], [2, 6], [3, 7],
        # Pratt interior diagonals (top-outer to bottom-center)
        [5, 2], [7, 2],
    ])

    cs_areas = np.full((edges.shape[0],), 1.0)
    node_constraints = np.array([0, 1, 2, 3, 4])  # freeze bottom chord

    seedling = {
        "nodes": nodes, "edges": edges, "cs_areas": cs_areas,
        "materials": MaterialProperties(),
        "node_constraints": node_constraints,
    }

    reactions = np.zeros((nodes.shape[0], 2), dtype=int)
    reactions[0] = [1, 1]   # pin at left
    reactions[4] = [0, 1]   # roller at right
    loads = np.zeros((nodes.shape[0], 2))
    loads[2] = [0, -17000]  # mid-span point load
    env = Environment(reactions=reactions, loads=loads, device=device)
    return seedling, env


# -- Warren 9-node with distributed top-chord load ----------------------------
def warren_distributed(device="cpu"):
    """Same Warren 9-node geometry, but load distributed across the top chord.

    Mimics gravity / dead-load over the deck rather than a single point load.
    Total downward force = 4 * 5000 = 20 kN.
    """
    seedling, _ = warren_9node(device=device)

    reactions = np.array([[1, 1], [0, 0], [0, 0], [0, 0], [0, 0],
                          [0, 0], [0, 0], [0, 0], [0, 1]])
    loads = np.zeros((9, 2))
    for top_node in (1, 3, 5, 7):
        loads[top_node] = [0, -5000]
    env = Environment(reactions=reactions, loads=loads, device=device)
    return seedling, env


# -- Horizontal cantilever fully pinned at the wall, tip load -----------------
def cantilever_tip(device="cpu"):
    """6-node, 2-panel horizontal cantilever; both wall nodes pinned, tip downward load.

    Different boundary regime from the bridges: all reactions on the left,
    free in tension/compression along the full span.
    """
    L, h = 40.0, 30.0
    nodes = np.array([[0.0, 0.0],   # 0  wall bottom
                      [0.0, h],     # 1  wall top
                      [L, h],       # 2  mid top
                      [L, 0.0],     # 3  mid bottom
                      [2 * L, h],   # 4  tip top
                      [2 * L, 0.0]])  # 5  tip bottom

    edges = np.array([
        # bottom chord
        [0, 3], [3, 5],
        # top chord
        [1, 2], [2, 4],
        # interior verticals (no wall vertical: supports already constrain it)
        [2, 3], [4, 5],
        # diagonals (one per panel)
        [1, 3], [2, 5],
    ])

    cs_areas = np.full((edges.shape[0],), 1.0)
    node_constraints = np.array([0, 1])  # wall nodes can't be moved by the GNN

    seedling = {
        "nodes": nodes, "edges": edges, "cs_areas": cs_areas,
        "materials": MaterialProperties(),
        "node_constraints": node_constraints,
    }

    reactions = np.zeros((nodes.shape[0], 2), dtype=int)
    reactions[0] = [1, 1]   # pinned wall bottom
    reactions[1] = [1, 1]   # pinned wall top
    loads = np.zeros((nodes.shape[0], 2))
    loads[5] = [0, -17000]  # tip downward
    env = Environment(reactions=reactions, loads=loads, device=device)
    return seedling, env


PROBLEMS = {
    "warren_9node": warren_9node,
    "pratt_8node": pratt_8node,
    "warren_distributed": warren_distributed,
    "cantilever_tip": cantilever_tip,
}


def get_problem(name, device="cpu"):
    """Look up a registered truss problem by name and build (seedling, environment).

    Runs `_validate` so misconfigured trusses fail with a clear message
    instead of silently producing a singular system inside Environment.
    """
    if name not in PROBLEMS:
        raise KeyError(f"Unknown truss problem '{name}'. Available: {sorted(PROBLEMS)}")
    seedling, env = PROBLEMS[name](device=device)
    _validate(seedling, env)
    return seedling, env
