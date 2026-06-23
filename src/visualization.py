import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


INACTIVE_AREA_THRESHOLD = 1e-2
INACTIVE_COLOR = "#cfcfcf"


def plot_truss(ax, nodes, edges, cs_areas, title="",
               strain_energies=None, loads=None, reactions=None,
               node_constraints=None,
               area_vmax=None, se_vmin=None, se_vmax=None,
               fig=None, log_scale=True):
    """Plot a truss with strain-energy coloring, support markers, and load arrows."""
    use_se_color = strain_energies is not None
    norm = cmap = None
    se_safe = None
    if use_se_color:
        se = np.asarray(strain_energies, dtype=float)
        if log_scale:
            floor = max(se_vmin if se_vmin is not None else 1e-9, 1e-12)
            se_safe = np.clip(se, floor, None)
            vmin = floor
            vmax = se_vmax if se_vmax is not None else float(se_safe.max())
            if not np.isfinite(vmax) or vmax <= vmin:
                vmax = vmin * 10.0
            norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
        else:
            se_safe = se.copy()
            vmin = se_vmin if se_vmin is not None else float(se.min())
            vmax = se_vmax if se_vmax is not None else float(se.max())
            if not np.isfinite(vmax) or vmax <= vmin:
                vmax = vmin + 1.0
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap("coolwarm")

    area_max = float(area_vmax) if area_vmax is not None else max(float(np.max(cs_areas)), 1e-3)
    for i, (n1, n2) in enumerate(edges):
        is_inactive = cs_areas[i] < INACTIVE_AREA_THRESHOLD
        if is_inactive:
            color, alpha, lw = INACTIVE_COLOR, 0.45, 0.6
        else:
            lw = max((cs_areas[i] / area_max) * 6.0, 0.4)
            alpha = 0.95
            color = cmap(norm(se_safe[i])) if use_se_color else "steelblue"
        ax.plot([nodes[n1, 0], nodes[n2, 0]],
                [nodes[n1, 1], nodes[n2, 1]],
                lw=lw, color=color, alpha=alpha,
                solid_capstyle="round", zorder=1)

    span_x = float(np.ptp(nodes[:, 0])) if nodes.shape[0] > 1 else 1.0
    span_y = float(np.ptp(nodes[:, 1])) if nodes.shape[0] > 1 else 1.0
    span = max(span_x, span_y, 1.0)

    pin_idx, roller_idx, free_idx = [], [], list(range(nodes.shape[0]))
    if reactions is not None:
        r = np.asarray(reactions)
        pin_idx = [i for i in range(nodes.shape[0]) if r[i, 0] == 1 and r[i, 1] == 1]
        roller_idx = [i for i in range(nodes.shape[0])
                      if (r[i, 0] == 1) ^ (r[i, 1] == 1)]
        free_idx = [i for i in range(nodes.shape[0])
                    if i not in pin_idx and i not in roller_idx]

    constrained_set = set(int(x) for x in node_constraints) if node_constraints is not None else set()
    moving_idx = [i for i in free_idx if i not in constrained_set]
    fixed_idx = [i for i in free_idx if i in constrained_set]

    if moving_idx:
        ax.scatter(nodes[moving_idx, 0], nodes[moving_idx, 1],
                   color="crimson", s=45, zorder=5,
                   edgecolor="black", linewidths=0.6)
    if fixed_idx:
        ax.scatter(nodes[fixed_idx, 0], nodes[fixed_idx, 1],
                   color="#999999", s=45, zorder=5,
                   edgecolor="black", linewidths=0.6)

    if pin_idx:
        ax.scatter(nodes[pin_idx, 0], nodes[pin_idx, 1],
                   color="#555555", marker="s", s=110, zorder=6)
    if roller_idx:
        ax.scatter(nodes[roller_idx, 0], nodes[roller_idx, 1],
                   color="#555555", marker="^", s=140, zorder=6)

    arrow_len = span * 0.06
    if loads is not None:
        l = np.asarray(loads, dtype=float)
        max_load = float(np.linalg.norm(l, axis=1).max()) if l.size else 0.0
        if max_load > 0:
            for i in range(l.shape[0]):
                fx, fy = l[i]
                mag = float(np.hypot(fx, fy))
                if mag < 1e-6:
                    continue
                ux, uy = (fx / mag) * arrow_len, (fy / mag) * arrow_len
                head_x, head_y = nodes[i, 0] + ux, nodes[i, 1] + uy
                ax.annotate(
                    "", xy=(head_x, head_y),
                    xytext=(nodes[i, 0], nodes[i, 1]),
                    arrowprops=dict(arrowstyle="-|>", color="darkgreen",
                                    lw=2.0, mutation_scale=18),
                    zorder=7,
                )
                ax.text(head_x, head_y - span * 0.02,
                        f"{int(round(mag))} N",
                        color="darkgreen", fontsize=8, ha="center", va="top",
                        zorder=7)

    ax.set_aspect("equal", "box")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)

    pad = span * 0.06
    ax.set_xlim(nodes[:, 0].min() - pad, nodes[:, 0].max() + pad)
    ax.set_ylim(nodes[:, 1].min() - arrow_len - pad * 1.5,
                nodes[:, 1].max() + pad)

    if use_se_color and fig is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03)
        scale_label = "log scale" if log_scale else "linear scale"
        cbar.set_label(f"Member Strain Energy ({scale_label})")


def plot_edge_evolution(area_hist, save_path):
    """Plots the evolution of edge cross-sectional areas over development steps."""
    devo_steps = area_hist.shape[0] - 1
    t_axis = np.arange(devo_steps + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    for e in range(area_hist.shape[1]):
        if np.any(np.diff(area_hist[:, e])):
            ax.plot(t_axis, area_hist[:, e], '-o', lw=1, ms=3, label=f"Edge {e}")

    ax.set_xlabel("Development Step")
    ax.set_ylabel("Cross-sectional Area")
    ax.set_title("Evolution of Changing Member Areas")
    ax.grid(True)
    if ax.has_data():
        ax.legend(ncol=5, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_node_trajectories(node_hist, save_path):
    """Plots the X-Y trajectory of nodes over development steps with direction arrows.

    Start = circle, end = square; per-step arrows trace the direction of motion.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    has_moving = False
    for n in range(node_hist.shape[1]):
        path = node_hist[:, n, :]
        dist = np.linalg.norm(path[0] - path[-1])
        if dist > 1e-4:
            line, = ax.plot(path[:, 0], path[:, 1], '-', lw=1.2, alpha=0.55,
                            label=f"Node {n}", zorder=2)
            color = line.get_color()

            # Arrows along each segment, length = actual displacement.
            xs, ys = path[:-1, 0], path[:-1, 1]
            us, vs = np.diff(path[:, 0]), np.diff(path[:, 1])
            seg_len = np.hypot(us, vs)
            visible = seg_len > 1e-6
            if np.any(visible):
                ax.quiver(xs[visible], ys[visible], us[visible], vs[visible],
                          color=color, angles='xy', scale_units='xy', scale=1,
                          width=0.004, headwidth=4.5, headlength=5.5,
                          alpha=0.9, zorder=3)

            ax.scatter(path[0, 0], path[0, 1], color=color, marker='o',
                       s=35, edgecolor='black', linewidths=0.5, zorder=4)
            ax.scatter(path[-1, 0], path[-1, 1], color=color, marker='s',
                       s=45, edgecolor='black', linewidths=0.6, zorder=5)
            has_moving = True
        else:
            ax.scatter(path[0, 0], path[0, 1], s=10, color='gray', alpha=0.3)

    ax.set_aspect("equal", "box")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title("Node Trajectories During Development  (● start  ■ end)")
    ax.grid(True)
    if has_moving:
        ax.legend(ncol=5, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_performance_metrics(E_hist, V_hist, C_hist, save_path):
    """Plots Strain Energy, Volume, and Combined Fitness over development steps."""
    steps = np.arange(1, len(E_hist) + 1)

    fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    fig.suptitle("Performance During Development", fontsize=16)

    axs[0].plot(steps, E_hist, 'o-')
    axs[0].set_ylabel("Strain Energy")
    axs[0].grid(True)

    axs[1].plot(steps, V_hist, 'o-')
    axs[1].set_ylabel("Volume")
    axs[1].grid(True)

    axs[2].plot(steps, C_hist, 'o-')
    axs[2].set_ylabel("Combined Fitness")
    axs[2].grid(True)
    axs[2].set_xlabel("Development Step")

    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(save_path)
    plt.close(fig)
