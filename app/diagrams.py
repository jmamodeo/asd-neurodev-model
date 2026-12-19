"""Network diagram and release-map histogram for the current Wnt and CCL5 settings."""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from app.data import DEMO_HIDDEN_LAYERS, DEMO_IMAGE_VECTOR_SIZE, DEMO_N_CLASSES, demo_layer_sizes
from asd_model.network_tuning import POISSON_MEAN_SCALE
from asd_model.paper_analysis import CONDITION_COLORS

MAX_DIAGRAM_NODES = 10  # evenly spaced display positions per layer bar
MAX_DIAGRAM_EDGES = 28  # sampled edges drawn between two neighboring layers
LAYER_FACE = "#1F4E79"
LAYER_EDGE = "#17202A"


def plot_network_diagram(
    wnt_delta,
    ccl5_delta,
    image_vector_size=DEMO_IMAGE_VECTOR_SIZE,
    hidden_layer_number=DEMO_HIDDEN_LAYERS,
    n_classes=DEMO_N_CLASSES,
    seed=0,
):
    """Return a diagram of the network for the current Wnt and CCL5 settings (no training involved).

    Each layer is a vertical bar whose height follows the layer's unit count (the Wnt growth rule). A sample of
    connections between neighboring layers is colored by release-map values drawn from
    Poisson(100 * (1 + ccl5_delta)) / 100 with a fixed seed.
    """
    sizes = demo_layer_sizes(wnt_delta, image_vector_size, hidden_layer_number, n_classes)
    names = ["Input", *[f"Hidden {i + 1}" for i in range(hidden_layer_number)], "Output"]
    reference = max(max(sizes), 4 * image_vector_size)
    heights = [max(size / reference, 0.04) * 8.0 for size in sizes]
    rng = np.random.default_rng(seed)
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.6, vmax=1.8)
    cmap = "coolwarm"
    fig = Figure(figsize=(10.4, 4.8), facecolor="#FBFBF9")
    ax = fig.add_axes((0.02, 0.04, 0.88, 0.86))
    ax.set_facecolor("#FBFBF9")
    x_positions = np.arange(len(sizes)) * 2.0
    bar_width = 0.5

    ports = []
    for height, size in zip(heights, sizes):
        n_display = min(size, MAX_DIAGRAM_NODES)
        ys = np.linspace(-height / 2, height / 2, n_display + 2)[1:-1] if n_display > 1 else np.array([0.0])
        ports.append(ys)
    for index in range(len(sizes) - 1):
        n_edges = min(MAX_DIAGRAM_EDGES, len(ports[index]) * len(ports[index + 1]))
        pairs = rng.choice(len(ports[index]) * len(ports[index + 1]), size=n_edges, replace=False)
        gains = rng.poisson(POISSON_MEAN_SCALE * (1 + ccl5_delta), size=n_edges) / POISSON_MEAN_SCALE
        for pair, gain in zip(pairs, gains):
            source, target = divmod(int(pair), len(ports[index + 1]))
            ax.plot(
                [x_positions[index] + bar_width / 2, x_positions[index + 1] - bar_width / 2],
                [ports[index][source], ports[index + 1][target]],
                color=ScalarMappable(norm=norm, cmap=cmap).to_rgba(gain),
                lw=1.05,
                alpha=0.82,
                zorder=1,
            )
    for x, height, size, name in zip(x_positions, heights, sizes, names):
        ax.add_patch(
            FancyBboxPatch(
                (x - bar_width / 2, -height / 2),
                bar_width,
                height,
                boxstyle="round,pad=0,rounding_size=0.1",
                facecolor=LAYER_FACE,
                edgecolor=LAYER_EDGE,
                alpha=0.92,
                zorder=2,
            )
        )
        ax.text(x, height / 2 + 0.28, name, ha="center", va="bottom", fontsize=10, fontweight="bold", color="#17202A")
        ax.text(x, -height / 2 - 0.28, f"{size} units", ha="center", va="top", fontsize=9, color="#3D4A57")
    ax.set_xlim(x_positions[0] - 1, x_positions[-1] + 1)
    ax.set_ylim(-5.4, 5.4)
    ax.axis("off")
    ax.set_title(
        f"Layer width follows Wnt (delta = {wnt_delta:g}); edge color follows the CCL5 release map "
        f"(delta = {ccl5_delta:g})",
        fontsize=10,
        color="#17202A",
        pad=8,
    )
    colorbar_axes = fig.add_axes((0.92, 0.18, 0.015, 0.62))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_axes)
    colorbar.set_label("synaptic gain (release-map value)", fontsize=9)
    return fig


def plot_release_histogram(ccl5_delta, seed=0, n_samples=20_000):
    """Return a histogram of release-map values for ``ccl5_delta`` next to the control distribution.

    Values are Poisson(100 * (1 + delta)) / 100, the formula of ``get_release_maps``.
    """
    rng = np.random.default_rng(seed)
    control = rng.poisson(POISSON_MEAN_SCALE, size=n_samples) / POISSON_MEAN_SCALE
    current = rng.poisson(POISSON_MEAN_SCALE * (1 + ccl5_delta), size=n_samples) / POISSON_MEAN_SCALE
    upper = max(1.5, float(current.max()) + 0.05)
    bins = np.linspace(0.4, upper, 60)
    fig = Figure(figsize=(6.2, 3.3), facecolor="#FBFBF9")
    ax = fig.subplots()
    ax.set_facecolor("#FBFBF9")
    ax.hist(control, bins=bins, color=CONDITION_COLORS["control"], alpha=0.5, label="Control (delta = 0)")
    ax.hist(current, bins=bins, color=CONDITION_COLORS["ccl5"], alpha=0.6, label=f"CCL5 delta = {ccl5_delta:g}")
    ax.axvline(1 + ccl5_delta, color=CONDITION_COLORS["ccl5"], lw=1.2, ls="--")
    ax.set_xlabel("release-map value (multiplies each weight)")
    ax.set_ylabel("number of synapses (of 20,000)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
