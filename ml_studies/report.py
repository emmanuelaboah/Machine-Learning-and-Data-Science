"""Generate study illustrations from the same metrics saved by the CLI."""

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .vision import shift, split_data

INK, MUTED = "#142E44", "#486476"
TEAL, RUST = "#087A74", "#B84724"
GRID = "#DAE6E9"


def digit_figure(metrics):
    """Illustrate one test image and report accuracy for all held-out digits."""
    _, test, _, truth = split_data()
    example = test[truth == 3][:1]
    samples = (shift(example, -1), example, shift(example, 1))
    lookup = metrics.set_index(["view", "model"]).accuracy
    fig = Figure(figsize=(10, 5.1), facecolor="white")
    fig.text(
        0.045,
        0.883,
        "What changes when a digit moves one pixel?",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.045,
        0.808,
        "Accuracy on 450 held-out handwritten digits, with and without training augmentation.",
        size=11,
        color=MUTED,
    )
    colors = LinearSegmentedColormap.from_list("digit", ["#EFF5F6", "#13807B", INK])
    for j, (view, sample) in enumerate(zip(("Left", "Original", "Right"), samples, strict=True)):
        center = 0.37 + j * 0.24
        ax = fig.add_axes((center - 0.083, 0.395, 0.166, 0.325))
        ax.imshow(sample[0], vmin=0, vmax=1, cmap=colors, interpolation="nearest")
        ax.set_axis_off()
        title = {"Left": "1 pixel left", "Original": "Original", "Right": "1 pixel right"}[view]
        fig.text(center, 0.33, title, ha="center", size=11, color=MUTED)
        for i, (model, color) in enumerate(
            (("Original training", RUST), ("Augmented training", TEAL))
        ):
            y = 0.215 - i * 0.112
            if j == 0:
                fig.text(0.045, y, model, va="center", color=color, weight="bold", size=11)
            fig.text(
                center,
                y,
                f"{lookup[view, model]:.1%}",
                ha="center",
                va="center",
                size=16,
                weight="bold",
                color=color,
            )
    return fig


def comparison_figure(tables):
    """Show the metric and comparison specific to each tabular study."""
    fig = Figure(figsize=(10, 8.4), facecolor="white")
    fig.text(0.06, 0.94, "Three ways to check a model", weight="bold", size=19, color=INK)

    def panel(y, title, note):
        fig.text(0.06, y, title, weight="bold", size=13, color=INK)
        fig.text(0.06, y - 0.035, note, size=10.5, color=MUTED)
        ax = fig.add_axes((0.245, y - 0.20, 0.65, 0.132))
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        ax.set_facecolor("white")
        return ax

    audio = tables["audiobooks"]
    ax = panel(
        0.865,
        "01    Purchase probabilities",
        "Compare the mean prediction to the observed repeat-purchase rate.",
    )
    observed = audio.observed_rate.iloc[0]
    values = [*audio.mean_prediction, observed]
    ax.barh([2, 1, 0], values, color=[RUST, TEAL, INK], height=0.60)
    ax.set_yticks([2, 1, 0], ["Before calibration", "After calibration", "Observed"])
    ax.set_xlim(0, 0.40)
    ax.set_xticks([])
    for y, v in enumerate(reversed(values)):
        ax.text(v + 0.007, y, f"{v:.1%}", va="center", color=INK, size=10)

    sales = tables["sales"]
    ax = panel(
        0.595,
        "02    Earnings error",
        f"Mean absolute error on {sales.unseen_rows.iloc[0]} rows with new inputs.",
    )
    ax.barh(range(len(sales)), sales.unseen_mae, color=[MUTED, TEAL, INK, TEAL], height=0.6)
    ax.set_yticks(range(len(sales)), sales.model)
    ax.invert_yaxis()
    ax.set_xticks([])
    for i, value in enumerate(sales.unseen_mae):
        ax.text(value + 600, i, f"{value:,.0f}", va="center", color=INK, size=10)

    clusters = tables["clustering"]
    ax = panel(
        0.325,
        "03    Choosing the number of clusters",
        "Compare geometric separation with agreement against the Iris species labels.",
    )
    for metric, label, color in (
        ("silhouette", "Silhouette", TEAL),
        ("species_ari", "Species ARI", RUST),
    ):
        ax.plot(clusters.k, clusters[metric], marker="o", color=color, linewidth=2, label=label)
    ax.set_xticks(clusters.k)
    ax.set_xlabel("Number of clusters", color=MUTED)
    ax.set_ylim(0.2, 0.7)
    ax.grid(axis="y", color=GRID)
    ax.legend(ncols=2, frameon=False, loc="lower left", fontsize=9)
    return fig
