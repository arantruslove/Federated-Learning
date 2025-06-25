import matplotlib.pyplot as plt
import numpy as np


def plot_accuracies(
    accuracies, legends, xlabel, ylabel, bbox_to_anchor=None, ylim=None
):
    """
    Plot validation accuracy vs communication rounds for federated learning scenarios.

    Args:
        accuracies (list of list of float): Each sublist contains accuracy values for a method.
        legends (list of str): Labels for each accuracy curve.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        bbox_to_anchor (tuple, optional): Anchor point for the legend box. Defaults to None.
        ylim (tuple, optional): y-axis limits (min, max). Defaults to None.

    Returns:
        None
    """
    plt.figure(figsize=(10, 6), dpi=400)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "Times New Roman"

    x = np.arange(1, len(accuracies[0]) + 1)

    # Plot IID data with solid line and circle markers
    plt.plot(
        x,
        accuracies[0],
        label=legends[0],
        marker="o",
        markersize=6,
        linestyle="-",
        linewidth=2,
        color="#1f77b4",
    )

    # Plot Non-IID FedAvg with dashed line and square markers
    plt.plot(
        x,
        accuracies[1],
        label=legends[1],
        marker="s",
        markersize=6,
        linestyle="--",
        linewidth=2,
        color="#2ca02c",
    )

    # Plot FedProx with dashed line and triangle markers
    plt.plot(
        x,
        accuracies[2],
        label=legends[2],
        marker="^",
        markersize=6,
        linestyle="--",
        linewidth=2,
        color="#d62728",
    )

    # Axis labels and grid
    plt.xlabel(xlabel, fontsize=24)
    plt.ylabel(ylabel, fontsize=24)
    plt.grid(True, linestyle="--", alpha=0.6)

    # Legend styling
    plt.legend(frameon=True, shadow=True, fontsize=18, bbox_to_anchor=bbox_to_anchor)

    # X-axis ticks configuration
    xticks = np.arange(0, len(accuracies[0]) + 1, 5)
    xticks = np.insert(xticks, 0, 1)
    plt.xticks(xticks, fontsize=20)
    plt.xlim(1, len(accuracies[0]))

    # Y-axis configuration
    plt.yticks(fontsize=20)
    plt.ylim(ylim)

    plt.tight_layout()
    plt.show()
