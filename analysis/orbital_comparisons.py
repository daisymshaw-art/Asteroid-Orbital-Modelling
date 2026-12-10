'''Generates the orbiatl comparison plots for the reserved asteroid using keplerian, Leapfrog, RK4 and RF trajectories.

Plots are saved in the results/ orbital_comparisons folder.
'''

import joblib
from pathlib import Path
import pandas as pd

import numpy as np
from matplotlib import pyplot as plt

import config
from numerical_methods import leapfrog, rk4


def plot_orbital_comparisons(t, trajectories, period, asteroid_id,
                             output_dir="results/orbital_comparisons"):
    """Plots Kepler, leapfrog and RK4 states"""

    #Creates the output folder and detimines the time range for plotting
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t = np.asarray(t, dtype=float)
    duration = t[-1] - t[0]
    first_end = min(t[0] + period, t[-1])
    first_title = f"One orbital period ({period:.2f} days)"
    if period > duration:
        first_title = f"First {duration:g} days of a {period:.2f}-day orbit"


#plot markers to differentiate between models
    styles = {
        "Kepler": dict(color="grey", linewidth=1.7),
        "Leapfrog": dict(color="green", linestyle="none", marker="x",
                         markersize=5, markerfacecolor="none"),
        "RK4": dict(color="red", linestyle="none", marker="x", markersize=5),
        "Random forest": dict(color="brown", linestyle="--", linewidth=1.5),
    }

    def plot_method(ax, horizontal, vertical, method):
        #staggers the symbols so close trajectories are all visible
        spacing = max(1, len(horizontal) // 25)
        start = spacing // 2 if method == "RK4" else 0
        ax.plot(horizontal, vertical, label=method, markevery=(start, spacing), **styles[method])

    def finish(fig, axes, title, filename):
        fig.suptitle(title, fontsize=15)
        for ax in axes:
            ax.grid(alpha=0.22)
            ax.set_axisbelow(True)
        axes[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fig.savefig(output_dir / filename, dpi=160)
        fig.savefig((output_dir / filename).with_suffix(".svg"), bbox_inches="tight")

    #ends the first plot at exactly one period
    for end, title, filename in [
        (first_end, first_title, "01_one_period_xy.png"),
        (t[-1], f"Full trajectory ({duration:g} days)", "02_full_xy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.8, 6.6))
        before_end = t < end
        for method, u in trajectories.items():
            x = np.append(u[0, before_end], np.interp(end, t, u[0]))
            y = np.append(u[1, before_end], np.interp(end, t, u[1]))
            plot_method(ax, x, y, method)
        x_ref, y_ref = trajectories["Kepler"][:2]
        ax.scatter(0, 0, marker="*", s=105, color="darkorange", label="Sun")
        ax.scatter(x_ref[0], y_ref[0], marker="s", facecolors="none", edgecolors="black",
                   s=90, label="Start", zorder=4)
        ax.scatter(np.interp(end, t, x_ref), np.interp(end, t, y_ref), marker="+",
                   color="black", s=80, label="End (Kepler)", zorder=5)
        ax.set(xlabel="x (au)", ylabel="y (au)", aspect="equal")
        finish(fig, [ax], title, filename)

    #each of the components has its own axis
    #all models use the same timestamps
    for rows, labels, title, filename in [
        ((0, 1), ("x (au)", "y (au)"), "Position components", "03_position_components.png"),
        ((2, 3), ("vx (au/day)", "vy (au/day)"), "Velocity components", "04_velocity_components.png"),
    ]:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6.4))
        for ax, row, label in zip(axes, rows, labels):
            for method, u in trajectories.items():
                plot_method(ax, t, u[row], method)
            ax.set_ylabel(label)
        axes[-1].set_xlabel("Elapsed time (days)")
        finish(fig, axes, title, filename)

    for row, label, title, filename in [
        (0, "Distance (au)", "Distance from the Sun", "05_heliocentric_distance.png"),
        (2, "Speed (au/day)", "Orbital speed", "06_orbital_speed.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for method, u in trajectories.items():
            magnitude = np.hypot(u[row], u[row + 1])
            plot_method(ax, t, magnitude, method)
        ax.set(xlabel="Elapsed time (days)", ylabel=label)
        finish(fig, [ax], title, filename)


def main():

    '''Loads the comparison asteroid, generate trajectories and produces comparison plots.'''
    data =  pd.read_csv("datasets/comparison_data.csv")
    t = data["t"].to_numpy()
    dt = t[1] - t[0]

    u0 = data[["x0", "y0", "vx0", "vy0"]].iloc[0].to_numpy(dtype=float)
    trajectories = {
        "Kepler": data[["x", "y", "vx", "vy"]].to_numpy().T,
        "Leapfrog": leapfrog.compute_trajectory(u0, dt, t),
        "RK4": rk4.compute_trajectory(u0, dt, t),
    }

    model = joblib.load("random_forest_model.joblib")
    features = data[["x0", "y0", "vx0", "vy0", "t"]]
    trajectories["Random forest"] = model.predict(features).T

    dx, dy = trajectories["Random forest"][:2, 1:] - trajectories["Kepler"][:2, 1:]
    rmse_km = np.sqrt(np.mean(dx**2 + dy**2)) * config.au / 1000
    print(f"Random forest position RMSE: {rmse_km:,.2f} km")

    a = data["a"].iloc[0]
    period = 2 * np.pi * np.sqrt(a**3 / config.GM_sun)
    plot_orbital_comparisons(t, trajectories, period, data["asteroid_id"].iloc[0])
    print("Saved six orbital_comparisons")
    plt.show()


if __name__ == "__main__":
    main()
