import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import config

# in code libraries
from numerical_methods import rk4
from analysis import energy_conservation as ec

def orbital_period_calc(comparison_data):
    '''
    Calculates the orbital period of a given asteroid

    Parameters: comparison_data
        comparison_data: the dataset containing the trajectory of the asteroid used for comparison
        
    Returns: orbital_period
        orbital_period: the orbital period of the asteroid (days)
    '''
    # extract semi major axis
    a = comparison_data["a"].to_numpy()

    orbital_period = 2 * np.pi * (np.sqrt(a**3 / config.GM_sun))

    return orbital_period

def main():
    # PLACEHOLDER??? WOULD REPLACE WITH STANDARD PLOTS LATER FROM FINAL_PLOTS.PY
    # BELOW IS EXAMPLES OF COMPARING RK4 TO COMPARISON ASTEROID FOR ONE ORBIT OR THE FULL 550 SAMPLING PERIOD
    # LATER WOULD GENERATE ALL THE PLOTS COMPARING ALL OF THE METHODS


    # loading the comparison data for the main comparisons
    # load comparison data file
    comparison_data = pd.read_csv("datasets/comparison_data.csv")

    # get timestamps for mask
    timestamps = comparison_data["t"].to_numpy()

    # get orbital period
    orbital_period = orbital_period_calc(comparison_data)
    orbit_mask = timestamps <= orbital_period

    print(f"Orbital Period: {orbital_period} days")

    # get position data for plotting
    x_comparison = comparison_data["x"].to_numpy()
    y_comparison = comparison_data["y"].to_numpy()

    # run rk4 and extract positions for plot
    rk4_trajectory = rk4.rk4_main()
    x_rk4 = rk4_trajectory[0, :]
    y_rk4 = rk4_trajectory[1, :]

    # plot rk4 vs comparison (control) (550 days)
    plt.figure(figsize=(8,8))
    plt.plot(x_rk4, y_rk4, label="RK4 Asteroid Trajectory", color="blue", zorder=1)
    plt.plot(x_comparison, y_comparison, label="Keplerian Asteroid Trajectory", linestyle="--", color="red", zorder=2)
    plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=3)
    plt.xlabel("x (AU)")
    plt.ylabel("y (AU)")
    plt.title("Comparing RK4 Integration to Keplerian Data Over the Full 550 Day Sampling Period")
    plt.axis("equal")
    plt.grid()
    plt.legend(loc="upper right")
    plt.show()

    # plot rk4 vs comparison (control) (one orbit)
    plt.figure(figsize=(8,8))
    plt.plot(x_rk4[orbit_mask], y_rk4[orbit_mask], label="RK4 Asteroid Trajectory", color="blue", zorder=1)
    plt.plot(x_comparison[orbit_mask], y_comparison[orbit_mask], label="Keplerian Asteroid Trajectory", linestyle="--", color="red", zorder=2)
    plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=3)
    plt.xlabel("x (AU)")
    plt.ylabel("y (AU)")
    plt.title("Comparing RK4 Integration to Keplerian Data Over One Full Orbit")
    plt.axis("equal")
    plt.grid()
    plt.legend(loc="upper right")
    plt.show()


if __name__ == "__main__":
        main()
    