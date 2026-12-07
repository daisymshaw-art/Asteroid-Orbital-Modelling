import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import config
import joblib

# in code libraries
from numerical_methods import rk4, leapfrog
from analysis import energy_conservation as ec
from analysis.orbital_comparisons import plot_orbital_comparisons
#from analysis import plot_all_errors as errors

# main

def main():
        '''
        Generates the final comparison plots for the reserved asteroid.
        '''

        # Load comparison asteroid
        data = pd.read_csv("datasets/comparison_data.csv")

        t = data["t"].to_numpy()
        dt = t[1] - t[0]

        u0 = data[["x0", "y0", "vx0", "vy0"]].iloc[0].to_numpy()

        # Load the Random Forest Model
        model = joblib.load("random_forest_model.joblib")
        features = data[["x0", "y0", "vx0", "vy0", "t"]]

        # Generate the trajectories for each method
        trajectories = {
                "Kepler": data[["x", "y", "vx", "vy"]].to_numpy().T,
                "Leapfrog": leapfrog.compute_trajectory(u0, dt, t),
                "RK4": rk4.compute_trajectory(u0, dt, t),
                "Random forest": model.predict(features).T
        }

        # Calcualate orbital period
        a = data["a"].iloc[0]
        period = 2 * np.pi * np.sqrt(a**3 / config.GM_sun)  
        asteroid_id = data["asteroid_id"].iloc[0]

        # Generate comparison plots
        plot_orbital_comparisons(t, trajectories, period, asteroid_id)

        # compare relative energy conservation
        # * unpacks x, y, vx, vy for each method into the function

        ec.energy_comp(
                *trajectories["Kepler"],
                *trajectories["Leapfrog"],
                *trajectories["RK4"],
                *trajectories["Random forest"],
                t
        )

        # compare relative angular momentum conservation
        ec.momentum_comp(
                *trajectories["Kepler"],
                *trajectories["Leapfrog"],
                *trajectories["RK4"],
                *trajectories["Random forest"],
                t
        )

        # error comparison plots
        # DERYN PUT YOUR FINAL ERROR COMPARISON PLOTS HERE
        
        plt.show()

if __name__ == "__main__":
        main()
    