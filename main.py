import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import config
import joblib
from pathlib import Path # transparency: did use microsoft copilot to learn how to use this!

# in code libraries
from numerical_methods import rk4, leapfrog
from analysis import energy_conservation as ec
from analysis.orbital_comparisons import plot_orbital_comparisons
from data_generation import generate_data

#from analysis import plot_all_errors as errors
from analysis.error_analysis import plot_all_errors

# main

def main():
        '''
        Generates the asteroid data and ML model if it does not alredy exist.
        Produces some machine learning testing plots.
        Calculates the trajectories for the reserved asteroid inital parameters for each model.
        Generates the final comparison plots for the reserved asteroid.
        Generates error plots.
        '''

        print()

        # Generate the asteroid data
        # Create the dataset directory if it doesn't exist
        Path("datasets").mkdir(exist_ok=True)

        # Check if the datasets exist
        required_datasets = ["datasets/synthetic_data.csv",
                             "datasets/training_data.csv",
                             "datasets/testing_data.csv",
                             "datasets/comparison_data.csv"]

        # Generate if missing
        if not all(Path(file).exists() for file in required_datasets):
                print("Generating synthetic data...")
                generate_data.main()

        else:
                print("Datasets already exist.")

        print()


        # ML Model training if it already does not exist
        if not Path("random_forest_model.joblib").exists():
                print("Training Random Forest Model...")
                print("Note: This may take a while. You are waiting for two terminal outputs as an indication that it is finished!")
                from machine_learning import train_model

        else:
                print("Random Forest Model already exists.")

        print()

        # ML Model Testing Plots
        print("Generating ML model testing plots to evaluate the model...")
        print()


        '''Random Forest Testing Main Results'''

        #Loading previouslt calc testing performance metrics
        metrics = pd.read_csv("results/ML_test_results/performance_metrics.csv")

        #Display the overall testng performance 
        print("Random F;orest Testing Performance")
        print("-"*58)
        print(metrics.to_string(index=False))
        print("-"*58)
        print()

        # Displays the actual vs predicted plot made form testing
        actual_vs_predicted = Path("results/ML_test_results/actual_vs_predicted.png")

        if actual_vs_predicted.exists():
                image = plt.imread(actual_vs_predicted)

                plt.figure(figsize=(12,8))
                plt.imshow(image)

                plt.axis("off")
                plt.title("Random Forest: Actual Vs Predicted Testing Results")
        else:
                print("Actual Vs Predicted Plot was not found")

        #Futher RFM testing can be found in:
        #machine_learning/ test_model.py
        #analysis/ML_analyse_asteroids.py
        #analysis/ML_analyse_residuals.py


        print("Loading data and calculating model trajectories...")

        # Load comparison asteroid
        data = pd.read_csv("datasets/comparison_data.csv")

        # timestamps and time step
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


        # Calculate orbital period
        a = data["a"].iloc[0]
        period = 2 * np.pi * np.sqrt(a**3 / config.GM_sun)  
        asteroid_id = data["asteroid_id"].iloc[0]

        print("Trajectories calculated successfully.")
        print()

        # Generate comparison plots
        print("Generating plots...")
        plot_orbital_comparisons(t, trajectories, period, asteroid_id)


        # compare relative energy conservation
        # * unpacks x, y, vx, vy for each method into the function

        ec.energy_comp(
                *trajectories["Kepler"],
                *trajectories["RK4"],
                *trajectories["Leapfrog"],
                *trajectories["Random forest"],
                t
        )

        # compare relative angular momentum conservation
        ec.momentum_comp(
                *trajectories["Kepler"],
                *trajectories["RK4"],
                *trajectories["Leapfrog"],
                *trajectories["Random forest"],
                t
        )


        # error comparison plots
        #Kepler reference
        plot_all_errors(t, trajectories)
        
        plt.show()

if __name__ == "__main__":
        main()
    