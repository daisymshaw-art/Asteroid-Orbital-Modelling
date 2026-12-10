import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, max_error
import pandas as pd

from numerical_methods import leapfrog, rk4
import joblib

def calculate_errors(comparison, predictions):
    '''
    Calculates error metrics between orbital comparison data and model predictions

    Parameters:
        Comparison: comparison data, Kepler
        Predictions: prediction data

    Returns:
        MAE: average absolute difference between prediction and reference
        RMSE: average difference between prediction and reference
        Mean Error: if model over or underestimates
        Maximum Absolute Error: largest error made by model
    '''

    #np.asarray: data in any form is converted to an array
    comparison = np.asarray(comparison)
    predictions = np.asarray(predictions)

    errors = predictions - comparison

    #calculating errors with sklearn
    MAE = mean_absolute_error(comparison, predictions)
    RMSE = root_mean_squared_error(comparison, predictions)
    Mean_error = np.mean(errors)
    Maximum_error = np.max(np.abs(errors))

    #dictionary of metrics
    metrics = {
        "MAE": MAE,
        "RMSE": RMSE,
        "Mean error": Mean_error,
        "Maximum error": Maximum_error
    }
    return metrics

def compare_models(comparison, rk4, leapfrog, random_forest):
    '''
    Compares errors between different models

    Parameters:
        Comparison: comparison data, Kepler
        rk4: rk4 model
        leapfrog: leapfrog model
        random_forest: random forest model

    Returns:
        Results: dictionary of errors between Kepler and models
    '''

    #dictionary of results
    results = {}

    #adding results to the dictionary
    results["RK4"] = calculate_errors(comparison, rk4)
    results["Leapfrog"] = calculate_errors(comparison, leapfrog)
    results["Random Forest"] = calculate_errors(comparison, random_forest)

    return results

def calculate_orbital_errors(comparison, predictions):
    '''
    Calculates orbital errors

    Parameters:
        Comparison: comparison data, Kepler
        Predictions: prediction data
    
    Returns
        Deltas: dictionary of delta x, delta y, delta vx, delta vy, delta r and delta v
    '''
    comparison = np.asarray(comparison)
    predictions = np.asarray(predictions)

    delta_x = predictions[:, 0] - comparison[:, 0]
    delta_y = predictions[:, 1] - comparison[:, 1]
    delta_vx = predictions[:, 2] - comparison[:, 2]
    delta_vy = predictions[:, 3] - comparison[:, 3]

    r_model = np.sqrt((predictions[:, 0]) ** 2 + (predictions[:, 1]) ** 2)
    r_ref = np.sqrt((comparison[:, 0]) ** 2 + (comparison[:, 1]) ** 2)

    delta_r = r_model - r_ref

    v_model = np.sqrt((predictions[:, 2]) ** 2 + (predictions[:, 3]) ** 2)
    v_ref = np.sqrt((comparison[:, 2]) ** 2 + (comparison[:, 3]) ** 2)

    delta_v = v_model - v_ref

    deltas = {
        "Delta x": delta_x,
        "Delta y": delta_y,
        "Delta vx": delta_vx,
        "Delta vy": delta_vy,
        "Delta r": delta_r,
        "Delta v": delta_v
    }

    return deltas

def plotting_orbital_errors(time, rk4_errors, leapfrog_errors, random_forest_errors):
    '''
    Creating plots of errors for all three models

    Parameters:
        time:
        rk4_errors:
        leapfrog_errors:
        random_forest_errors:

    Returns:
        Six plots of errors from each value, each model is plotted on the same graph
    '''

    model_errors = {
        "RK4": rk4_errors,
        "leapfrog": leapfrog_errors,
        "Random Forest": random_forest_errors
    }

    for deltas in rk4_errors:
        plt.figure()

        for model_name, errors in model_errors.items():
            if model_name == "RK4":
                plt.plot(time, errors[deltas], label = model_name, linestyle = '-', zorder = 3, color = 'red')
            elif model_name == "leapfrog":
                plt.plot(time, errors[deltas], label = model_name, linestyle = '--', zorder = 4, color = "green")
            else:
                plt.plot(time, errors[deltas], label = model_name, linestyle = '--', zorder = 2, color = 'brown')

        plt.xlabel("Time")
        plt.ylabel(deltas)
        plt.title(f"{deltas} against time")
        plt.legend()
        plt.savefig(f"{deltas.replace('', '_')}.png", dpi = 300, bbox_inches = "tight")


def plot_all_errors(time, trajectories):
    '''
    Takes each function to work out errors, compare the models, and plots graphs

    Parameters:
        time: time from dataset
        trajectories: trajectories of each model

    Returns:
        Six plots of errors from each value, each model is plotted on the same graph
    '''
    data = pd.read_csv("datasets/comparison_data.csv")
    t = data["t"].to_numpy()
    dt = t[1] - t[0]
    
    #initial conditions
    u0 = data[["x0", "y0", "vx0", "vy0"]].iloc[0].to_numpy(dtype=float)

    #Kepler
    comparison = np.asarray(trajectories["Kepler"]).T

    #using trajectories to make predictions of each model
    rk4_predictions = np.asarray(trajectories["RK4"]).T
    leapfrog_predictions = np.asarray(trajectories["Leapfrog"]).T
    random_forest_predictions = np.asarray(trajectories["Random forest"]).T

    #calculating errors
    rk4_errors = calculate_orbital_errors(comparison, rk4_predictions)
    leapfrog_errors = calculate_orbital_errors(comparison, leapfrog_predictions)
    random_forest_errors = calculate_orbital_errors(comparison, random_forest_predictions)

    #comparing models
    results = compare_models(comparison, rk4_predictions, leapfrog_predictions, random_forest_predictions)

    #plotting
    plotting_orbital_errors(t, rk4_errors, leapfrog_errors, random_forest_errors)
    plt.show()
