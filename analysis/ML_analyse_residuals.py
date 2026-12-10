'''Analysing the individual astroid data and then the 199'''


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


''' INDIVDUAL ASTEROID PERFORMANCE AND ORBITAL ANALYSIS

Analysises the performance of the RFM across the 199 trajectories.

Unlike test_model.py that tests the overall perforance metrics across testing observations, this analysis looks at how the prediction accuracy varies between individual asteroids and throughout their simulated trajectories.

The analysis is sperated as followed:

1. DATA LOADING AND VALIDATION
    Loading the independent testing data and saved model predictions. Checks both sets for the same number of observations and verifies that each asteroid has 511 time samples.

2. INDIVIDUAL ASTEROID PERFORMANCE
    CALCs the MAE, MSE, RMSE and R2 seperatly for each asteroid and for each output x, y, vx and vy.

    Results are stored and saved to individual_asteroid_calc.csv

3. PERFORMANCE SUMMARY AND RANKING
    Summarises each asteroid r2 values and ranks asteroids according to their avrage pos RMSE.

    The best, median and worst performing asteroids are found. Their results are used to select represntative trajectores for further analysis.

4. ACTUAL AND PREDICTED TRAJECTORIES 
    Plots the actual and predicted trajectories for the selected asteroid.

    These plots are a visual representation for the agreement betwen the actual and prediced paths.

5. RESIDUALS OVER TIME
    Calcs and plots residuals for each output variable against sim time for the selected asteroids.

    This helped identified how prediction error changes throughout an individual asteroids trajectory and wether sytematic patterns develop over time.

6. MEAN ABSOLUTE ERROR OVER TIME
    Calcs the absolute prediction error for every observation and avrages these errors across all 199 asteroids at each time sample.

    Resulting time depedntedt MAEs are saved to mean_err_over_time.csv and plotted for all output variables. This looks at wether model accuracy chnages as the simulation progresses.

7. PREDICTION ERROR HEATMAPS
    Generates heatmaps showing the absolute prediction error for each asteriod across the simulated time.

    Separate heatmaps are made for x, y, vx and vy. These allow differences in prediction accuracy between asteroids and across  time to be identified.

8. POSITION AND VELOCITY ERROR RELATIONSHIP
    Looks at the relation between individual asteroid pos and vel prediction errors using Pearson correlation coefficents.

    Aveage pos RMSE and avrage vel RMSE are calculated for each asteroid. Correlations between corresponding pos and vel components are also looked into.

    Correlations results are saved as CSV filed.

9. ORBITAL PARAMETERS AND PREDICTION ACCURACY
    Looks into wether asteroid semi major axis (a) and eccentricity (e) are related to the prediction errors.

    Orbital parapeters are retrieved from the testing data and linked to each asteroids idividual prediction errors.

    Pearson coeff are calculated to see the relationship between orbital charcteristics and pos and vel RMSE. Scatter plots are generated.

    Analysis keeps the original units (AU and Au/day) and e is dimentionless. 

    All results are saved in the tes_results folder
'''

'''Loading the testing data, saved predictions'''

testing_data = pd.read_csv("datasets/testing_data.csv")
predicted_outputs = pd.read_csv("results/ML_test_results/predicted_outputs.csv")

if len(testing_data) != len(predicted_outputs):
    raise ValueError("Testing data and Prediction have different no. of rows") # Checks testing and predictions contain the same number of obseravtions

obs_per_asteroid = testing_data.groupby("asteroid_id").size()
if not (obs_per_asteroid == 551).all():
    raise ValueError("Not all asteroids have 551 observations") # Check each asteroid has 551 observations


output_variables = ["x", "y", "vx", "vy"] # Predicted position and velocity

output_dir = Path("results/ML_test_results")
output_dir.mkdir(parents=True, exist_ok=True)# Creating a new folder for this codes result



'''Store and evaluate each asteroid seperatly'''

asteroid_results = [] # The list

for asteroid_id, asteroid_data in testing_data.groupby("asteroid_id"):

    asteroid_predictions = predicted_outputs.loc[asteroid_data.index]

    results = {"asteroid_id": asteroid_id}

    for output in output_variables:

        actual = asteroid_data[output]
        predicted = asteroid_predictions[output]

        residuals = actual - predicted

        mean_absol_err = np.mean(np.abs(residuals))# How far away the models prediction from the actual values on avrage.
        mean_sqr_err = np.mean(residuals**2)# How large the prediction errors -> larger errors are more heavly considered than the avarge
        root_mean_sqr_err = np.sqrt(mean_sqr_err) # Magnitude of the prediction error

        ss_res = np.sum(residuals**2) # the total square discrepancy between the actual and predicted values
        ss_tot = np.sum((actual-actual.mean())**2) #Measure total variation in actual values around the mean 
        r2 = 1- (ss_res/ss_tot) if ss_tot !=0 else np.nan # How well the model explains the variation in the actal astroid data.

        results[f"{output}_MAE"] = mean_absol_err
        results[f"{output}_MSE"] = mean_sqr_err
        results[f"{output}_RMSE"] = root_mean_sqr_err
        results[f"{output}_R2"] = r2

    asteroid_results.append(results)

asteroid_results_df = pd.DataFrame(asteroid_results)

print(asteroid_results_df.head())


'''Summary'''

print("\n Individual asteroid performance summary:")

print(asteroid_results_df[["x_R2", "y_R2", "vx_R2", "vy_R2"]].describe()) # Calc mean of 199 individual R2 scores


'''Rank astroids by pos error'''

asteroid_results_df["pos_RMSE"] = (asteroid_results_df["x_RMSE"] + asteroid_results_df["y_RMSE"])/2 # General position RMSE from the avrage of x and y RMSE
rank_asteroids = asteroid_results_df.sort_values("pos_RMSE") #Ranking the pos error - sort from lowest to highest

asteroid_results_df.to_csv(output_dir/"individual_asteroid_calc.csv", index=False) #Save

#Check to see if it worked
print("\n Best performing astroid:")
print(rank_asteroids.head())

print("\n Worst performing astroid:")
print(rank_asteroids.tail())

best_asteroid = rank_asteroids.iloc[0] #First 
median_asteroid = rank_asteroids.iloc[len(rank_asteroids)//2] # Findes the moddel one
worst_asteroid = rank_asteroids.iloc[-1] #Last

print("\n Asteroids")
print("Best:", best_asteroid["asteroid_id"])
print("Median:", median_asteroid["asteroid_id"])
print("Worst:", worst_asteroid["asteroid_id"])

selected_asteroids = [
    int(best_asteroid["asteroid_id"]),
    int(median_asteroid["asteroid_id"]),
    int(worst_asteroid["asteroid_id"])
]

'''Getting the actual and predicted trajectories for these'''

for asteroid_id in selected_asteroids:

    asteroid_data = testing_data[testing_data["asteroid_id"] == asteroid_id]

    asteroid_predictions = predicted_outputs.loc[asteroid_data.index]

    print(f"\nAsteroid ID: {asteroid_id}")
    print(f"Number of observations: {len(asteroid_data)}")


    '''Sort the observations time'''
    asteroid_data = asteroid_data.sort_values("t")
    asteroid_predictions = asteroid_predictions.loc[asteroid_data.index]


    '''Plot actual and predicted trajectories'''

    plt.figure(figsize=(12,8))

    plt.plot(asteroid_data["x"], asteroid_data["y"], label = "Actual")
    plt.plot(asteroid_predictions["x"], asteroid_predictions["y"], linestyle = "--", label = "Predicted")

    plt.xlabel("X pos")
    plt.ylabel("Y pos")
    plt.title(f"Actual Vs Predicted Trajectories - Asteroid {asteroid_id}")

    plt.legend()
    plt.grid(alpha = 0.3)
    plt.axis("equal")
    plt.tight_layout()

    plt.savefig(output_dir / f"trajectory_asteroid_{asteroid_id}.png", dpi =300) #Saves each plot into the test results foldwer

    plt.close() # Closes the complete fig


    '''Residuals over time plot'''
    fig, axes = plt.subplots(2, 2, figsize=(12,8))

    for i, output in enumerate(output_variables):

        ax = axes.flat[i]

        residuals = (asteroid_data[output] - asteroid_predictions[output])

        ax.scatter(asteroid_data["t"], residuals, s=8, alpha = 0.5) # Residuals vs time plots

        ax.axhline( y=0, color = "hotpink", linestyle = "--", label = "Zero residual") # Refrence line

        ax.set_xlabel("Time")
        ax.set_ylabel("Residual")
        ax.set_title(f"{output.upper()} Residuals Vs Time")
        ax.legend()

    fig.suptitle(f"Residual Analysis Over Time - Asteroid {asteroid_id}")

    plt.tight_layout()

    plt.savefig(output_dir / f"residuals_over_time_{asteroid_id}.png", dpi = 300)

    plt.close(fig)


'''MAE over time for all asteroids'''

absolute_error = pd.DataFrame()

absolute_error["t"] = testing_data["t"]

for output in output_variables:

    absolute_error[output] = np.abs(testing_data[output]-predicted_outputs[output])


mean_err_over_time = absolute_error.groupby("t")[output_variables].mean() # Calc mean err at each time sample

mean_err_over_time.to_csv(output_dir/"mean_err_over_time.csv") #Save


'''Plot MAE vs time'''

fig, axes = plt.subplots(2, 2, figsize=(12,8))

for i, output in enumerate(output_variables):

    ax = axes.flat[i]

    ax.plot(mean_err_over_time.index, mean_err_over_time[output])

    ax.set_xlabel("Time")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title(f"{output.upper()} Mean Absolute Error over Time")

fig.suptitle(f"Mean Absolute Prediction Error Across All 199")

plt.tight_layout()

plt.savefig(output_dir / f"mean_err_over_time.png", dpi = 300)


plt.close(fig)


''' Just a test to see if it works or X - it does

Heat maps

absolute_x_err = np.abs(testing_data["x"] - predicted_outputs["x"]) #Calc the absolute error on x pos
heat_data = pd.DataFrame({"asteroid_id": testing_data["asteroid_id"], "t": testing_data["t"], "absolute_error": absolute_x_err}) #Table


Asteroid Vs time matrix

heat_matrix = heat_data.pivot(index = "asteroid_id", columns = "t", values="absolute_error")

print("\nHeatmap matrix shape:")
print(heat_matrix.shape) #Check


Plotting heatmap

plt.figure(figsize=(12,8))

plt.imshow(heat_matrix, aspect="auto", origin="lower", cmap="viridis")

plt.colorbar(label = "Absolute X pos error")

plt.xlabel("Time")
plt.ylabel("Asteroid")
plt.title("X Position Prediction Error Across the 199 Asteroids")

plt.tight_layout()

plt.savefig(output_dir/"heatmao_x_error.png", dpi = 300) # Save

plt.show()
plt.close() '''


'''Heat maps'''
heat_matrices = {}

for output in output_variables:
    absolute_x_err = np.abs(testing_data[output] - predicted_outputs[output]) #Calc the absolute error for prediction
    heat_data = pd.DataFrame({"asteroid_id": testing_data["asteroid_id"], "t": testing_data["t"], "absolute_error": absolute_x_err}) #Table

    heat_matrix = heat_data.pivot(index = "asteroid_id", columns = "t", values="absolute_error") # Turn into matrix of erros for the map

    heat_matrices[output] = heat_matrix # Store

fig, axes = plt.subplots(2,2, figsize = (12,8))

for i, output in enumerate(output_variables):

    ax = axes.flat[i]


    heatmap = ax.imshow(heat_matrices[output], aspect="auto", origin="lower", cmap="viridis")

    fig.colorbar(heatmap, ax=ax, label = f"Absolute {output.upper()} error")

    ax.set_xlabel("Time")
    ax.set_ylabel("Asteroid")
    ax.set_title(f"{output.upper()} Prediction Error Across the 199 Asteroids")

fig.suptitle("Prediction error across the 199 astroids over time")

plt.tight_layout()

plt.savefig(output_dir/ f"heatmap_error.png", dpi = 300) # Save

plt.close(fig)


'''Position and velocity error relationship'''

indiv_results = pd.read_csv(output_dir/ "individual_asteroid_calc.csv") # Individual asteroid performance test

indiv_results["position_RMSE"] = (indiv_results["x_RMSE"] + indiv_results["y_RMSE"])/2 #Calcs avrage pos RMSE

indiv_results["velocity_RMSE"] = (indiv_results["vx_RMSE"] + indiv_results["vy_RMSE"])/2 #Calcs avrage vel RMSE

correlation = indiv_results[["position_RMSE", "velocity_RMSE"]].corr(method = "pearson") # Calc a pearson correlation between pos and vel for all the steroids

print(correlation)

x_correlation = indiv_results["x_RMSE"].corr(indiv_results["vx_RMSE"])

y_correlation = indiv_results["y_RMSE"].corr(indiv_results["vy_RMSE"])

print("x vs vx:", x_correlation)
print("y vs vy:", y_correlation)

correlation.to_csv(output_dir/"Pos_Vel_correlation.csv") # Save position - velocity correlation 

component_corr = pd.DataFrame({"Comparison": ["x vs vx", "y vs vy"], "Pearson Correlation": [x_correlation, y_correlation]}) # Save individual compinent correlations
component_corr.to_csv(output_dir/"component_correlations.csv", index=False)


'''Orbit parameters and prediction with plots'''

orbital_data = testing_data.groupby("asteroid_id").first()[["a","e"]] # Takes orbital parameters for each asteroid

orbital_data = orbital_data.join(indiv_results.set_index("asteroid_id")[["position_RMSE", "velocity_RMSE"]]) # Joisns the partameters to its prediction errors

orbital_corr = orbital_data[["a", "e", "position_RMSE", "velocity_RMSE"]].corr(method = "pearson") # Pearson correlations between the semi major pos and vel errors, eccentricity ps and vel errors

print("\n Orbital Parameter correlations:")
print(orbital_corr)

orbital_corr.to_csv(output_dir/"orbital_parameter_correlations.csv") # Save orbital parameter correlation results

fig, axes = plt.subplots(1,2, figsize = (12,8))

ax1, ax2 = axes

ax1.scatter(orbital_data["e"], orbital_data["position_RMSE"], alpha=0.6)
ax1.set_xlabel("Orbital eccentricity")
ax1.set_ylabel("position RMSE")
ax1.set_title("Eccentricity Vs Position Error")

ax2.scatter(orbital_data["e"], orbital_data["velocity_RMSE"], alpha=0.6)
ax2.set_xlabel("Orbital eccentricity")
ax2.set_ylabel("Velocity RMSE")
ax2.set_title("Eccentricity Vs Velocity Error")

fig.suptitle("Prediction error and Eccentricity")

plt.tight_layout()

plt.savefig(output_dir/ f"eccentricity_and_prediction.png", dpi = 300) # Save
plt.close(fig)


