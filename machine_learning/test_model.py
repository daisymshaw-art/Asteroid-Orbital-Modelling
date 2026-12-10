'''Testing the Random Forest Model'''


import config
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import joblib 
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor  
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score 

''' TESTING THE RFM

Loooks at the performance of the trained RFM regressor using an independent testing dataset containing 199 asteroid trajectories.

The testing process for this file is as follows:

1. DATA LOADING
    Loads the RFM and the testing data. Creates the test results folder

2. INPUT AND OUTPUT SELECTION 
    Selects the initial orbit conditions and sim time as the input features, and the corresponding pos and vel values as the target outputs.

3. PREDICTION GENERATION 
    Uses the model to predict the pos and vel of each asteroid at the simultation times. 

4. MODEL PREFORMANCE 
    Evalusates model using the regression metrics. These are described below and calculated speratly for each output.

5. RESULTS AND VISUALS
    Saves the performance metrics to the test_results folder and generates scatter plot for actual vs predicted data for all variables.
    Keeping the orgiginal units.

'''


'''Loading the random_forest_model.joblib'''

model = joblib.load("random_forest_model.joblib") #Loads trained RFM
testing_data = pd.read_csv("datasets/testing_data.csv") #Loads testing data set
output_dir = Path("results/ML_test_results") # Creating a new folder for this codes result
output_dir.mkdir(exist_ok=True)


'''Select the input features and target output variables for model testing

INPUT FEATURES:
    - x0: Initial x pos (AU)
    - y0: Initial y pos (AU)
    - vx0: Initial x vel (AU/day)
    - vy0: Initial y vel (AU/day)
    - t: Simulation time (days)
    
TARGET OUTPUTS:
    - x: Actual x pos (AU)
    - y: Actual y pos (AU)
    - vx: Actual x vel (AU/day)
    - vy: Actual y vel (AU/day)

Initial conditions and time are uased as the inputs as they describe the starting state of each asteroid and the time at which the orbital state should be predicted.

Acutal pos and vel values are retained sperately from the input features. They are the refrence values against which the model predictions are evaluated.

Same input and output variable selections are used throughout the testing process to ensure consistancy.
    
'''

input_variables = ["x0", "y0", "vx0", "vy0", "t"] # initial conditions and time
output_variables = ["x", "y", "vx", "vy"] # Predicted position and velocity

test_inputs = testing_data[input_variables] # Gets input data from the testing set
actual_outputs = testing_data[output_variables] # Actaul pos and vel data


'''Generate the model predictions for the 199 asteroid test data from testing_data.csv

Trained RFM predicts the following outputs:
    - x: Predicted x pos (AU)
    - y: Predicted y pos (AU)
    - vx: Predicted x vel (AU/day)
    - vy: Predicted y vel (AU/day)

Predictions are put into a Pandas DataFrame, with column names corresponding to the outputs. The original testing dataset index is maintained.

Predicted values are saved to predicted_outputs.csv in the test_results folder (Not in the machine learnign folder but in the results folder). This is to be used in following analysis and so we dont need to run the model test again.

'''

predicted_outputs = model.predict(test_inputs) # Main prediction from the initial conditions for where the asteroid should be and how fast

predicted_outputs = pd.DataFrame(predicted_outputs, columns = output_variables, index = testing_data.index) # Makes the table
predicted_outputs.to_csv(output_dir / "predicted_outputs.csv",index=False)

'''Evaluated the RFM using 4 regression performance metrics

Each output is compaired with its corresponding actual value. The metrics are calculated seperatly for x, y, vx and vy.

The following metric are used:

    Mean Absolute Error (MAE):
        Calcs the avrage absolute difference between predicted and actaul values. Providing a measure of typical prediction error
        
    Mean Squared Error (MSE):
        Calcs the avrage squared differnce between predicted and actual values. This gives greater weight to the larger prediction errors.

    Root Mean Square Error (RMSE):
        Takes square root of MSE so error is in the orginal output units (AU and AU/day)

    R2:
        Measures how much variation in the refrence values is accounted for by the predictions. Closer to 1 = bettwe fir, value of 0 indicates performance equivilant to predicting the refrence mean. 

The metrics are stored in a list and saved in perormance_metrics.csv in the test_results folder.

'''

print("Testing Results!!!")

performance_results = [] # Empty results list

for output in output_variables: # Repeat for every output variable from the testing data set

    actual = actual_outputs[output]
    predicted = predicted_outputs[output]

    mean_absol_err = mean_absolute_error(actual, predicted) # How far away the models prediction from the actual values on avrage.
    mean_sqr_err = mean_squared_error(actual, predicted) # How large the prediction errors -> larger errors are more heavly considered than the avarge
    root_mean_sqr_err = np.sqrt(mean_sqr_err) # Magnitude of the prediction error
    r2 = r2_score(actual, predicted) # How well the model explains the variation in the actal astroid data.

    performance_results.append({ #Adds the calculated results to the list
        "Output": output, "Mean Absolute Error": mean_absol_err, "Mean Square Error": mean_sqr_err, "Root Mean Square Error": root_mean_sqr_err, "R2": r2 })

    print((f"\n{output.upper()}"))
    print(f"Mean Absolute Error {mean_absol_err:.8f}")
    print(f"Mean Square Error: {mean_sqr_err:.8f}")
    print(f"Root Mean Square Error: {root_mean_sqr_err:.8f}")
    print(f"R2: {r2:.8f}")


'''Save results'''

performance_df = pd.DataFrame(performance_results)
performance_df.to_csv(output_dir / "performance_metrics.csv", index = False) # Pandas saves the data to a csv file performance_metrics.csv to the test_results file (/ - joins the folder path and file name)


'''Actual vs Predicted plots'''

fig, axes = plt.subplots(2,2, figsize = (12,8)) # Fig and subplots

for i, output in enumerate(output_variables): #Loops through each output enumerate gives i (position in list) and output (variable name)

    ax = axes.flat[i]
    actual = actual_outputs[output]
    predicted = predicted_outputs[output]

    ax.scatter(actual, predicted, alpha = 0.25, s=5) # Scatter plot

    minimum = min(actual.min(), predicted.min()) # Smallest actual and smallest predicted value and selects which is smaller
    maximum = max(actual.max(), predicted.max()) # '' Largest and selects which is larger
    # Want diagonal line to reach across the full range.

    ax.plot( [minimum, maximum], [minimum, maximum], "r--", label = "Perfect prediction") # perfect line prediction Predicted = Actual

    ax.set_xlabel(f"Actual {output}")
    ax.set_ylabel(f"Predicted {output}")
    ax.set_title(f"{output}: Actual Vs Predicted for Random Forest Model")
    ax.grid(alpha = 0.3)

plt.tight_layout()
plt.savefig(output_dir / "actual_vs_predicted.png", dpi = 300)
plt.show()



