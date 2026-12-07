'''Testing the Random Forest Model'''


import config
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import joblib 
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor  
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score 

'''Loading the random_forest_model.joblib'''

model = joblib.load("random_forest_model.joblib") #Loads trained RFM
testing_data = pd.read_csv("datasets/testing_data.csv") #Loads testing data set
output_dir = Path("test_results") # Creating a new folder for this codes result
output_dir.mkdir(exist_ok=True)


'''Input and output data'''

input_variables = ["x0", "y0", "vx0", "vy0", "t"] # initial conditions and time
output_variables = ["x", "y", "vx", "vy"] # Predicted position and velocity

test_inputs = testing_data[input_variables] # Gets input data from the testing set
actual_outputs = testing_data[output_variables] # Actaul pos and vel data


'''Prediction Genaration'''

predicted_outputs = model.predict(test_inputs) # Main prediction from the initial conditions for where the asteroid should be and how fast

predicted_outputs = pd.DataFrame(predicted_outputs, columns = output_variables, index = testing_data.index) # Makes the table
predicted_outputs.to_csv(output_dir / "predicted_outputs.csv",index=False)

'''Performance of the model'''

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
    ax.set_title(f"{output}: Actual Vs Predicted")
    ax.grid(alpha = 0.3)

plt.tight_layout()
plt.savefig(output_dir / "actual_vs_predicted.png", dpi = 300)
plt.show()


