'''Looking into the residuals (difference between data and predicted data) for entire set'''


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

'''Loading the testing data and saved predictions'''

testing_data = pd.read_csv("datasets/testing_data.csv")
predicted_outputs = pd.read_csv("results/ML_test_results/predicted_outputs.csv")
output_dir = Path("results/ML_test_results")
output_dir.mkdir(parents=True, exist_ok=True)

output_variables = ["x", "y", "vx", "vy"] # Predicted position and velocity


'''Calc and save residuals'''

resid = pd.DataFrame()

for output in output_variables:

    resid[output] = (testing_data[output] - predicted_outputs[output]) # residual = actual - predited

resid.to_csv(output_dir/"residuals.csv", index = False) #Save


'''Plotting residuals Vs predicted'''

fig, axes = plt.subplots(2,2, figsize = (12,8)) # Fig and subplots

for i, output in enumerate(output_variables): #Loops through each output enumerate gives i (position in list) and output (variable name)

    ax = axes.flat[i]
    predicted = predicted_outputs[output]
    output_residuals = resid[output]

    ax.scatter(predicted, output_residuals, alpha = 0.25, s=5) # Scatter plot

    ax.axhline(y=0, color = "hotpink", linestyle = "--", label = "Zero residual")

    ax.set_xlabel(f"Predicted {output}")
    ax.set_ylabel(f"Residual {output}")
    ax.set_title(f"{output}: Residuals Vs Predicted For Random Forest Model")

    ax.legend()
    ax.grid(alpha = 0.3)

plt.tight_layout()
plt.savefig(output_dir / "residuals_vs_predicted.png", dpi = 300)


'''Distribution of Residuals histogram'''

fig, axes = plt.subplots(2,2, figsize = (12,8)) # Fig and subplots

for i, output in enumerate(output_variables): #Loops through each output enumerate gives i (position in list) and output (variable name)

    ax = axes.flat[i]
    output_residuals = resid[output]

    ax.hist(output_residuals, bins = 60,alpha = 0.75) # Histogram

    ax.axvline(x=0, color = "hotpink", linestyle = "--", label = "Zero residual")

    ax.set_xlabel(f"Residual")
    ax.set_ylabel(f"Frequency")
    ax.set_title(f"{output.upper()}: Residuals Distribution For Random Forest Model")

    ax.legend()
    ax.grid(alpha = 0.3)

plt.tight_layout()
plt.savefig(output_dir / "residuals_histogram.png", dpi = 300)
plt.show()

'''Stats on residuals'''

residual_stats = [] # Stats list

for output in output_variables:

    output_residuals = resid[output]

    mean_resid = output_residuals.mean() #overall directional bias
    median_resid = output_residuals.median() #central error 
    std_resid = output_residuals.std() #how wide errors are spread around mean
    min_resid = output_residuals.min() #largest overprediction
    max_resid = output_residuals.max() #largest underprediction

    if mean_resid >0: # Is it under or over predicted?
        bias_direction = "Underprediction"

    elif mean_resid < 0:
        bias_direction = "Overprediction"

    else:
        bias_direction = "No overall bias"

    residual_stats.append({
        "Output": output, "Mean Residuals": mean_resid, "Median Residuals": median_resid, "Standard Deviation": std_resid, "Min Residual": min_resid, "Max Residual": max_resid, "Bias Direction": bias_direction
    })


    residual_stats_df = pd.DataFrame(residual_stats)

    print("\nResidual Stats")
    print(residual_stats_df)

    residual_stats_df.to_csv(output_dir/"residual_stats.csv", index = False) # Save

