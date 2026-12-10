''' Main comparison for evaluating the conservation of specific mechnagical energy and specific angular momentum for an asteroid.

Loads the reserved comparison asteroid dataset and generates trajectories using 4 approaches:
    - Keplerian refrence trajectory
    - Fourth-order Runge-Kutta (RK4)
    - Leapfrog integration
    - Random Forest regression

Resulting trajectories are passed to the energy conservation functions to compare the behaviour of each model.
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Import the energy and angular momentum conservation functions
from analysis import energy_conservation as ec

# Import the numerical integration methods
from numerical_methods import rk4, leapfrog



'''Load comparison asteroid'''

#Loads the reserved asteroid dataset containing the refrence trajectory, init conditions and time values.
data = pd.read_csv("datasets/comparison_data.csv")


'''Extracting data'''

# Extract timestamps and initial conditions
t = data["t"].to_numpy()
dt = t[1] - t[0] # Time step from consecutive time values - used by the numerical integration methods

u0 = data[["x0", "y0", "vx0", "vy0"]].iloc[0].to_numpy() # Extracts initial pos and vel components


'''Generating trajectories using each method'''

# Keplerian trajectory
kepler_trajectory = data[["x", "y", "vx", "vy"]].to_numpy().T

# RK4 trajectory
rk4_trajectory = rk4.rk4_main()

# Leapfrog trajectory
leapfrog_trajectory = leapfrog.compute_trajectory(u0, dt, t)

# Random Forest trajectory
model = joblib.load("random_forest_model.joblib")
X = data[["x0", "y0", "vx0", "vy0", "t"]]
forest_trajectory = model.predict(X).T


'''Compare energy conservation'''

# Test energy comparison function
#Calc and plot the relative chnage in specific mechanical energy for each of the 4 methods
ec.energy_comp(
    *kepler_trajectory,
    *rk4_trajectory,
    *leapfrog_trajectory,
    *forest_trajectory,
    t
)


'''Compare angular momentum conservation'''

# Test angular momentum comparison function
#Calc and plot the relative chnage in specific angular momentum for each of the 4 methods
ec.momentum_comp(
    *kepler_trajectory,
    *rk4_trajectory,
    *leapfrog_trajectory,
    *forest_trajectory,
    t
)


'''Conservation plots'''

#Get graphs for Kepler
ec.plot(
    *kepler_trajectory,
    t
)

#Get graphs for RK4
ec.plot(
    *rk4_trajectory,
    t
)

#Get graphs for Leapfrog
ec.plot(
    *leapfrog_trajectory,
    t
)

#Get graphs for Random Forest
ec.plot(
    *forest_trajectory,
    t
)