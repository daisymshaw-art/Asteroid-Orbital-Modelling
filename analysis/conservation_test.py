import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from analysis import energy_conservation as ec

from numerical_methods import rk4, leapfrog
# Load comparison asteroid
data = pd.read_csv("datasets/comparison_data.csv")

# Extract timestamps and initial conditions
t = data["t"].to_numpy()
dt = t[1] - t[0]

u0 = data[["x0", "y0", "vx0", "vy0"]].iloc[0].to_numpy()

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

# Test energy comparison function
ec.energy_comp(
    *kepler_trajectory,
    *rk4_trajectory,
    *leapfrog_trajectory,
    *forest_trajectory,
    t
)

# Test angular momentum comparison function
ec.momentum_comp(
    *kepler_trajectory,
    *rk4_trajectory,
    *leapfrog_trajectory,
    *forest_trajectory,
    t
)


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