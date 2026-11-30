import numpy as np
from matplotlib import pyplot as plt
import pandas as pd

import config



def rk4(func, dt, t0, u0):
    '''
    Calculates next timestep of the orbital state using the fourth-order Runge-Kutta method

    Parameters: func, dt, t0, u0
        func: function defining the differential equations
        dt: integration timestep (days)
        t0: current time (days)
        u0: current state

    Returns: u_out
        u_out: next state vector after one timestep
    
    '''
    # rk4 estimates the state at the next timestep. evaluates four timestep: begining, midpoint, refined midpoint, endpoint

    f1 = func(t0, u0)
    f2 = func(t0 + dt/2, u0 + (dt/2)*f1)
    f3 = func(t0 + dt/2, u0 + (dt/2)*f2)
    f4 = func(t0 + dt, u0 + dt*f3)
    u_out = u0 + (dt/6)*(f1 + 2*f2 + 2*f3 +f4) # combines the estimates with a weighted average
    return u_out


def orbital(t, u):
    '''
    Defines the ODEs that describe the orbital motion of the asteroid

    Parameters: t, u
        t: current time (days) - used in general rk4 solution
        u: state vector containing x, y, vx, vy

    Returns: du
        du: contains the derivatives (ODEs) of the state vector
    
    '''

    x, y, vx, vy = u

    r = np.sqrt(x**2 + y**2)

    du = [vx,
          vy,
          -(config.GM_sun * x) / r**3,
          -(config.GM_sun * y) / r**3
    ]

    return np.array(du)

def compute_trajectory(u0, dt, timestamps):
    '''
    Computes the full orbital trajectory by looping through the RK4 method for a given number of timesteps

    Parameters: u0, dt, timesteps
        u0: initial state vector
        dt: integration timestep (days)
        timestamps: range of timestamps 0-550 (day)

    Returns: trajectory_array
        trajectory_array: array containing the full orbital trajectory of the asteroid 
    '''
    Nt = len(timestamps) # want to store 550 states, so same length as timestamp array

    # initialize an [4 X Nt] array to contain the 3D trajectory
    u = np.zeros((4, Nt))
    u[:, 0] = u0 # puts the initial conditions in the first column

    u_in = u0 

    for i in range(Nt - 1):
        u_out = rk4(orbital, dt, timestamps[i], u_in)
        u[:, i+1] = u_out
        u_in = u_out

    trajectory_array = u

    return trajectory_array

def rk4_main():
    '''
    Loads the set comparison asteroid for the project to extract inital parameters
    Calculates the orbital trajectory based on these parameters

    Returns: trajectory_array
    trajectory_array: the array containing the trajectory of the comparison asteroid
    '''
    
    # load comparison data file
    comparison_data = pd.read_csv("datasets/comparison_data.csv")

    # export initial conditions, using iloc for the first element in each column
    x0 = comparison_data["x0"].iloc[0]
    y0 = comparison_data["y0"].iloc[0]
    vx0 = comparison_data["vx0"].iloc[0]
    vy0 = comparison_data["vy0"].iloc[0]

    u0 = np.array([x0, y0, vx0, vy0])

    # integration timestamp
    dt = config.sampling_interval

    # timestamps
    timestamps = np.arange(0, config.duration + dt, dt) # generates 0, 1, 2, ..., 549, 550 ( + interval makes sure timestamps go to 550)

    # compute rk4
    trajectory_array = compute_trajectory(u0, dt, timestamps)

    # quick checks
    print(f"Trajectory Data Shape: {trajectory_array.shape}")

    return trajectory_array


if __name__ == "__main__":
    rk4_main()