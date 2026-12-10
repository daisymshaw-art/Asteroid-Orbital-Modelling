'''Implements the leapfrog integration method for simulating asteroid orbits around the Sun under Newtons gravitational acceleration.

Model calcs gravitational acceleration from asteroid pos, initialises orbital conditions using either the reserved comparison dataset or a synthetic example, and finds orbital trajectories using the kick-drift-kick process.

It reutrns asteroid pos and vel at the output times, with an optional output containing the state after every integration step.

The implamentation is used by the main program and the numerical testing scripts to look into orbital behaviour and compare the results.
'''

import numpy as np
import pandas as pd
from pathlib import Path

import config
from config import GM_sun


def getAcc(pos, GM_sun):
    """
    pos is an N x 3 matrix of asteroid positions in au
    a is an N x 3 matrix of accelerations in au/day^2
    """
    #x, y, z positions relative to the Sun
    x = pos[:,0:1]
    y = pos[:,1:2]
    z = pos[:,2:3]

    #distance from each asteroid to the Sun
    r = np.sqrt(x**2 + y**2 + z**2)
    if np.any(r == 0):
        raise ValueError("An asteroid is at the centre of the Sun.")

    inv_r3 = 1.0 / r**3
    ax = -GM_sun * x * inv_r3
    ay = -GM_sun * y * inv_r3
    az = -GM_sun * z * inv_r3

    #acceleration components stacked
    a = np.hstack((ax, ay, az))
    return a


def compute_trajectory(u0, dt, timestamps, return_steps=False):
    """
    u0 holds x, y (au) and vx, vy (au/day) at the first timestamp
    dt is the maximum integration step in days
    u is a 4 x Nt matrix of positions and velocities
    return_steps=True also returns the state after every full kick-drift-kick step
    """
    u0 = np.asarray(u0, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must increase.")

    #initial conditions in the xy plane
    x0, y0, vx0, vy0 = u0
    pos = np.array([[x0, y0, 0.0]])
    vel = np.array([[vx0, vy0, 0.0]])
    acc = getAcc(pos, GM_sun)

    Nt = len(timestamps)
    u = np.zeros((4, Nt))
    u[:, 0] = u0
    if return_steps:
        step_states = [u0.copy()]

    #main loop
    for i in range(1, Nt):
        interval = timestamps[i] - timestamps[i-1]
        n_steps = int(np.ceil(interval / dt)) #keeps each of the steps at or below dt
        step = interval / n_steps

        for j in range(n_steps):
            vel += acc * step / 2.0      # (1/2) kick
            pos += vel * step            # drift
            acc = getAcc(pos, GM_sun)    # update the acceleration
            vel += acc * step / 2.0      # (1/2) kick
            if return_steps:
                step_states.append([pos[0, 0], pos[0, 1], vel[0, 0], vel[0, 1]])

        u[0:2, i] = pos[0, 0:2]
        u[2:4, i] = vel[0, 0:2]

    if return_steps:
        return u, np.array(step_states).T
    return u


def getInitialConditions():
    comparison_file = Path("datasets/comparison_data.csv")
    start_columns = ["x0", "y0", "vx0", "vy0"]

    if comparison_file.is_file():
        comparison_data = pd.read_csv(comparison_file, nrows=1)
        if comparison_data.empty or not set(start_columns).issubset(comparison_data.columns):
            raise ValueError("The comparison file needs a first row with x0, y0, vx0, vy0.")
        u0 = comparison_data[start_columns].iloc[0].to_numpy(dtype=float)
        source = "First row of datasets/comparison_data.csv"
    else:
        a = (config.a_min + config.a_max) / 2
        e = (config.e_min + config.e_max) / 2
        x0 = a * (1 - e)
        vy0 = np.sqrt(GM_sun * (1 + e) / x0)
        u0 = np.array([x0, 0.0, 0.0, vy0])
        source = f"Synthetic example at perihelion, a = {a:g} au, e = {e:g}"

    #day zero and the final day
    dt = float(config.sampling_interval)
    timestamps = np.append(np.arange(0.0, config.duration, dt), float(config.duration))
    return u0, dt, timestamps, source


def leapfrog_main():
    """Return the comparison trajectory"""
    u0, dt, timestamps, source = getInitialConditions()
    trajectory_array = compute_trajectory(u0, dt, timestamps)
    print(source)
    print("Trajectory shape", trajectory_array.shape)
    return trajectory_array


if __name__ == "__main__":
    leapfrog_main()
