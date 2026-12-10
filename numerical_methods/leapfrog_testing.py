''' Tests the accuracy and conservation properties of the leapfrog orbital intigrator by comparing its simulated trajectory against an analytical Kepler orbit.

This evaluates how chnaging the timestep affects the positions accuracy, energy conservation and angular momentum conservation. It calcs the pos RMSE, final pos error and max relative changes in energy and angular momentum, and makes plots compairing the numerical trajectory with the Kepler rederence solution.

The results are used to assess the accuracy and long-tern behaviour of the leapfrog method.

'''


import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import brentq

import config
from config import GM_sun
from numerical_methods import leapfrog


def getKeplerOrbit(u0, timestamps, GM_sun):
    """Calculate x, y, vx, vy at each timestamp for a bound two-body orbit."""
    x0, y0, vx0, vy0 = u0
    t = np.asarray(timestamps, dtype=float) - timestamps[0]
    r0 = np.sqrt(x0**2 + y0**2)
    if r0 == 0 or x0*vy0 == y0*vx0:
        raise ValueError("The elliptical reference needs a nonzero radius and angular momentum.")

    #size and shape of ellipse and its starting phase
    inv_a = 2/r0 - (vx0**2 + vy0**2)/GM_sun
    if inv_a <= 0:
        raise ValueError("The Kepler reference in this test is for bound ellipses.")
    a = 1/inv_a
    e_cos_E0 = 1 - r0/a
    e_sin_E0 = (x0*vx0 + y0*vy0) / np.sqrt(GM_sun*a)
    e = np.hypot(e_cos_E0, e_sin_E0)
    E0 = np.arctan2(e_sin_E0, e_cos_E0)
    n = np.sqrt(GM_sun / a**3)
    M = E0 - e_sin_E0 + n*t

    #solves Kepler's equation
    E = np.zeros(len(t))
    E[0] = E0
    for i in range(1, len(t)):
        m = M[i]
        E[i] = brentq(lambda angle: angle - e*np.sin(angle) - m, #solves kepler's equation at this time
                      m - 1, m + 1, xtol=1e-14)

    #position and velocity from the change in eccentric anomaly
    dE = E - E0
    r = a * (1 - e*np.cos(E))
    f = 1 - a/r0 * (1 - np.cos(dE))
    g = t - (dE - np.sin(dE))/n
    f_dot = -np.sqrt(GM_sun*a) * np.sin(dE)/(r*r0)
    g_dot = 1 - a/r * (1 - np.cos(dE))

    x = f*x0 + g*vx0
    y = f*y0 + g*vy0
    vx = f_dot*x0 + g_dot*vx0
    vy = f_dot*y0 + g_dot*vy0
    return np.array([x, y, vx, vy])


def getEnergy(u, GM_sun):
    """Specific kinetic plus potential energy in au^2/day^2."""
    x, y, vx, vy = u
    r = np.sqrt(x**2 + y**2)
    KE = 0.5 * (vx**2 + vy**2)
    PE = -GM_sun / r
    return KE + PE


def getAngularMomentum(u):
    """Angular momentum in au^2/day for motion in the xy plane."""
    x, y, vx, vy = u
    return x*vy - y*vx


def main():
    #tests position at 1 au along the x axis
    pos = np.array([[1.0, 0.0, 0.0]])
    acc = leapfrog.getAcc(pos, GM_sun)
    print(acc)  # au/day^2

    u0, dt, timestamps, source = leapfrog.getInitialConditions()
    trajectory_array = leapfrog.compute_trajectory(u0, dt, timestamps)

    print(source)
    print("Starting state", u0)
    print("Trajectory shape", trajectory_array.shape)
    print("First and last day", timestamps[0], timestamps[-1])
    np.testing.assert_array_equal(trajectory_array[:, 0], u0)

    au_to_km = config.au / 1000
    step_results = []
    daily_trajectories = {}
    daily_errors = {}

    kepler_array = getKeplerOrbit(u0, timestamps, GM_sun)


    for steps_per_output in (1, 2, 4):
        trial_dt = config.sampling_interval / steps_per_output

        #compare at the output times and check conservation at every step.
        daily, fine_trajectory = leapfrog.compute_trajectory(u0, trial_dt, timestamps, return_steps=True)
        dx = daily[0] - kepler_array[0]
        dy = daily[1] - kepler_array[1]
        error = np.sqrt(dx**2 + dy**2)
        rmse = np.sqrt(np.mean(error[1:]**2)) #skips day 0 as both parts start together

        energy = getEnergy(fine_trajectory, GM_sun)
        h = getAngularMomentum(fine_trajectory)
        energy_change = np.max(np.abs(energy - energy[0])) / abs(energy[0])
        h_change = np.max(np.abs(h - h[0])) / abs(h[0])

        daily_trajectories[trial_dt] = daily
        daily_errors[trial_dt] = error
        step_results.append([trial_dt, rmse, rmse*au_to_km, error[-1]*au_to_km,
                             energy_change, h_change])

    study = pd.DataFrame(step_results, columns=[
        "dt_days", "position_rmse_au", "position_rmse_km", "final_error_km",
        "max_relative_energy_change", "max_relative_h_change"
    ])
    print(study.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    rmse_values = study["position_rmse_au"].to_numpy()
    print("RMSE ratios for successive timestep halvings", np.round(rmse_values[:-1] / rmse_values[1:], 3))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(kepler_array[0], kepler_array[1], color="black", label="Kepler")
    ax[0].plot(trajectory_array[0, ::20], trajectory_array[1, ::20], "o",
               ms=4, mfc="none", label="Leapfrog, every 20th output")
    ax[0].plot(0, 0, "*", color="darkorange", ms=12, label="Sun")
    ax[0].set_aspect("equal")
    ax[0].set(xlabel="x (au)", ylabel="y (au)", title="Orbit in the xy plane")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)

    for trial_dt, error in daily_errors.items():
        ax[1].plot(timestamps, error * au_to_km, label=f"dt = {trial_dt:g} d")
    ax[1].set(xlabel="Time (days)", ylabel="Position error (km)", title="Position error against Kepler")
    ax[1].legend()
    fig.suptitle(source)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

