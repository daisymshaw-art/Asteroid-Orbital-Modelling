import numpy as np
from matplotlib import pyplot as plt
import config

from numerical_methods import rk4
from data_generation import generate_data as gd
from analysis import energy_conservation as ec

# 1AU Circular Orbit Test

# integration timestamp
dt = config.sampling_interval

# timestamps
timestamps = np.arange(0, config.duration + dt, dt) # generates 0, 1, 2, ..., 549, 550 ( + interval makes sure timestamps go to 550)

# load comparison data file

# export initial conditions
x0 = 1
y0 = 0

r0 = np.sqrt(x0**2 + y0**2)

vx0 = 0
vy0 = np.sqrt(config.GM_sun / r0)


u0 = np.array([x0, y0, vx0, vy0])

# compute rk4
trajectory_array = rk4.compute_trajectory(u0, dt, timestamps)

# extract components
x_rk4 = trajectory_array[0, :]
y_rk4 = trajectory_array[1, :]

# checking the x and y points

plt.figure(figsize=(6,6))
plt.plot(x_rk4, y_rk4, label="Asteroid Trajectory", color="blue", zorder=1)
plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=2)
plt.scatter(x_rk4[0], y_rk4[0], label="Initial Position", color="red", zorder=3)
plt.xlabel("x (AU)")
plt.ylabel("y (AU)")
plt.title("Plotting the x and y Axis for a 1AU Circular Orbit to Test RK4")
plt.axis("equal") # ensures a circular orbit isnt distorted, the axis will be equal to eachother
plt.grid()
plt.show()

# -------------------------------------------------------------------------------------------------------------

# checking an elliptical orbit. using same parameters as the data generation tests

a = 1.2
e = 0.1
omega = np.pi/4
M0 = np.pi/3

# calculate initial x, y, vx, vy
x0, y0, vx0, vy0 = gd.calculate_state(a, e, omega, M0, 0)

u0 = np.array([x0, y0, vx0, vy0])

# compute rk4
trajectory_array = rk4.compute_trajectory(u0, dt, timestamps)

# extract components
x_rk4 = trajectory_array[0, :]
y_rk4 = trajectory_array[1, :]
vx0_rk4 = trajectory_array[2, :]
vy0_rk4 = trajectory_array[3, :]

# checking the x and y points

plt.figure(figsize=(6,6))
plt.plot(x_rk4, y_rk4, label="Asteroid Trajectory", color="blue", zorder=1)
plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=2)
plt.scatter(x_rk4[0], y_rk4[0], label="Initial Position", color="red", zorder=3)
plt.xlabel("x (AU)")
plt.ylabel("y (AU)")
plt.title("Plotting the x and y Axis for an Elliptical Orbit to Test RK4")
plt.axis("equal") # ensures a circular orbit isnt distorted, the axis will be equal to eachother
plt.grid()
plt.show()

# -------------------------------------------------------------------------------------------------------------

# can check that the trajectories are correct numerically via conservation of energy / momentum 
# checking energy and momentum conservation for the SECOND TEST
energy_values = []
momentum_values = []

limit = len(timestamps)

for i in range(limit): 
    energy = ec.energy_conservation(x_rk4[i], y_rk4[i], vx0_rk4[i], vy0_rk4[i])
    momentum = ec.momentum_conservaton(x_rk4[i], y_rk4[i], vx0_rk4[i], vy0_rk4[i])

    energy_values.append(energy)
    momentum_values.append(momentum)

# plotting the values to check for conservation
fig, axes = plt.subplots(2, 1, figsize = (10,8), sharex=True)

# energy
axes[0].plot(timestamps, energy_values, color="blue")
axes[0].set_xlabel("Time (days)")
axes[0].set_ylabel("Specific Mechanical Energy (AU^2 / day^2)")
axes[0].set_title("Conservation of Specific Mechanical Energy for RK4")
axes[0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001) # matplotlib originally was not zooming in enough
axes[0].grid()


# momentum
axes[1].plot(timestamps, momentum_values, color="red")
axes[1].set_xlabel("Time (days)")
axes[1].set_ylabel("Specific Angular Momentum (AU^2 / day)")
axes[1].set_title("Conservation of Specific Angular Momentum for RK4")
axes[1].set_ylim(momentum_values[0] - 0.00001, momentum_values[0] + 0.00001) # matplotlib was zooming in too much
axes[1].grid()

plt.tight_layout
plt.show()

# analytical energy variations
print()

energy_variation = np.max(energy_values) - np.min(energy_values)
momentum_variation = np.max(momentum_values) - np.min(momentum_values)
print(f"Energy Variation: {energy_variation}")
print(f"Momentum Variation: {momentum_variation}")

# print actual calculated energy and momentum
print()
print(f"Energy Calculated: {energy_values[0]}")
print(f"Momentum Calculated: {momentum_values[0]}")
