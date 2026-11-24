# libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config

from data_generation import generate_data as gd

## test 1 : perfectly circular orbit
a = 1.0
e = 0.0
omega = 0.0
M0 = 0.0
t = 0.0

x, y, vx, vy = gd.calculate_state(a, e, omega, M0, t)

# calculated parameters at t = 0
print(f"x: {x}")
print(f"y: {y}")
print(f"vx: {vx}")
print(f"vy: {vy}")

# generating full trajectory
timestamps = np.arange(0, config.duration + config.sampling_interval, config.sampling_interval) # generates 0, 1, 2, ..., 549, 550 ( + interval makes sure timestamps go to 550)

x_values = []
y_values = []
vx_values = []
vy_values = []

for t in timestamps:
    x, y, vx, vy = gd.calculate_state(a, e, omega, M0, t)

    x_values.append(x)
    y_values.append(y)
    vx_values.append(vx)
    vy_values.append(vy)

# plotting the trajectory
plt.figure(figsize=(8,8))
plt.plot(x_values, y_values, label="Asteroid Trajectory", color="blue", zorder=1)
plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=2)
plt.scatter(x_values[0], y_values[0], label="Initial Position", color="red", zorder=3)
plt.xlabel("x (AU)")
plt.ylabel("y (AU)")
plt.title("Circular Orbit Test 1")
plt.grid()
plt.legend(loc="upper right")
plt.show()


## test 2: adding eccentricity, varied omega and MO
# mostly esting if the newtom-rapshon and rotation are working!!
a = 1.2
e = 0.1
omega = np.pi / 4
M0 = np.pi / 3
t = 0.0

x, y, vx, vy = gd.calculate_state(a, e, omega, M0, t)

# calculated parameters at t = 0
print(f"x: {x}")
print(f"y: {y}")
print(f"vx: {vx}")
print(f"vy: {vy}")

x_values = []
y_values = []
vx_values = []
vy_values = []

for t in timestamps:
    x, y, vx, vy = gd.calculate_state(a, e, omega, M0, t)

    x_values.append(x)
    y_values.append(y)
    vx_values.append(vx)
    vy_values.append(vy)

# plotting the trajectory
plt.figure(figsize=(8,8))
plt.plot(x_values, y_values, label="Asteroid Trajectory", color="blue", zorder=1)
plt.scatter(0,0, label="Sun", marker="*", s = 300, color="orange", zorder=2)
plt.scatter(x_values[0], y_values[0], label="Initial Position", color="red", zorder=3)
plt.xlabel("x (AU)")
plt.ylabel("y (AU)")
plt.title("Asteroid Orbit Test 2")
plt.grid()
plt.legend(loc="upper right")
plt.show()

# can check that the trajectories are correct numerically via conservation of energy / momentum 