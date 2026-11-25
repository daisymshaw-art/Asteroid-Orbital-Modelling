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


# -------------------------------------------------------------------------------------------------------------------


## test 2: adding eccentricity, varied omega and MO (non-zero)
# mostly esting if the newton-raphson and rotation are working!!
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

# -------------------------------------------------------------------------------------------------------------------

# can check that the trajectories are correct numerically via conservation of energy / momentum 

# energy
def energy_conservation(x, y, vx, vy):
    '''
    Calcualates specific mechanical energy of the asteroid.

    Parameters: x, y, vx, vy
        x: x position (au)
        y: y position (au)
        vx: x velocity (au/day)
        vy: y velocity (au/day)

    Returns: energy
        energy: the energy at given x, y, vx, and vy (AU^2/day^2)
    '''

    r = np.sqrt(x**2 + y**2)
    v = np.sqrt(vx**2 + vy**2)

    energy = (v**2 / 2) - (config.GM_sun / r)

    return energy

# momentum
def momentum_conservaton(x, y, vx, vy):
    '''
    Calcualates specific angular momentum of the asteroid.

    Parameters: x, y, vx, vy
        x: x position (au)
        y: y position (au)
        vx: x velocity (au/day)
        vy: y velocity (au/day)

    Returns: momentum
        momentum: the momentum at given x, y, vx, and vy (AU^2/day)
    '''

    h = (x*vy) - (y*vx)

    return h

# -------------------------------------------------------------------------------------------------------------------

# checking energy and momentum conservation for the SECOND TEST
energy_values = []
momentum_values = []

limit = len(timestamps)

for i in range(limit): 
    energy = energy_conservation(x_values[i], y_values[i], vx_values[i], vy_values[i])
    momentum = momentum_conservaton(x_values[i], y_values[i], vx_values[i], vy_values[i])

    energy_values.append(energy)
    momentum_values.append(momentum)

# plotting the values to check for conservation
fig, axes = plt.subplots(2, 1, figsize = (10,8), sharex=True)

# energy
axes[0].plot(timestamps, energy_values, color="blue")
axes[0].set_xlabel("Time (days)")
axes[0].set_ylabel("Specific Mechanical Energy (AU^2 / day^2)")
axes[0].set_title("Conservation of Specific Mechanical Energy")
axes[0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001) # matplotlib originally was not zooming in enough
axes[0].grid()


# momentum
axes[1].plot(timestamps, momentum_values, color="red")
axes[1].set_xlabel("Time (days)")
axes[1].set_ylabel("Specific Angular Momentum (AU^2 / day)")
axes[1].set_title("Conservation of Specific Angular Momentum")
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


# -------------------------------------------------------------------------------------------------------------------
# checking the generate_trajectory has implemented correctly

trajectory = gd.generate_trajectory(0, a, e, omega, M0, timestamps)
df = pd.DataFrame(trajectory)

print()
print(df.head())
print(df.shape)

# -------------------------------------------------------------------------------------------------------------------
# checking the generate_dataset has implemented correctly
rng = np.random.default_rng(config.random_seed)

df = gd.generate_dataset(3, timestamps, rng)
print()
print(df.head())
print(df.tail())
print(df.shape)
print(df["asteroid_id"].value_counts())

# checking different orbital parameters have been generated
print()
print(df[df["t"] == 0])