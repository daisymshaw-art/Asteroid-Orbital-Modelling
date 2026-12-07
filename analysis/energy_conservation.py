# libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config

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

'''
Conservation comparisons (I've already made conservation calculation functions)
- Specific mechanical energy against time.
- Specific angular momentum against time.
- Relative deviation in energy from its initial value against time.
- Relative deviation in angular momentum from its initial value against time.
'''

def plot(x, y, vx, vy, timestamps):
    '''
    - Specific mechanical energy against time.
    - Specific angular momentum against time.
    - Relative deviation in energy from its initial value against time.
    - Relative deviation in angular momentum from its initial value against time.
    '''

    #get energy and momentum values

    energy_values = []
    momentum_values = []

    limit = len(timestamps)

    for i in range(limit): 
        energy = energy_conservation(x[i], y[i], vx[i], vy[i])
        momentum = momentum_conservaton(x[i], y[i], vx[i], vy[i])

        energy_values.append(energy)
        momentum_values.append(momentum)

    #plotting values to check for conservation

    fig, axes = plt.subplots(2, 2, figsize = (10,8), sharex=True)

    # energy

    ##specific energy against time
    axes[0,0].plot(timestamps, energy_values, color="blue")
    axes[0,0].set_xlabel("Time (days)")
    axes[0,0].set_ylabel("Specific Mechanical Energy (AU^2 / day^2)")
    axes[0,0].set_title("Conservation of Specific Mechanical Energy")
    axes[0,0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001) # matplotlib originally was not zooming in enough
    axes[0,0].grid()

    ##relative deviation in energy from its initial value against time
    energy_deviation = energy_values - energy_values[0]
    initial_energy = np.full(len(timestamps), energy_values[0])

    axes[1,0].plot(timestamps, energy_deviation, color='blue')
    axes[1,0].plot(timestamps, initial_energy, linestyle='--', color='black')
    axes[1,0].set_xlabel("Time (days)")
    axes[1,0].set_ylabel("Energy deviation from the initial energy value")
    axes[1,0].set_title("Relative Energy Deviation")
    axes[1,0].grid()


    # momentum

    ##specific momentum against time
    axes[0,1].plot(timestamps, momentum_values, color="red")
    axes[0,1].set_xlabel("Time (days)")
    axes[0,1].set_ylabel("Specific Angular Momentum (AU^2 / day)")
    axes[0,1].set_title("Conservation of Specific Angular Momentum")
    axes[0,1].grid()

    ##relative deviation in momentum from its initial value against time
    momentum_deviation = momentum_values - momentum_values[0]
    initial_momentum = np.full(len(timestamps), momentum_values[0])

    axes[1,1].plot(timestamps, momentum_deviation, color='red')
    axes[1,1].plot(timestamps, initial_momentum, linestyle='--', color='black')
    axes[1,1].set_xlabel("Time (days)")
    axes[1,1].set_ylabel("Momentum deviation from the initial energy value")
    axes[1,1].set_title("Relative Momentum Deviation")
    axes[1,1].grid()

    plt.tight_layout
    plt.show()
    
def deviations(x, y, vx, vy, timestamps):
    '''
    Calculates energy and momentum deviations from initial value
    '''
    
    energy_values = []
    momentum_values = []
    
    limit = len(timestamps)
    
    for i in range(limit): 
        energy = energy_conservation(x[i], y[i], vx[i], vy[i])
        momentum = momentum_conservaton(x[i], y[i], vx[i], vy[i])

        energy_values.append(energy)
        momentum_values.append(momentum)
            
    #deviations
    
    energy_deviation = energy_values - energy_values[0]
    initial_energy = np.full(len(timestamps), energy_values[0])
    
    momentum_deviation = momentum_values - momentum_values[0]
    initial_momentum = np.full(len(timestamps), momentum_values[0])
    
    return energy_deviation, initial_energy, momentum_deviation, initial_momentum
    

def energy_comp(x_kep, y_kep, vx_kep, vy_kep, x_rk4, y_rk4, vx_rk4, vy_rk4, x_frog, y_frog, vx_frog, vy_frog, x_forest, y_forest, vx_forest, vy_forest, timestamps):
    
    #kepler
    energy_deviation_kep, initial_energy_kep, momentum_deviation_kep, initial_momentum_kep = deviations(x_kep, y_kep, vx_kep, vy_kep, timestamps)
    
    #rk4
    energy_deviation_rk4, initial_energy_rk4, momentum_deviation_rk4, initial_momentum_rk4 = deviations(x_rk4, y_rk4, vx_rk4, vy_rk4, timestamps)
    
    #leapfrog
    energy_deviation_frog, initial_energy_frog, momentum_deviation_frog, initial_momentum_frog = deviations(x_frog, y_frog, vx_frog, vy_frog, timestamps)
    
    #random forest regression
    energy_deviation_forest, initial_energy_forest, momentum_deviation_forest, initial_momentum_forest = deviations(x_forest, y_forest, vx_forest, vy_forest, timestamps)
    
            
    #plots for comparison
    fig, axes = plt.subplots(2, 2, figsize = (10,8), sharex=True)
    
    axes[0,0].plot(timestamps, energy_deviation_kep, color="blue")
    axes[0,0].plot(timestamps, initial_energy_kep, linestyle='--', color='black')
    axes[0,0].set_xlabel("Time (days)")
    axes[0,0].set_ylabel("Energy deviation from the initial energy value")
    axes[0,0].set_title("Relative Energy Deviation - Kepler")
    axes[0,0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[0,0].grid()
    
    axes[1,0].plot(timestamps, energy_deviation_rk4, color="red")
    axes[1,0].plot(timestamps, initial_energy_rk4, linestyle='--', color='black')
    axes[1,0].set_xlabel("Time (days)")
    axes[1,0].set_ylabel("Energy deviation from the initial energy value")
    axes[1,0].set_title("Relative Energy Deviation - RK4")
    axes[1,0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[1,0].grid()
    
    axes[0,1].plot(timestamps, energy_deviation_frog, color="green")
    axes[0,1].plot(timestamps, initial_energy_frog, linestyle='--', color='black')
    axes[0,1].set_xlabel("Time (days)")
    axes[0,1].set_ylabel("Energy deviation from the initial energy value")
    axes[0,1].set_title("Relative Energy Deviation - Leapfrog")
    axes[0,1].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[0,1].grid()
    
    axes[1,1].plot(timestamps, energy_deviation_forest, color="orange")
    axes[1,1].plot(timestamps, initial_energy_forest, linestyle='--', color='black')
    axes[1,1].set_xlabel("Time (days)")
    axes[1,1].set_ylabel("Energy deviation from the initial energy value")
    axes[1,1].set_title("Relative Energy Deviation - Random Forest Regression")
    axes[1,1].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[1,1].grid()

    plt.tight_layout
    plt.show()
    
def momentum_comp(x_kep, y_kep, vx_kep, vy_kep, x_rk4, y_rk4, vx_rk4, vy_rk4, x_frog, y_frog, vx_frog, vy_frog, x_forest, y_forest, vx_forest, vy_forest, timestamps):
    
    #kepler
    energy_deviation_kep, initial_energy_kep, momentum_deviation_kep, initial_momentum_kep = deviations(x_kep, y_kep, vx_kep, vy_kep, timestamps)
    
    #rk4
    energy_deviation_rk4, initial_energy_rk4, momentum_deviation_rk4, initial_momentum_rk4 = deviations(x_rk4, y_rk4, vx_rk4, vy_rk4, timestamps)
    
    #leapfrog
    energy_deviation_frog, initial_energy_frog, momentum_deviation_frog, initial_momentum_frog = deviations(x_frog, y_frog, vx_frog, vy_frog, timestamps)
    
    #random forest regression
    energy_deviation_forest, initial_energy_forest, momentum_deviation_forest, initial_momentum_forest = deviations(x_forest, y_forest, vx_forest, vy_forest, timestamps)
    
            
    #plots for comparison
    fig, axes = plt.subplots(2, 2, figsize = (10,8), sharex=True)
    
    axes[0,0].plot(timestamps, momentum_deviation_kep, color="blue")
    axes[0,0].plot(timestamps, initial_momentum_kep, linestyle='--', color='black')
    axes[0,0].set_xlabel("Time (days)")
    axes[0,0].set_ylabel("Momentum deviation from the initial momentum value")
    axes[0,0].set_title("Relative Momentum Deviation - Kepler")
    axes[0,0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[0,0].grid()
    
    axes[1,0].plot(timestamps, momentum_deviation_rk4, color="red")
    axes[1,0].plot(timestamps, initial_momentum_rk4, linestyle='--', color='black')
    axes[1,0].set_xlabel("Time (days)")
    axes[1,0].set_ylabel("Momentum deviation from the initial momentum value")
    axes[1,0].set_title("Relative Momentum Deviation - RK4")
    axes[1,0].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[1,0].grid()
    
    axes[0,1].plot(timestamps, momentum_deviation_frog, color="green")
    axes[0,1].plot(timestamps, initial_momentum_frog, linestyle='--', color='black')
    axes[0,1].set_xlabel("Time (days)")
    axes[0,1].set_ylabel("Momentum deviation from the initial momentum value")
    axes[0,1].set_title("Relative Momentum Deviation - Leapfrog")
    axes[0,1].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[0,1].grid()
    
    axes[1,1].plot(timestamps, momentum_deviation_forest, color="orange")
    axes[1,1].plot(timestamps, initial_momentum_forest, linestyle='--', color='black')
    axes[1,1].set_xlabel("Time (days)")
    axes[1,1].set_ylabel("Momentum deviation from the initial momentum value")
    axes[1,1].set_title("Relative Momentum Deviation - Random Forest Regression")
    axes[1,1].set_ylim(energy_values[0] - 0.00001, energy_values[0] + 0.00001)
    axes[1,1].grid()

    plt.tight_layout
    plt.show()
