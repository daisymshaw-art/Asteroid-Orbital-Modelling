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