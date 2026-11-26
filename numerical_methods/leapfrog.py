import config
from config import GM_sun
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import pandas as pd
from scipy.optimize import brentq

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

    # pack together the acceleration components
    a = np.hstack((ax, ay, az))
    return a



#test position at 1 au along the x axis
pos = np.array([[1.0, 0.0, 0.0]])
acc = getAcc(pos, GM_sun)
print(acc)  # au/day^2



