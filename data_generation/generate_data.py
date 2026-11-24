# libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config

# equations i'm using as a reference https://app.notion.com/p/numerical-references-422f22e9952a807fa5a5e853009f9e41?source=copy_link

rng = np.random.default_rng(config.random_seed) # currently using set seed for testing

def generate_parameters(rng):
    '''
    Generates random orbital parameters of an asteroid
    Uses the given ranges defined in config.py

    Returns: a, e, omega, M0
        a: semi-major axis (au)
        e: eccentricity
        omega: argument of perihelion (rad)
        M0: mean anomaly (rad)
    '''

    a = rng.uniform(low = config.a_min, high = config.a_max) # semi-major axis (au)
    e = rng.uniform(low = config.e_min, high = config.e_max) # eccentricity
    omega = rng.uniform(low = 0, high = 2*np.pi) # argument of perihelion (rad)
    M0 = rng.uniform(low = 0, high = 2*np.pi) # mean anomaly (rad)

    return a, e, omega, M0


def mean_motion(a):
    '''
    Calculates the mean motion of an asteroid
    
    Parameters: a
        a: semi-major axis (au)

    Returns: n
        n: mean motion (rad/day)
    '''
    n = np.sqrt(config.GM_sun / (a**3)) # mean motion (rad/day)
    return n


def mean_anomaly(M0, n, t):
    '''
    Calculates the mean anomaly of an asteroid at time t

    Parameters: M0, n, t
        M0: mean anomaly at t=0 (rad)
        n: mean motion (rad/day)
        t: time (days)

    Returns: M
        M: mean anomaly at time t (rad)
    '''

    M = M0 + n*t # mean anomaly (rad)
    return M


def solve_kepler(M, e, tolerance=1e-6): # newton raphson method to solve for E
    '''
    Solves Kepler's equation for the eccentric anomaly E using Newton Raphson iteration

    Parameters: M, e, tolerance
        M: mean anomaly (rad)
        e: eccentricity
        tolerance: convergence within the given tolerance

    Returns: E
        E: eccentric anomaly (rad)
    '''

    E = M # initial guess, near circular orbits
    error = np.inf # guarantees the while loop runs once, then error is updated in loop

    while error > tolerance: # keeps going until the error is within tolerance
        kepler_eq = E - e*np.sin(E) - M
        kepler_deriv = 1 - e*np.cos(E)

        E_new = E - (kepler_eq / kepler_deriv)

        error = np.abs(E_new - E) # update error (difference between new and old E)
        E = E_new

    return E


def calculate_position(a, e, E):
    '''
    Calculates the position of an asteroid in its orbit at a given E
    
    Parameters: a, e, E
        a: semi-major axis (au)
        e: eccentricity
        E: eccentric anomaly (rad)
        
    Returns: x_prime, y_prime
        x_prime: x position in orbital plane (au)
        y_prime: y position in orbital plane (au)
    '''

    x_prime = a * (np.cos(E) - e)
    y_prime = a * np.sqrt(1 - e**2) * np.sin(E)

    return x_prime, y_prime

def calculate_velocities(a, e, E, n):
    '''
    Calculates the velocity of an asteroid in its orbit at a given E

    Parameters: a, e, E
        a: semi-major axis (au)
        e: eccentricity
        E: eccentric anomaly (rad)
        n: n: mean motion (rad/day)

    Returns: vx_prime, vy_prime
        vx_prime: x velocity in orbital plane (au/day)
        vy_prime: y velocity in orbital plane (au/day)
    '''

    vx_prime = -(a*n)*(np.sin(E) / (1 - e*np.cos(E)))
    vy_prime = a*n * np.sqrt(1 - e**2) * (np.cos(E) / (1 - e*np.cos(E)))

    return vx_prime, vy_prime

def rotate_coords(x_prime, y_prime, vx_prime, vy_prime, omega):
    '''
    Rotates the coordinates using omega (heliocentric reference frame)

    Parameters: x_prime, y_prime, vx_prime, vy_prime, omega
        x_prime: x position in orbital plane (au)
        y_prime: y position in orbital plane (au)
        vx_prime: x velocity in orbital plane (au/day)
        vy_prime: y velocity in orbital plane (au/day)
        omeaga: argument of perihelion (rad)

    Returns: x, y, vx, vy
        x: x position (au)
        y: y position (au)
        vx: x velocity (au/day)
        vy: y velocity (au/day)
    '''

    x = (x_prime * np.cos(omega)) - (y_prime * np.sin(omega))
    y = (x_prime * np.sin(omega)) + (y_prime * np.cos(omega))

    vx = (vx_prime * np.cos(omega)) - (vy_prime * np.sin(omega))
    vy = (vx_prime * np.sin(omega)) + (vy_prime * np.cos(omega))

    return x, y, vx, vy


def calculate_state(a, e, omega, M0, t):
    '''
    Calculates the orbital state at a given timestamp. One asteroid, one timestamp.

    Parameters: a, e, omega, M0, t
        a: semi-major axis (au)
        e: eccentricity
        omega: argument of perihelion (rad)
        M0: mean anomaly (rad)
        t: timestamp (days)

    Returns: x, y, vx, vy
        x: x position (au)
        y: y position (au)
        vx: x velocity (au/day)
        vy: y velocity (au/day)
    '''

    # mean motion
    n = mean_motion(a)

    # mean anomaly
    M = mean_anomaly(M0, n, t)

    # solve Kepler's equation
    E = solve_kepler(M, e)

    # calculate positions in orbital plane
    x_prime, y_prime = calculate_position(a, e, E)

    # calculate velocities in oribitl plane
    vx_prime, vy_prime = calculate_velocities(a, e, E, n)

    # rotate velocities and positions (heliocentric)
    x, y, vx, vy = rotate_coords(x_prime, y_prime, vx_prime, vy_prime, omega)

    return x, y, vx, vy

