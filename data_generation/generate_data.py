# libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config

# equations i'm using as a reference https://app.notion.com/p/numerical-references-422f22e9952a807fa5a5e853009f9e41?source=copy_link

def generate_parameters(rng):
    '''
    Generates random orbital parameters of an asteroid
    Uses the given ranges defined in config.py

    Parameters: rng
        rng: random number generator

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
    In the asteroids own coordinate system. Each asteroid has it's own individually aligned axis. 
    Perihelion always aligned with x.
    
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
    In the asteroids own coordinate system. Each asteroid has it's own individually aligned axis.
    Perihelion always aligned with x.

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
    Need all asteroids to be described with a shared coordinate system / same reference frame.
    Orients perhihelion according to omega.

    Parameters: x_prime, y_prime, vx_prime, vy_prime, omega
        x_prime: x position in orbital plane (au)
        y_prime: y position in orbital plane (au)
        vx_prime: x velocity in orbital plane (au/day)
        vy_prime: y velocity in orbital plane (au/day)
        omega: argument of perihelion (rad)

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

# ----------------------------------------------------------------------------------------------------------

# implemening the code to calculate trajectories

def generate_trajectory(asteroid_id, a, e, omega, M0, timestamps):
    '''
    Generates the trajectory of one asteroid.
    Calculates x, y, vx, vy at 551 timestamps.

    Parameters: asteroid_id, a, e, omega, M0, timestamps
        asteroid_id: ID number of a given asteroid
        a: semi-major axis of asteroid (au)
        e: eccentricity of asteroid
        omega: argument of perihelion of asteroid (rad)
        M0: mean anomaly of asteroid (rad)
        timestamps: range of timestamps 0-550 (day)

    Returns: trajectory
    trajectory: list of dictionaries of the orbital parameters, the intial parameters, and the calculated orbital state
                at each timestamp for one asteroid
    '''

    trajectory = []

    for t in timestamps:
        x, y, vx, vy = calculate_state(a, e, omega, M0, t)

        # store initial parameters
        if t == 0:
            x0 = x
            y0 = y 
            vx0 = vx
            vy0 = vy

        # dataset row, defined with a dictionary
        row = {
            "asteroid_id": asteroid_id,
            "a": a,
            "e": e,
            "omega": omega,
            "M0": M0,
            "x0": x0,
            "y0": y0,
            "vx0": vx0,
            "vy0": vy0,
            "t": t,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy
        }

        # store row
        trajectory.append(row)

    return trajectory


def generate_dataset(num_asteroids, timestamps, rng):
    '''
    Generates a dataset by repeating the trajectory calculations for 1000 randomly generated asteroids.

    Parameters: num_asteroids, timestamps, rng
        num_asteroids: the number of asteroids to generate
        timestamps: range of timestamps 0-550 (day)
        rng: random number generator

    Returns: asteroid_df
        asteroid_df: pandas DataFrame containing all asteroid trajectories

    '''
    dataset = []

    # loop through every asteroid, num_asteroids as asteroid_id values
    for asteroid_id in range(num_asteroids):
        a, e, omega, M0 = generate_parameters(rng)

        trajectory = generate_trajectory(asteroid_id, a, e, omega, M0, timestamps)
        dataset.extend(trajectory) # merges the list of dictionaries, adds trajectory to the dataset

    # convert into a pandas dataframe
    asteroid_df = pd.DataFrame(dataset)

    return asteroid_df


def split_dataset(asteroid_df, training_split, rng):
    '''
    Splits the dataset into training data, testing data, and one asteroid kept for an unseen comparison

    Parameters: asteroid_df, training_split, rng
        asteroid_df: pandas DataFrame containing all asteroid trajectories
        training_split: the proportion of the dataset used for training
        rng: random number generator (to reproduce the shuffled split)

    Returns: training_data, testing_data, comparison_data
        training_data: the data that will be used to train the ML model (800 asteroids)
        testing_data: the data that will be used to test the ML model (199 asteroids)
        comparison data: one asteroid trajectory dataframe that will be used to compare the
                         rk4, leapfrog, and ML models against an unseen asteroid trajectory
    '''

    # get all asteroid_ids
    asteroid_ids = asteroid_df["asteroid_id"].unique() #1, 2, 3, ..., 998, 999

    # need to isolate and remove the comparison asteroid
    comparison_id = asteroid_ids[0] # using the first asteroid as the comparison
    remaining_ids = asteroid_ids[asteroid_ids != comparison_id] # masks the asteroid ids by only retaining ids that are not equal to the comparison id

    # randomly shuffle the remaining ids before they are allocated for testing / training 
    rng.shuffle(remaining_ids)

    # calcualte number of asteroids in training split
    number_asteroids = len(asteroid_ids)
    num_training = int(number_asteroids * training_split) # multiplies the number of asteroids by the training percentage for the number of training asteroids

    # slice the remaing_ids array to get the training /testing ids
    training_ids = remaining_ids[:num_training] # the first x ids from the array, where x is the number of training asteroids
    testing_ids = remaining_ids[num_training:] # takes all of the ids after the xth id, so the remaining are used for testing

    # create the datasets
    training_data = asteroid_df[asteroid_df["asteroid_id"].isin(training_ids)].copy() # if the asteroid id is within training_ids, copy all rows with that id into training_data
    testing_data = asteroid_df[asteroid_df["asteroid_id"].isin(testing_ids)].copy()

    comparison_data = asteroid_df[asteroid_df["asteroid_id"] == comparison_id].copy() # copys the rows for the comparison asteroid trajectory into comparison_data

    return training_data, testing_data, comparison_data


# simulate the full dataset!!
def main():
    '''
    Generates a full asteroid dataset containing 1000 asteroids by randomly generating initial parameters
    Uses Keplerian equations to calculate the trajectories 
    Splits the dataset into training/testing/comparison datasets --> 800/199/1
    '''

    # random number generator
    rng = np.random.default_rng(config.random_seed) # using set seed for reproductability 

    # define the timestamps
    timestamps = np.arange(0, config.duration + config.sampling_interval, config.sampling_interval) # generates 0, 1, 2, ..., 549, 550 ( + interval makes sure timestamps go to 550)

    # generate complete dataset
    asteroid_df = generate_dataset(config.num_asteroids, timestamps, rng)

    # quick checks
    print(asteroid_df.head())
    print()
    print(asteroid_df.tail())
    print(f"Dataset Shape: {asteroid_df.shape}")

    # splitting the dataset
    training_data, testing_data, comparison_data = split_dataset(asteroid_df, config.training_split, rng)

    # quick checks
    print()
    print(f"Training Dataset Shape: {training_data.shape}") # 800 * 551 =  440,800
    print(f"Testing Dataset Shape: {testing_data.shape}") # 199 * 551 = 109,649
    print(f"Comparison Dataset Shape: {comparison_data.shape}") # 1 * 551 = 551

    # converting the dataframes to csv
    asteroid_df.to_csv("datasets/synthetic_data.csv", index=False)
    training_data.to_csv("datasets/training_data.csv", index=False)
    testing_data.to_csv("datasets/testing_data.csv", index=False)
    comparison_data.to_csv("datasets/comparison_data.csv", index=False)

if __name__ == "__main__":
    main()
