# Asteroid-Orbital-Modelling

This project looks at using and comparing different numerical methods for calculating near-circular orbits of asteroids around the Sun. We look at using the fourth-order Runge-Kutta (RK4) method, the leapfrog method, and random forest regression using synthetic data.

### Asteroid Orbits

Most asteroids orbit the Sun in the asteroid belt between Mars and Jupiter. Some, called near-Earth asteroids, pass much closer to Earth. In this project, we look at ones that would be classed as near-Earth asteroids which orbit with a perihelion distance q of less than 1.3 AU. Since the orbits we are looking at are near-circular (e is close to zero), we can approximate q to the semi-major axis as $q=(1-e)$. This gave us a maximum a value of 1.3 AU when generating the simulation data.

Modelling asteroid orbits is important for many real world applications. Being able to model the path of an asteroid allows us to see if it will collide with the Earth, allowing for planetary defenses to be used, as well as seeing if they will collide with any objects in orbit around the Earth. It also allows us to better plan space missions that travel even further, as we can check that a panned mission will not intersect with an asteroid. A more accurate model will be far better for all of these applications.

### Assumptions

The models in this project follow many assumptions. We assume:
- The Sun provides the only gravitational influence on the asteroids
- The Sun is stationary
- The asteroids have a near circular orbit ( $ 0 \le e \le 0.1 $ )
- The asteroids only move in the x-y plane
- The asteroids have negligible mass
- No forces other than gravity act on the asteroids

These assumptions make the model relatively simple, however they do give a good starting point for making more detailed and realistic models in the future which would be needed to calculate accurate orbits for real-life asteroids.

### Fourth-Order Runge-Kutta (RK4)

Write here about RK4

### Leapfrog Integration

Write about leapfrog

### Random Forest Regression

Write here about ml

### Theoretical Comparison

Write about the comparisons

### Running our code

The final results can be got from running the main.py file.

The generate_data.py file should not be ran again as will create identical data sets. These datasets can be downloaded from the releases. v0.1.0 contains the all four datasets.

comparison_data.csv should never be shown to the machine learning until the final main file is ran.

training_data.csv is the dataset used for training the machine learning.

testing_data.csv is the dataset used for testing the machine learning and should not be shown to it prior to testing.

synthetic_data.csv is a copy of the whole dataset for backup.
