# Asteroid-Orbital-Modelling

This project looks at using and comparing different numerical methods for calculating near-circular orbits of asteroids around the Sun. We look at using the fourth-order Runge-Kutta (RK4) method, the leapfrog method, and random forest regression using synthetic data.

### Running our code

The results from the project can be got from running the main.py file. Any extra plots can be got from the individual testing files in the various folders.
In the terminal:
    Windows: python -m main
    Mac: python3 -m main

The following datasets are generated in main and will be put into the datasets folder:
- comparison_data.csv should never be shown to the machine learning until the final main file is ran.
- training_data.csv is the dataset used for training the machine learning.
- testing_data.csv is the dataset used for testing the machine learning and should not be shown to it prior to testing.
- synthetic_data.csv is a copy of the whole dataset for backup.

### Contributions

Deryn Ainsworth - Implementing and optimising the random forest regression model, final error analysis
Faye Davidson - Testing and analysis of the random forest regression model
Louise Luker - Scientific background research, energy and momentum conservation
Alex Radrizzani Pinero - Leapfrog implementation, final comparison plots
Daisy Shaw - Generating the synthetic dataset, RK4 implementation, final compilation in main.py

## Background Information

### Asteroid Orbits

Most asteroids orbit the Sun in the asteroid belt between Mars and Jupiter. Some, called near-Earth asteroids, pass much closer to Earth. In this project, we look at ones that would be classed as near-Earth asteroids which orbit with a perihelion distance q of less than 1.3 AU. Since the orbits we are looking at are near-circular (e is close to zero), we can approximate q to the semi-major axis as $q=a(1-e)$. This gave us a maximum a value of 1.3 AU when generating the simulation data.

Modelling asteroid orbits is important for many real world applications. Being able to model the path of an asteroid allows us to see if it will collide with the Earth, allowing for planetary defenses to be used, as well as seeing if they will collide with any objects in orbit around the Earth. It also allows us to better plan space missions that travel even further, as we can check that a panned mission will not intersect with an asteroid. A more accurate model will be far better for all of these applications.

### Assumptions

The models in this project follow many assumptions. We assume:
- The Sun provides the only gravitational influence on the asteroids
- The Sun is stationary
- The asteroids have a near circular orbit ( $0 \le e \le 0.1$ )
- The asteroids only move in the x-y plane
- The asteroids have negligible mass
- No forces other than gravity act on the asteroids

These assumptions make the model relatively simple, however they do give a good starting point for making more detailed and realistic models in the future which would be needed to calculate accurate orbits for real-life asteroids.

### Fourth-Order Runge-Kutta (RK4)

RK4 is a common numerical method for approximating first order differentials of the form:

$$
\frac{dy(t)}{dt} = y'(t) = f(y(t), t)~~~~~~~with ~~ y(t_0) = y_0
$$

The RK4 method finds the slope for different sections of the slope within the timestep, then uses a weighted sum of these to get the final estimate for the differential. The sections are calculated by:

$$k_1 = f(y_0, t_0)$$
$$k_2 = f(y_0 + k_1\frac{h}{2} , t_0 + \frac{h}{2} )$$
$$k_3 = f(y_0 + k_2\frac{h}{2} , t_0 + \frac{h}{2} )$$
$$k_4 = f(y_0+k_3 h, t_0 + h)$$

The weighted sum which gives the final estimate is:

$$
y(t_0 + h) = y_0 + (\frac{1}{6}k_1 + \frac{1}{3}k_2 + \frac{1}{3}k_3 + \frac{1}{6}k_4 )h
$$

The RK4 method is more accurate than lower order Runge-Kutta methods as there are more estimates for the slope within it.

### Leapfrog Integration

Leapfrog integration is a numerical method for integrating differential equations of the form:

$$
\dot{v} = \frac{dv}{dt} = a ~~~~~~~~~~~ \dot{x} = \frac{dx}{dt} = v
$$

We use the 'kick-drift-kick' form of leapfrog integration, where v is calculated halfway through the timestep (kick), x is calculated using this v (drift), the accleration is then updated with this new information, and then v is updated to a value at the end of the timestep (kick). The equations are:

$$v_{i + \frac{1}{2} } = v_i + \frac{1}{2} a_i \Delta t$$
$$x_{i+1} = x_i + v_{i + \frac{1}{2} } \Delta t$$
$$v{i+1} = v_{i + \frac{1}{2} } + \frac{1}{2} a_{i+1} \Delta t$$

This is used as it is a symplectic integrator implying that it conserves energy, with other methods, such as RK4, letting the system drift over time.

### Random Forest Regression

The random forest model ​uses multiple decision trees to predict the future positions and velocities of asteroids​. This project uses a random forest regression model as the data is continuous

### Theoretical Comparison

The main difference between RK4 and leapfrog integrators is that leapfrog is symplectic and RK4 is not. In the short-term, RK4 is more accurate as it samples four times per step. However, as time goes on the energy in the system can drift. Although the four steps make it far more accurate, it costs more somputationally. This makes RK4 good for shorter simulations, or ones with non-conservative forces. Since leapfrog is symplectic, energy is conserved making it a good choice for a longer system, like ours. RK4 is more accurate in the short-term, however leapfrog is better for systems like ours than run over a long time and have bounded energy.




