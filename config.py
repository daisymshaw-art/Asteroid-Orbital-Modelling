# physical constants

# solar gravitational parameter
# source: NASA JPL Astrodynamic Parameters
# https://ssd.jpl.nasa.gov/astro_par.html

GM_sun_SI = 1.32712440041279419e+20  # m^3/s^2
day = 86400.0  # s
au = 149597870700 # m

# conversion to au^3/day^2
GM_sun = (GM_sun_SI * day**2) / au**3  # au^3/day^2 

# --------------------------------------------------------------------------------------------------------------------------------------

# my justifcations for the below params: https://app.notion.com/p/numerical-references-422f22e9952a807fa5a5e853009f9e41?source=copy_link

# orbital parameter ranges
# semi-major axis (au) 
a_min = 0.8 # based on venus semi major axis
a_max = 1.3 # see NEO definition and q = a(1 - e)

# eccentricity (near-circular orbits)
e_min = 0.0
e_max = 0.1

# simualtion duration (days)
duration = 550 # calculated by hand with  T = 2*pi*sqrt(a^3/GM_sun) and a = 1.3 au (541 for longest orbit of 1.3 au)
sampling_interval = 1

# dataset
num_asteroids = 100 # prototype
training_split = 0.8
test_split = 0.2

random_seed = 42

