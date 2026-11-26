#import config
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib           

#importing data
data = pd.read_csv(r"C:\Users\devai\Documents\Work\Numerical Methods\Group Project\training_data.csv")

#input: initial positions and velocities
#output: new positions and velocities
X = data[["x0", "y0", "vx0", "vy0"]]
Y = data[["x", "y", "vx", "vy"]]

#training the data
rnd_forest = RandomForestRegressor(random_state = 42)
rnd_forest.fit(X, Y)

#saving the random forest model
joblib.dump(rnd_forest, "random_forest_model.joblib")