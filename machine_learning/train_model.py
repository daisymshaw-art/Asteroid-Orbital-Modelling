import config
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib           

#importing data
data = pd.read_csv("datasets/training_data.csv")

#input: initial positions and velocities
#output: new positions and velocities
X = data[["x0", "y0", "vx0", "vy0", "t"]]
Y = data[["x", "y", "vx", "vy"]]

#training the data
rnd_forest = RandomForestRegressor(config.random_seed)
rnd_forest.fit(X, Y)

#saving the random forest model
joblib.dump(rnd_forest, "random_forest_model.joblib")