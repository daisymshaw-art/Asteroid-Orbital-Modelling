#imports
import config  
import numpy as np  
import pandas as pd  
from sklearn.ensemble import RandomForestRegressor  
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score 
import joblib              

#importing data  
training_data = pd.read_csv('datasets/training_data.csv')  

#validating, may need to move a few things  
#using daisy's splitting function but changing it to just my dataset  
def splitting_dataset(asteroid_df, training_split, rng):  
    '''  
    Splits dataset into training data and validating data with a 80:20 split  

    Parameters:
        asteroid_df: datafile of asteroids
        training_split: fraction of data that will be trained
        rng: random number generator

    Returns
        training_data: data that will be used to train the random forest
        validating_data: data that will be used to validate the random forest
    '''  

    #gets unique asteroid ids and shuffles  
    asteroid_ids = asteroid_df["asteroid_id"].unique()  
    asteroid_ids = rng.permutation(asteroid_ids)  

    #calculates training size  
    number_asteroids = len(asteroid_ids)  
    num_training = int(number_asteroids * training_split)

    #setting training ids and validating ids so all data matches each asteroid
    training_ids = asteroid_ids[:num_training]  
    validating_ids = asteroid_ids[num_training:]  

    training_data = asteroid_df[asteroid_df["asteroid_id"].isin(training_ids)].copy()  
    validating_data = asteroid_df[asteroid_df["asteroid_id"].isin(validating_ids)].copy()  

    return training_data, validating_data  

#uses the rng from the config file so all rngs match
rng = np.random.default_rng(config.random_seed)  

#splitting the data  
X_train_data, X_val_data = splitting_dataset(training_data, 0.8, rng) 

#setting training and validating data
X_train = X_train_data[["x0", "y0", "vx0", "vy0", "t"]]  
Y_train = X_train_data[["x", "y", "vx", "vy"]]  

X_val = X_val_data[["x0", "y0", "vx0", "vy0", "t"]]  
Y_val = X_val_data[["x", "y", "vx", "vy"]]  

#generating the random forest and fitting it with the training data
rnd_forest = RandomForestRegressor(n_estimators = 200, max_depth = None, min_samples_split = 2, min_samples_leaf = 1, max_features = 'sqrt', random_state = config.random_seed)  
rnd_forest.fit(X_train, Y_train)  
print("Parameters being tested:")
print(rnd_forest.get_params())

#saving the random forest model in a joblib file
joblib.dump(rnd_forest, "random_forest_model.joblib")  

#using predictings from the validating data to optimise by changing the values of the hyperparameters
#want high R2 score and low errors
Y_predict = rnd_forest.predict(X_val)
print("Mean Absolute Error:", mean_absolute_error(Y_val, Y_predict)) 
print("R^2 Score:", r2_score(Y_val, Y_predict))
print("Mean Squared Error:", mean_squared_error(Y_val, Y_predict)) 
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(Y_val, Y_predict))) 