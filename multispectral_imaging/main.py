from load_data import *
from ann_regression import train_smc_model

# train model
dataset = load_hydresgeo()
train_smc_model(dataset, "soil_moisture", "./model.keras")
