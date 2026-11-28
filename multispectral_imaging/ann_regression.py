from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# format numpy outputs
np.set_printoptions(precision=3, suppress=True)

# check tf version
print("Tensorflow version:", tf.__version__)


# loading in dataset (REPLACE WITH MULTISPECTRAL DATA)
url = "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
column_names = ["MPG", "Cylinders", "Displacement", "Horsepower", "Weight", "Acceleration", "Model Year", "Origin"]

raw_dataset = pd.read_csv(url, names=column_names, na_values="?", comment="\t", sep=" ", skipinitialspace=True)

# tidy data
dataset = raw_dataset.copy()
dataset = dataset.dropna()
dataset["Origin"] = dataset["Origin"].map({1: "USA", 2: "Europe", 3: "Japan"})
dataset = pd.get_dummies(dataset, columns=["Origin"], prefix="", prefix_sep="", dtype=float)

# split into train and test sets
train_dataset = dataset.sample(frac=0.8, random_state=0)
test_dataset = dataset.drop(train_dataset.index)

# separate out target label (to be predicted)
train_features = train_dataset.copy()
test_features = test_dataset.copy()

train_labels = train_features.pop("MPG")
test_labels = test_features.pop("MPG")

# create normalization layer
normalizer = tf.keras.layers.Normalization(axis=-1)

# fit normalizer to data
normalizer.adapt(np.array(train_features))

# function for building neural network w/ 3 layers
def build_and_compile_model(norm):
    model = keras.Sequential([
        norm,
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(1),
    ])

    model.compile(loss="mean_absolute_error", optimizer=tf.keras.optimizers.Adam(0.001))
    return model

# build model
dnn_model = build_and_compile_model(normalizer)

# train model and write data
history = dnn_model.fit(
    train_features,
    train_labels,
    validation_split=0.2,
    verbose=0, epochs=100)

# test model
test_results = dnn_model.evaluate(test_features, test_labels, verbose=0)
print(test_results)

# predict with model
test_predictions = dnn_model.predict(test_features).flatten()

# save model
#dnn_model.save("dnn_model_test.keras")
