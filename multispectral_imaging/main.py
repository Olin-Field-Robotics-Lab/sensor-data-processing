from h5_processing import *
from ann_regression import train_smc_model
from matplotlib import pyplot as plt

# ANN MODEL
# loading in dataset (REPLACE WITH MULTISPECTRAL DATA)
#url = "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
#column_names = ["MPG", "Cylinders", "Displacement", "Horsepower", "Weight", "Acceleration", "Model Year", "Origin"]

#raw_dataset = pd.read_csv(url, names=column_names, na_values="?", comment="\t", sep=" ", skipinitialspace=True)

# tidy data
#dataset = raw_dataset.copy()
#dataset = dataset.dropna()
#dataset["Origin"] = dataset["Origin"].map({1: "USA", 2: "Europe", 3: "Japan"})
#dataset = pd.get_dummies(dataset, columns=["Origin"], prefix="", prefix_sep="", dtype=float)

dataset = reformat_data(5555)

# train model
train_smc_model(dataset)

# LINEAR MODEL
"""# pcs, pc_weights, train_means = train_PCA(5555, 2)
# print(pc_weights)
# visualize_predictions(5550, pcs, pc_weights, train_means)
weights = find_linear_weights(5555)
apply_weights(300, weights)
print(weights)

wavelengths = [490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190]
plt.figure()
plt.plot(wavelengths, weights, 'k-', linewidth=1)
plt.plot(490, weights[0], "b.", markersize=10)
plt.plot(560, weights[1], "g.", markersize=10)
plt.plot(wavelengths[2], weights[2], 'r.', markersize=10)
plt.plot(wavelengths[3:8], weights[3:8], ".", markersize=10, color='tomato')
plt.plot(wavelengths[8:], weights[8:], ".", markersize=10, color='lightsalmon')
plt.plot([390, 2290], [0, 0], 'k-', linewidth=0.5)
plt.xlabel('Wavelength (nm)')
plt.ylabel('Weight')
plt.xlim(390, 2290)
plt.title('Linear Weights for Least-Squares Solution')
plt.savefig('graphics/linear_weights.png')"""
