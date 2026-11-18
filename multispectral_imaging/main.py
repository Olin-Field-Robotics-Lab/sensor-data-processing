from h5_processing import *

#pcs, pc_weights, train_means = train_PCA(5555, 2)
#print(pc_weights)
#visualize_predictions(5550, pcs, pc_weights, train_means)
weights = find_linear_weights(5555)
apply_weights(5505, weights)