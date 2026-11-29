from matplotlib import pyplot as plt
import numpy as np
from tensorflow import keras

def train_smc_model(data):
    """
    Train model fror SMC
    """
    # split into train and test sets
    train_data = data.sample(frac=0.8, random_state=0)
    test_data = data.drop(train_data.index)

    # separate out target label (to be predicted)
    train_features = train_data.copy()
    test_features = test_data.copy()

    train_labels = train_features.pop("SMC")
    test_labels = test_features.pop("SMC")

    # create normalization layer and fit to data
    normalizer = keras.layers.Normalization(axis=-1)
    normalizer.adapt(np.array(train_features))

    # build model
    model = build_and_compile_model(normalizer)

    # train model and write data
    history = model.fit(
        train_features,
        train_labels,
        validation_split=0.2,
        verbose=0, epochs=100)

    # plot loss
    plot_loss(history)

    # get mean absolute error of predictions
    mse = model.evaluate(test_features, test_labels, verbose=0)
    print(f'MSE = {mse}')

    # plot predictions
    plot_predictions(model, test_features, test_labels)

    # save model
    model.save("ann_model_test.keras")
    # load model
    # model = keras.models.load_model('dnn_model_test.keras')


def build_and_compile_model(norm):
    """
    Build neural network model with 3 layers (not trained yet)
    """
    model = keras.Sequential([
        norm,
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1),
    ])

    model.compile(loss="mean_absolute_error", optimizer=keras.optimizers.Adam(0.001))
    return model


def plot_loss(history):
    """
    plot loss over epoch
    """
    plt.figure()
    plt.plot(history.history["loss"], label="loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    #plt.ylim([0, 10])
    plt.xlabel("Epoch")
    plt.ylabel("Error [SMC]")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss.png")


def plot_predictions(model, test_features, test_labels):
    """
    Plot predicted vs true values
    """
    test_predictions = model.predict(test_features).flatten()

    plt.figure()
    plt.axes(aspect="equal")
    plt.scatter(test_labels, test_predictions)
    plt.xlabel("True Values [SMC]")
    plt.ylabel("Predictions [SMC]")
    #lims = [0, 50]
    #plt.xlim(lims)
    #plt.ylim(lims)
    #plt.plot(lims, lims)
    plt.savefig("predictions.png")
