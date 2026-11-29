import h5py
from math import sqrt
import numpy as np
from numpy.linalg import matmul, eig, lstsq, norm
import pandas as pd
from matplotlib import pyplot as plt
from h5_helpers import *

def reformat_data(img_num):
    """
    Switch data from images to pandas df
    """
    data_path = "data/dataset.h5"
    with h5py.File(data_path, "r") as data:
        # reformat image to matrix of size pixels*wavelengths
        image = data["train"]["sentinel2"]["06_june_2019"][img_num]
        image_mat = reformat_image(image)

        # reformat labels to column vector
        labels = data["train"]["labels"]["field"][img_num]
        labels_mat = reformat_labels(labels)

        # put data into dataframe
        wavelengths = [490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190]
        columns = [str(wavelength) + 'nm' for wavelength in wavelengths]
        df = pd.DataFrame(image_mat, columns=columns)
        df['SMC'] = labels_mat

        # drop rows with no SMC measurement
        df = df[df.SMC != 6]

        return df


def find_linear_weights(img_num):
    data_path = "data/dataset.h5"

    with h5py.File(data_path, "r") as data:
        # reformat image to matrix of size pixels*wavelengths
        image = data["train"]["sentinel2"]["06_june_2019"][img_num]
        image_mat = reformat_image(image)

        # reformat labels to column vector
        labels = data["train"]["labels"]["field"][img_num]
        labels_mat = reformat_labels(labels)

        # use projected data and labels to approximate weights for the data
        weights = lstsq(image_mat, labels_mat)[0]
        return weights


def apply_weights(img_num, weights):
    data_path = "data/dataset.h5"

    with h5py.File(data_path, "r") as data:
        # load rgb image
        image = data["test"]["sentinel2"]["06_june_2019"][img_num]
        rgb_image = np.dstack([image[2-i] for i in range(3)])

        # reformat image to matrix of size pixels*wavelengths
        image_mat = reformat_image(image)

        # predict labels and reformat to visual format
        pred_labels = matmul(image_mat, weights)
        pred_img = pred_labels.reshape(image[0].shape).round()
        pred_img[pred_img > 6] = 6
        pred_img[pred_img < 1] = 1

        # load actual labels
        labels = data["test"]["labels"]["field"][img_num]
        labels_img = flatten_labels(labels)
        print(sum(sum((pred_img - labels_img)**2))/labels_img.size)

        # visualize predicted and actual labels
        plt.figure()
        plt.subplot(1,3,1)
        plt.imshow(rgb_image)
        plt.title('RGB Picture')
        plt.xticks([])
        plt.yticks([])

        plt.subplot(1, 3, 2)
        plt.imshow(labels_img)
        plt.title("Labels")
        plt.xticks([])
        plt.yticks([])

        plt.subplot(1, 3, 3)
        plt.imshow(pred_img)
        plt.title("Predicted")
        plt.xticks([])
        plt.yticks([])
        
        plt.savefig("graphics/lstsq_test.png")


def train_PCA(img_num, pc_num=-1):
    data_path = "data/dataset.h5"

    with h5py.File(data_path, "r") as data:
        # reformat image to matrix of size pixels*wavelengths
        image = data["train"]["sentinel2"]["06_june_2019"][img_num]
        image_mat = reformat_image(image)

        # find principal components of image data
        pcs, vals = calculate_pc(image_mat, pc_num)
        #visualize_eigenvalues(vals)
        #visualize_PCs(pcs, 2)

        # project data onto principal components
        means = image_mat.mean(axis=0)
        mean_centered = image_mat - means
        projected = matmul(mean_centered, pcs)

        # reformat labels to column vector
        labels = data["train"]["labels"]["field"][img_num]
        labels_mat = reformat_labels(labels)

        # use projected data and labels to approximate weights for the data
        weights = lstsq(projected, labels_mat)[0]
        return pcs, weights, means


def test_PCA(img_num, pcs, weights, means):
    data_path = "data/dataset.h5"

    with h5py.File(data_path, "r") as data:
        # reformat image to matrix of size pixels*wavelengths
        image = data["train"]["sentinel2"]["06_june_2019"][img_num]
        image_mat = reformat_image(image)

        # train-center data and project onto PCs
        image_mat -= means
        projected = matmul(image_mat,pcs)

        # get label estimations
        return matmul(projected, weights)


def visualize_predictions(img_num, pcs, weights, means):
    data_path = "data/dataset.h5"

    with h5py.File(data_path, "r") as data:
        # get actual and predicted labels
        labels = data["train"]["labels"]["field"][img_num]
        labels_img = flatten_labels(labels)
        predictions = test_PCA(img_num, pcs, weights, means).reshape(labels_img.shape)

        # visualize
        plt.figure()
        plt.subplot(1,2,1)
        plt.imshow(labels_img)
        plt.title('Actual')
        plt.subplot(1,2,2)
        plt.imshow(predictions)
        plt.title('Predicted')
        plt.savefig('graphics/pca_test.png')


def evaluate_test(predicted, actual):
    return norm(predicted - actual)


def reformat_image(image):
    return image.reshape((image.shape[0], image.shape[1] * image.shape[2])).transpose()


def reformat_labels(labels):
    labels_flat = flatten_labels(labels)
    return labels_flat.reshape((1,labels_flat.shape[0]*labels_flat.shape[1])).transpose()


def calculate_pc(mat, num=-1):
    # check that num value is possible
    if num == -1:
        num = mat.shape[1]
    elif num > mat.shape[1]:
        raise ValueError("Number of possible principal components is less than number requested")

    # make correlation matrix
    means = mat.mean(axis=0)
    corr_A = (mat - means)/sqrt(mat.shape[0]-1)
    corr_R = matmul(corr_A.transpose(), corr_A)

    # get eigenvalues and eigenvectors
    eigenvalues, eigenvectors = eig(corr_R)
    eigenvalues = eigenvalues.real
    eigenvectors = eigenvectors.real

    # order by decreasing eigenvalue
    indices = sorted(list(range(eigenvalues.shape[0])), key=lambda i: eigenvalues[i])[num-1::-1]
    sorted_eigenvalues = np.array([eigenvalues[idx] for idx in indices])
    sorted_eigenvectors = np.zeros((eigenvectors.shape[0],num))
    for i in range(len(indices)):
        sorted_eigenvectors[:,i] = eigenvectors[:,indices[i]]
    
    # return sorted eigenvectors and eigenvalues as tuple
    return sorted_eigenvectors, sorted_eigenvalues


def visualize_eigenvalues(eigenvalues):
    plt.figure()
    plt.plot(list(range(1,eigenvalues.shape[0]+1)), eigenvalues, '.-')
    plt.title('Eigenvalues')
    plt.ylabel('Eigenvalue')
    plt.xlabel('Principal Component #')
    plt.savefig('graphics/eigenvalues.png')


def visualize_PCs(pcs, num=1):
    plt.figure()
    for i in range(num):
        plt.subplot(1, num, i+1)
        plt.plot(list(range(1,pcs.shape[0]+1)), pcs[:,i], '.-')
        plt.xlim(0.5, 10.5)
        plt.ylim(-0.5, 1)
        plt.title(f"Principal Component {i+1}")
        plt.xlabel("Weight")
        plt.ylabel('Wavelength')
    plt.savefig(f'graphics/principal_components.png')
