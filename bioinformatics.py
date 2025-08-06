import os
import sys
import math
import csv
import numpy as np
from numpy import trapezoid as trapz
import matplotlib.pyplot as plt


# Opens a .csv file and reads data
# Requires file name as input
# Returns two lists, one for each column
def openfile(my_file):
    with open(my_file) as csv_file:
        csv_reader = csv.reader(csv_file)
        column1 = np.array([])
        column2 = np.array([])
        next(csv_reader)
        for line in csv_reader:
            column1 = np.append(column1, line[0])
            column2 = np.append(column2, line[1])
    return column1, column2


# Requires column2 as input
# Returns a list of thresholds from the input data
def find_thresholds(decision_variable):
    roc_thresholds = np.array([0])
    unique_thresholds = np.unique(decision_variable)
    roc_thresholds = np.append(roc_thresholds, unique_thresholds)
    return roc_thresholds


# Calculates the confusion matrix
# Requires column1 and column2 as inputs
# Requires input of a threshold to which the ratings will be compared
# Returns an array whose elements represent each matrix element
def conf_matrix(boolean, prediction, threshold):
    a, b, c, d = 0, 0, 0, 0
    for i in range(len(prediction)):
        if float(prediction[i]) > float(threshold):
            if float(boolean[i]) == 1:
                a = a + 1  # D+
            else:
                b = b + 1  # D'+
        else:
            if float(boolean[i]) == 1:
                c = c + 1  # D-
            else:
                d = d + 1  # D'-
    matrix = np.array([a, b, c, d])
    return matrix


# Calculates the sensitivity from a given confusion matrix
# Requires a confusion array input in the form of [A, B, C, D]
# Returns the calculated sensitivity value
def sensitivity(conf_matrix_values):
    a = conf_matrix_values[0]
    c = conf_matrix_values[2]
    sens = a / (a + c)
    return sens


# Calculates the specificity from a given confusion matrix
# Requires a confusion array input in the form of [A, B, C, D]
# Returns the calculated specificity value
def specificity(conf_matrix_values):
    b = conf_matrix_values[1]
    d = conf_matrix_values[3]
    spec = d / (b + d)
    return spec


# Calculate the area under the ROC curve
# Requires FPF and TPF as (x, y) inputs
# Returns the area under the curve
def auc(x, y):
    auc_roc = abs(trapz(y, x))
    return auc_roc


# Calculates the points on the ROC curve and plots the curve
# Requires column1 - a numpy array of the truth values (0 or 1)
# Requires column2 - a numpy array of the ratings
# Requires a numpy array of the list of thresholds
# Returns numpy arrays with FPF and TPF
def roc_curve(column1, column2):
    tpf = np.array([1])
    fpf = np.array([1])
    t = find_thresholds(column2)
    for i in range(len(t)):
        confusion_matrix = conf_matrix(column1, column2, t[i])
        fpf = np.append(fpf, 1 - specificity(confusion_matrix))
        tpf = np.append(tpf, sensitivity(confusion_matrix))

    # Calculates the best threshold as the coordinate for which the distance from (0, 1) is the smallest
    distance = np.array([])
    for i in range(len(fpf)):
        distance = np.append(distance, math.sqrt(((fpf[i]) ** 2) + ((1 - tpf[i]) ** 2)))
    best_threshold = float(t[list(distance).index(min(distance)) - 1])

    # Calculates the area under the curve
    auc_roc = auc(fpf, tpf)

    plt.plot(fpf, tpf, linewidth=2.0)
    plt.plot(fpf, tpf, 'bo')
    plt.xlabel('1 - specificity or FPF')
    plt.ylabel('sensitivity or TPF')
    plt.title('ROC Curve')
    plt.grid(True)
    x = fpf[list(distance).index(min(distance))]
    y = tpf[list(distance).index(min(distance))]
    annotation = np.array([x, y])
    plt.annotate('closest point to (0, 1)', xy=(annotation[0], annotation[1]),
                 xytext=(annotation[0] + 0.15, annotation[1] - 0.15),
                 arrowprops=dict(facecolor='red', shrink=0.1), )
    plt.show()

    return best_threshold, auc_roc


# Calculates the accuracy, prevalence, PPV, and NPV from the optimal confusion matrix
# Requires a confusion array input in the form of [A, B, C, D]
# Returns the calculated accuracy, prevalence, PPV, and NPV values
def remaining_optimal_values(conf_matrix_values):
    a = conf_matrix_values[0]
    b = conf_matrix_values[1]
    c = conf_matrix_values[2]
    d = conf_matrix_values[3]
    prev = (a + c) / (a + b + c + d)
    acc = (a + d) / (a + b + c + d)
    ppv = a / (a + b)
    npv = d / (c + d)
    return prev, acc, ppv, npv


# Entry point into the program
# User inputs the name of the .csv file
# .csv file is expected to have "truth" in the first column
# .csv file is expected to have "ratings" in the second column
# Ratings column can be any numerical rating system
# Truth column can be in the form of 0 / 1

# Open the file and get all of the data
file_name = input('Input file name: ')
truth, ratings = openfile(file_name)

# Plot the ROC curve and get the best threshold
optimal_threshold, area = roc_curve(truth, ratings)

# Find everything else at best threshold
optimal_confusion_array = conf_matrix(truth, ratings, optimal_threshold)
optimal_confusion_matrix = np.reshape(optimal_confusion_array, (2, 2))
sensitivity = sensitivity(optimal_confusion_array)
specificity = specificity(optimal_confusion_array)
prevalence, accuracy, pos_prediction_val, neg_prediction_val = remaining_optimal_values(optimal_confusion_array)

# Print results
print("\n", "area = ", round(area, 2), "\n")
print("threshold = ", round(optimal_threshold, 2), "\n")
print("confusion matrix: ", "\n", optimal_confusion_matrix, "\n")
print("prevalence = ", round(prevalence, 2), "\n")
print("accuracy = ", round(accuracy, 2), "\n")
print("sensitivity = ", round(sensitivity, 2), "\n")
print("specificity = ", round(specificity, 2), "\n")
print("positive prediction value (PPV) = ", round(pos_prediction_val, 2), "\n")
print("negative prediction value (NPV) = ", round(neg_prediction_val, 2), "\n")
