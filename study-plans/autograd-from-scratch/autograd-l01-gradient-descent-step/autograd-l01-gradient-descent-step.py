import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    
    values = np.asarray(values, dtype="float64")
    gradients = np.asarray(gradients, dtype="float64")

    updates = gradients * -learning_rate

    return (values + updates, sum(gradients * updates))
    