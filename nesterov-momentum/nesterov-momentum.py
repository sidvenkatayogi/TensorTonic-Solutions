import numpy as np

def nesterov_momentum_step(w: list, v: list, grad: list, lr: float = 0.01, momentum: float = 0.9) -> dict:
    """
    Returns a dictionary with new_w and new_v.
    """
    # Write code here
    w = np.asarray(w, dtype = "float64")
    v = np.asarray(v, dtype = "float64")
    grad = np.asarray(grad, dtype = "float64")

    v = momentum * v + lr * grad
    w = w - v
    
    return {"new_w": w, "new_v": v}