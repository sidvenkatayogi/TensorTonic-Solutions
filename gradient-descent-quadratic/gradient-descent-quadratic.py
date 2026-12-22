def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here
    x_t = x0
    for i in range(steps):
        x_grad = a * 2*x_t + b 
        x_t = x_t - lr * x_grad

    return x_t