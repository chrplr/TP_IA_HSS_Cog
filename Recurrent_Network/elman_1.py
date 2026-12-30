"""Exercise 1: the forward pass."""
import numpy as np
from elman import forward, run

W = np.array([[4., 3., 0., -2.],     # from: input, context 1, context 2, bias
              [-4., 0., 3., 2.]])
V = np.array([[2., -2., 0.]])        # from: hidden 1, hidden 2, bias

if __name__ == '__main__':
    hidden, y = forward(np.array([1.]), np.array([0.5, 0.5]), W, V)
    print("one time step: hidden", hidden.round(3), "output", y.round(3))

    # The same input three times, then another one
    X = np.array([[1.], [1.], [1.], [0.]])
    H, Y = run(X, W, V)
    for t in range(len(X)):
        print(f"t={t} input {X[t]} hidden {H[t].round(3)} output {Y[t].round(3)}")
