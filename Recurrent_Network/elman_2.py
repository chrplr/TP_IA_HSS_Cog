"""Exercise 2: learning to predict the next symbol of a repeating sequence."""
import numpy as np
import matplotlib.pyplot as plt
from elman import init_weights, one_hot, run, softmax, train

if __name__ == '__main__':
    sequence = "abac" * 100
    alphabet = "abc"
    codes = one_hot(sequence, alphabet)
    X, T = codes[:-1], codes[1:]     # the target is simply the next input

    rng = np.random.default_rng(0)
    W, V = init_weights(n_in=3, n_hidden=10, n_out=3, rng=rng)
    errors = train(X, T, W, V, softmax, lr=0.3, n_passes=60)

    _, Y = run(X, W, V, softmax)
    print("probability given to each possible next symbol")
    for t in range(8, 16):
        probas = "  ".join(f"{s}: {p:.2f}" for s, p in zip(alphabet, Y[t]))
        print(f"input {sequence[t]}  ->  {probas}   (next: {sequence[t + 1]})")

    plt.plot(np.arange(1, len(errors) + 1), errors)
    plt.xlabel("Pass through the sequence")
    plt.ylabel("Root mean squared error")
    plt.ylim(bottom=0)
    plt.show()
