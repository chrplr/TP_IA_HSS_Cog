"""Exercise 3: XOR in time (Elman 1990, Figure 3)."""
import numpy as np
import matplotlib.pyplot as plt
from elman import init_weights, run, train


def xor_sequence(n_triplets, rng):
    """
    Returns an array of n_triplets * 3 bits, where the third bit of each
    triplet is the XOR of the first two.
    """
    first = rng.integers(0, 2, n_triplets)
    second = rng.integers(0, 2, n_triplets)
    return np.column_stack((first, second, first ^ second)).reshape(-1)


def simulate(seed, n_hidden=8, n_passes=100):
    """
    Trains a network, then tests it on a new sequence.

    Returns
    -------
    bits: array of shape (n_bits,)
        the new sequence
    outputs: array of shape (n_bits - 1,)
        outputs[t] is the prediction of bits[t + 1]
    """
    rng = np.random.default_rng(seed)
    bits = xor_sequence(1000, rng).reshape(-1, 1).astype(float)
    W, V = init_weights(1, n_hidden, 1, rng)
    train(bits[:-1], bits[1:], W, V, n_passes=n_passes)

    test = xor_sequence(1200, rng)
    _, Y = run(test[:-1].reshape(-1, 1).astype(float), W, V)
    return test, Y[:, 0]


if __name__ == '__main__':
    bits, outputs = simulate(seed=0)
    errors = bits[1:] - outputs

    # position[t]: place, in its triplet, of the bit predicted by outputs[t]
    position = np.arange(1, len(bits)) % 3 + 1
    # XOR of the last two bits seen when computing outputs[t] (for t >= 1)
    last_xor = bits[:-2] ^ bits[1:-1]
    for p in (1, 2, 3):
        rmse = np.sqrt(np.mean(errors[position == p] ** 2))
        means = [outputs[1:][(position[1:] == p) & (last_xor == v)].mean()
                 for v in (0, 1)]
        print(f"bit {p} of the triplets: RMS error {rmse:.2f}, mean output "
              f"{means[0]:.2f} if last XOR = 0, {means[1]:.2f} if last XOR = 1")

    # Average the squared error over successive windows of 12 predictions.
    # errors[0] is about the *second* bit of the sequence.
    n = len(errors) // 12 * 12
    rmse = np.sqrt(np.mean(errors[:n].reshape(-1, 12) ** 2, axis=0))
    print("RMS error for 12 successive predictions", rmse.round(2))

    steps = np.arange(2, 14)
    plt.plot(steps, rmse, 'o-')
    plt.axhline(0.5, linestyle=':', color='gray',
                label="always answering 0.5")
    plt.legend(loc='lower right')
    plt.xticks(steps)
    plt.xlabel("Position of the predicted bit (3, 6, 9 and 12 are XORs)")
    plt.ylabel("Root mean squared error")
    plt.ylim(0, 0.65)
    plt.show()
