"""Exercise 4: structure in letter sequences (Elman 1990, Figures 4 and 5)."""
import numpy as np
import matplotlib.pyplot as plt
from elman import init_weights, run, train

# Table 1 of the article
features = ["Consonant", "Vowel", "Interrupted", "High", "Back", "Voiced"]
letter_codes = {
    'b': [1, 0, 1, 0, 0, 1],
    'd': [1, 0, 1, 1, 0, 1],
    'g': [1, 0, 1, 0, 1, 1],
    'a': [0, 1, 0, 0, 1, 1],
    'i': [0, 1, 0, 1, 0, 1],
    'u': [0, 1, 0, 1, 1, 1],
}
syllables = ["ba", "dii", "guuu"]


def letter_sequence(n_syllables, rng):
    """Returns a string made of randomly chosen syllables."""
    return "".join(rng.choice(syllables, n_syllables))


def encode(letters):
    return np.array([letter_codes[c] for c in letters], dtype=float)


def simulate(seed, reset_context=False):
    """Trains a network, returns new letters and the errors on each of them."""
    rng = np.random.default_rng(seed)
    codes = encode(letter_sequence(1000, rng))
    W, V = init_weights(6, 20, 6, rng)
    train(codes[:-1], codes[1:], W, V, n_passes=10,
          reset_context=reset_context)

    test_letters = letter_sequence(300, rng)
    test = encode(test_letters)
    _, Y = run(test[:-1], W, V, reset_context=reset_context)
    return test_letters[1:], test[1:] - Y


def rms(errors, axis=None):
    return np.sqrt(np.mean(errors ** 2, axis=axis))


def plot_errors(ax, letters, values, title, ylabel):
    ax.plot(values, 'o-', markersize=3)
    for t, (letter, value) in enumerate(zip(letters, values)):
        ax.annotate(letter, (t, value), xytext=(0, 5),
                    textcoords='offset points', ha='center')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.1)


if __name__ == '__main__':
    for reset_context in (False, True):
        letters, errors = simulate(seed=0, reset_context=reset_context)
        is_consonant = np.array([c in "bdg" for c in letters])
        print("without memory" if reset_context else "with memory")
        print("  RMS error, consonants:", rms(errors[is_consonant]).round(3))
        print("  RMS error, vowels:", rms(errors[~is_consonant]).round(3))
        for i in (0, 3):
            print(f"  RMS error, bit {features[i]}:", rms(errors[:, i]).round(3))

        n = 30
        fig, axes = plt.subplots(nrows=3, sharex=True, figsize=(9, 8))
        fig.suptitle("Without memory" if reset_context else "With memory")
        plot_errors(axes[0], letters[:n], rms(errors[:n], axis=1),
                    "All bits", "RMS error")
        plot_errors(axes[1], letters[:n], np.abs(errors[:n, 0]),
                    "Bit 1: Consonant", "Absolute error")
        plot_errors(axes[2], letters[:n], np.abs(errors[:n, 3]),
                    "Bit 4: High", "Absolute error")
        axes[2].set_xlabel("Time (labels: letter to be predicted)")
        fig.tight_layout()
        plt.show()
