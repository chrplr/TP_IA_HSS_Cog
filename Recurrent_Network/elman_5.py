"""Exercise 5: discovering word boundaries (Elman 1990, Figure 6)."""
import numpy as np
import matplotlib.pyplot as plt
from elman import init_weights, one_hot, run, softmax, surprisal, train

lexicon = ("many years ago a boy and girl lived by the sea "
           "they played happily together").split()
alphabet = sorted(set("".join(lexicon)))


def letter_stream(n_words, rng):
    """
    Returns
    -------
    letters: string
        randomly chosen words, without any separation
    is_onset: array of bool, one per letter
        True for the first letter of each word
    """
    words = rng.choice(lexicon, n_words)
    is_onset = [i == 0 for word in words for i in range(len(word))]
    return "".join(words), np.array(is_onset)


def simulate(seed):
    """
    Trains a network, returns new letters, whether they start a word, and the
    surprise that they cause.
    """
    rng = np.random.default_rng(seed)
    letters, _ = letter_stream(1270, rng)
    codes = one_hot(letters, alphabet)
    W, V = init_weights(len(alphabet), 20, len(alphabet), rng)
    train(codes[:-1], codes[1:], W, V, softmax, n_passes=10)

    letters, is_onset = letter_stream(600, rng)
    codes = one_hot(letters, alphabet)
    _, Y = run(codes[:-1], W, V, softmax)
    # the first letter was not predicted
    return letters[1:], is_onset[1:], surprisal(Y, codes[1:])


def score(is_boundary, is_onset):
    """
    Returns
    -------
    precision: proportion of the proposed boundaries that are correct
    recall: proportion of the true boundaries that were found
    """
    n_hits = np.sum(is_boundary & is_onset)
    return n_hits / np.sum(is_boundary), n_hits / np.sum(is_onset)


if __name__ == '__main__':
    letters, is_onset, bits = simulate(seed=0)
    print("mean surprisal, first letters:", bits[is_onset].mean().round(2))
    print("mean surprisal, other letters:", bits[~is_onset].mean().round(2))

    # A boundary is placed before each letter more surprising than average
    is_boundary = bits > bits.mean()
    precision, recall = score(is_boundary, is_onset)
    print(f"precision {precision:.2f}, recall {recall:.2f}")
    print(f"(boundaries placed at random: precision {is_onset.mean():.2f})")
    print("".join(("|" if b else "") + c
                  for c, b in zip(letters[:120], is_boundary)))

    # Plot a short extract, once the network has had time to build a context
    n = 45
    letters, is_onset = letters[100:100 + n], is_onset[100:100 + n]
    threshold = bits.mean()
    bits = bits[100:100 + n]
    plt.figure(figsize=(12, 4))
    plt.plot(bits, '-', color='lightgray')
    for onset, color, label in ((True, 'tab:red', "first letter of a word"),
                                (False, 'tab:blue', "other letter")):
        t = np.flatnonzero(is_onset == onset)
        plt.plot(t, bits[t], 'o', color=color, label=label)
    for t in range(n):
        plt.annotate(letters[t], (t, bits[t]), xytext=(0, 6),
                     textcoords='offset points', ha='center')
    plt.axhline(threshold, linestyle=':', color='gray', label="threshold")
    plt.xlabel("Time (labels: letter to be predicted)")
    plt.ylabel("Surprisal (bits)")
    plt.legend()
    plt.show()
