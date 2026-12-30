"""Exercise 6: discovering lexical classes (Elman 1990, Figure 7)."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from elman import init_weights, one_hot, run, softmax, train
from sentence_defs import categories, templates

vocabulary = sorted({word for words in categories.values() for word in words})


def word_stream(n_sentences, rng):
    """Returns a list of words: random sentences, without any separation."""
    stream = []
    for i in rng.integers(0, len(templates), n_sentences):
        stream += [str(rng.choice(categories[c])) for c in templates[i]]
    return stream


def simulate(seed, n_hidden=50, n_passes=6):
    """
    Returns
    -------
    W, V: weights of the trained network
    means: array of shape (len(vocabulary), n_hidden)
        mean hidden activations evoked by each word, over all its contexts
    """
    rng = np.random.default_rng(seed)
    stream = word_stream(10000, rng)
    codes = one_hot(stream, vocabulary)
    n_words = len(vocabulary)
    W, V = init_weights(n_words, n_hidden, n_words, rng)
    train(codes[:-1], codes[1:], W, V, softmax, n_passes=n_passes)

    H, _ = run(codes, W, V, softmax)
    stream = np.array(stream)
    means = np.array([H[stream == word].mean(axis=0) for word in vocabulary])
    return W, V, means


def next_word_probabilities(words, W, V):
    """Probability of each word of the vocabulary after the given words."""
    _, Y = run(one_hot(words, vocabulary), W, V, softmax)
    return Y[-1]


if __name__ == '__main__':
    W, V, means = simulate(seed=1)

    # The sentence before these ones tells the network that a new one starts
    for words in ("man", "man eat", "dragon eat"):
        p = next_word_probabilities(["man", "sleep"] + words.split(), W, V)
        best = np.argsort(-p)[:10]
        print(f"{words} ->", ", ".join(f"{vocabulary[i]} {p[i]:.2f}" for i in best))

    is_verb = {w: c.startswith("VERB") for c, ws in categories.items() for w in ws}
    plt.figure(figsize=(7, 8))
    dendrogram(linkage(means, method='ward'), labels=vocabulary,
               orientation='left', color_threshold=0,
               above_threshold_color='gray', leaf_font_size=10)
    for label in plt.gca().get_yticklabels():
        label.set_color('tab:red' if is_verb[label.get_text()] else 'tab:blue')
    plt.title("Mean hidden activations (verbs in red, nouns in blue)")
    plt.xlabel("Distance")
    plt.tight_layout()
    plt.show()
