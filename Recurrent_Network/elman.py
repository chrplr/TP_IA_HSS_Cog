"""
A simple recurrent network (Elman, 1990), in NumPy.

This module contains solutions to exercises 1 and 2, plus the learning rule
given in the lecture. The solutions to the other exercises import it.

Shapes: n_in input units, n_hidden hidden units (and as many context units),
n_out output units.
    W: array of shape (n_hidden, n_in + n_hidden + 1)
        weights to the hidden units from the input, the context and the bias
    V: array of shape (n_out, n_hidden + 1)
        weights to the output units from the hidden units and the bias
"""
import numpy as np


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def softmax(a):
    # subtracting the max does not change the result but avoids overflows
    e = np.exp(a - np.max(a))
    return e / np.sum(e)


def init_weights(n_in, n_hidden, n_out, rng):
    """Returns small random weight matrices W and V."""
    W = rng.uniform(-0.5, 0.5, (n_hidden, n_in + n_hidden + 1))
    V = rng.uniform(-0.5, 0.5, (n_out, n_hidden + 1))
    return W, V


def init_context(n_hidden):
    """Context before the first time step (Elman uses 0.5 everywhere)."""
    return np.full(n_hidden, 0.5)


def forward(x, context, W, V, output=sigmoid):
    """
    Computes one time step.

    Parameters
    ----------
    x: array of shape (n_in,)
    context: array of shape (n_hidden,)
        activations of the hidden units at the previous time step
    W, V: weight matrices
    output: function
        activation function of the output units: sigmoid or softmax

    Returns
    -------
    hidden: array of shape (n_hidden,)
    y: array of shape (n_out,)
    """
    hidden = sigmoid(W @ np.concatenate((x, context, [1])))
    y = output(V @ np.concatenate((hidden, [1])))
    return hidden, y


def learn_step(x, context, target, W, V, output=sigmoid, lr=0.1):
    """
    Computes one time step, then modifies W and V (in place) to bring the
    output closer to the target. (This function is given in the lecture.)

    Returns
    -------
    hidden, y: as in forward(), computed before the weights were changed
    """
    hidden, y = forward(x, context, W, V, output)
    # error signal of the output units
    delta_out = target - y
    # error signal of the hidden units: the output errors, sent backwards
    # through the weights V (without the bias column)
    delta_hidden = (V[:, :-1].T @ delta_out) * hidden * (1 - hidden)
    # each weight changes in proportion to (error signal of the receiving
    # unit) * (activation of the sending unit)
    V += lr * np.outer(delta_out, np.concatenate((hidden, [1])))
    W += lr * np.outer(delta_hidden, np.concatenate((x, context, [1])))
    return hidden, y


def run(X, W, V, output=sigmoid, reset_context=False):
    """
    Presents a whole sequence, without learning.

    Parameters
    ----------
    X: array of shape (n_steps, n_in)
    reset_context: bool
        if True, the memory is erased before each time step

    Returns
    -------
    H: array of shape (n_steps, n_hidden)
    Y: array of shape (n_steps, n_out)
    """
    H = np.empty((len(X), W.shape[0]))
    Y = np.empty((len(X), V.shape[0]))
    context = init_context(W.shape[0])
    for t, x in enumerate(X):
        if reset_context:
            context = init_context(W.shape[0])
        H[t], Y[t] = forward(x, context, W, V, output)
        context = H[t]
    return H, Y


def train(X, T, W, V, output=sigmoid, lr=0.1, n_passes=10,
          reset_context=False):
    """
    Presents the sequence X n_passes times, learning (W and V are modified in
    place) to produce the targets T.

    Returns
    -------
    errors: array of shape (n_passes,)
        root mean squared error during each pass
    """
    errors = np.empty(n_passes)
    for i in range(n_passes):
        context = init_context(W.shape[0])
        sum_squares = 0
        for x, target in zip(X, T):
            if reset_context:
                context = init_context(W.shape[0])
            context, y = learn_step(x, context, target, W, V, output, lr)
            sum_squares += np.sum((target - y) ** 2)
        errors[i] = np.sqrt(sum_squares / T.size)
    return errors


def one_hot(symbols, alphabet):
    """
    Codes each symbol by a vector with a single 1, at the position of the
    symbol in the alphabet.

    Returns
    -------
    array of shape (len(symbols), len(alphabet))
    """
    index = {symbol: i for i, symbol in enumerate(alphabet)}
    return np.eye(len(alphabet))[[index[s] for s in symbols]]


def surprisal(Y, T):
    """
    Surprise, in bits, caused by each symbol: -log2 of the probability that
    the network had given it. Y: softmax outputs; T: one-hot targets.
    """
    return -np.log2(np.sum(Y * T, axis=1))
