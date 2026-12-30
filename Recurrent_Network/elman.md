---
title: Elman Recurrent Networks
author: Christophe Pallier
---

Speech, music and actions unfold in time. How can a neural network
process a *sequence*, where the meaning of an element depends on the ones
that came before it?

One solution is to present the whole sequence at once, with one group of
input units per time step. In *Finding Structure in Time* (1990), Jeffrey
Elman proposed another: give the network a **memory** of its own previous
state, and train it to **predict what comes next**. In this session, you
will build such a network and reproduce the four simulations of the
[article](https://doi.org/10.1207/s15516709cog1402_1).

<img src="images/elman_network.png" width="500" alt="Elman network: input and context units feed the hidden units, which feed the output units and are copied back into the context">

# Model

## Structure

- The network has *input* units, *hidden* units and *output* units, whose
  activations are real numbers. We will use 1-dimensional arrays to code
  them, e.g. `x = np.array([1., 0.])`.
- It also has *context* units, as many as there are hidden units. They
  contain a copy of the activations of the hidden units at the previous
  time step. This is the memory of the network.
- A *bias* unit, always equal to 1, is added to the input of the hidden
  units and to the input of the output units.
- The weights are stored in two matrices, in which each row contains the
  weights arriving at one unit:
    - `W`, of size `n_hidden` × (`n_input` + `n_hidden` + 1), from the
      input, the context and the bias to the hidden units;
    - `V`, of size `n_output` × (`n_hidden` + 1), from the hidden units
      and the bias to the output units.

## Updating

At each time step:

1. `hidden = sigmoid(W @ [x, context, 1])`
2. `y = sigmoid(V @ [hidden, 1])`
3. `hidden` is copied into `context`, for the next time step.

`[x, context, 1]` means that the arrays are put end to end, and
`sigmoid(a) = 1 / (1 + exp(-a))` keeps activations between 0 and 1. Before
the first time step, all context units are set to 0.5.

## Exercise 1.

- Write a function `forward(x, context, W, V, output=sigmoid)` that
  computes one time step and returns `hidden, y`. The argument `output` is
  the function applied in step 2 (we will need another one later).
  **Tip**: `np.concatenate((x, context, [1]))` puts arrays end to end.

- Write a function `run(X, W, V, output=sigmoid)` that presents a whole
  sequence, where `X[t]` is the input at time `t`. It returns two
  matrices, `H` and `Y`, with the hidden and output activations at each
  time step (one row per step).

- Test `forward` with the values below. You should find
  `hidden = [0.971, 0.378]` and `y = [0.766]`.

        W = np.array([[4., 3., 0., -2.],
                      [-4., 0., 3., 2.]])
        V = np.array([[2., -2., 0.]])
        x = np.array([1.])
        context = np.array([0.5, 0.5])

- Now run the sequence `X = np.array([[1.], [1.], [1.], [0.]])`. The first
  three inputs are identical. Are the outputs? Why?

A solution: [elman_1.py](elman_1.py), which uses the functions defined in
[elman.py](elman.py).

# Learning by prediction

To learn, a network needs to know what it should have answered. Who can
tell it? Elman's idea is that no teacher is needed: the task is to predict
the next input, and the correct answer arrives at the next time step.

If the sequence is stored in a matrix `codes` (one row per time step), the
inputs and the targets are thus:

    X, T = codes[:-1], codes[1:]

## The learning rule

After each prediction, all the weights are slightly modified to reduce the
error. The function below does this. You do not have to write it, only to
use it.

    def learn_step(x, context, target, W, V, output=sigmoid, lr=0.1):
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

- It is called *backpropagation*, because errors travel backwards from the
  output to the hidden units.
- `lr` is the *learning rate*, the size of the modifications.
- `W` and `V` are modified *in place*: there is no need to return them.
- The context is treated as an ordinary input. The error does not travel
  further back in time.

## Coding symbols

To present symbols such as letters, we use a *one-hot* code: one unit per
symbol, equal to 1 for the current symbol and 0 for the others. With the
alphabet `"abc"`, `b` is `[0, 1, 0]`.

The output can then be read as the *probability* of each possible next
symbol, if we make sure that the outputs add up to 1. This is what the
`softmax` function does. Use it in place of `sigmoid` for the output units
when symbols have a one-hot code:

    def softmax(a):
        e = np.exp(a - np.max(a))
        return e / np.sum(e)

## Exercise 2.

- Write a function `init_weights(n_in, n_hidden, n_out, rng)` that returns
  `W` and `V`, filled with random numbers between -0.5 and 0.5. **Tip**:
  with `rng = np.random.default_rng(0)`, use `rng.uniform`.

- Write a function `one_hot(symbols, alphabet)` that returns a matrix with
  one row per symbol.

- Write a function `train(X, T, W, V, output=sigmoid, lr=0.1, n_passes=10)`
  that presents the sequence `n_passes` times, calling `learn_step` at each
  time step. It returns the root mean squared error of each pass. Do not
  forget to pass the context from one step to the next!

- Train a network with 10 hidden units on the sequence `"abac" * 100`, with
  `lr=0.3` and 60 passes. Plot the error as a function of the pass.

- After training, look at the outputs that follow an `a`. The next letter
  is sometimes `b`, sometimes `c`. Does the network know which? How is this
  possible, since the input is the same?

- What happens with only 5 hidden units? Try several random seeds.

A solution: [elman_2.py](elman_2.py) and [elman.py](elman.py).

# Simulations

## Exercise 3: XOR in time

The exclusive-or of two bits is 1 if they differ and 0 if they are equal.
Consider a sequence of bits in which the first two are random, the third is
their XOR, the next two are random, the sixth is their XOR, and so on:

    1 0 1  0 0 0  0 1 1  1 1 0  1 0 1 ...

The network sees one bit at a time, without the spaces.

- Which bits can be predicted? What does the network need to remember?

- Generate a sequence of 3000 bits. Train a network with 1 input unit, 8
  hidden units and 1 output unit (`sigmoid`) for 100 passes.

- Test it, without learning, on a *new* sequence. Compute the root mean
  squared error separately for the 1st, 2nd and 3rd bits of the triplets.
  Plot the error over 12 successive time steps, averaged over the sequence.

- What would be the error of a network that always answers 0.5? On the
  unpredictable bits, your network should do slightly *worse*. Why?
  **Tip**: does the network know where the triplets start? Look at its
  output as a function of the XOR of the last two bits.

- If you have time: Elman used only 2 hidden units, and 600 passes. Try
  with 2 units and several random seeds. Expect it to work less well, and
  sometimes not at all.

A solution: [elman_3.py](elman_3.py).

## Exercise 4: letter sequences

We now make an artificial language with three syllables, `ba`, `dii` and
`guuu`, in random order: `diibaguuubadiidiiguuu...`

Here, letters do not have a one-hot code. Each one is described by six
features, as speech sounds can be:

    #      Consonant, Vowel, Interrupted, High, Back, Voiced
    letter_codes = {
        'b': [1, 0, 1, 0, 0, 1],
        'd': [1, 0, 1, 1, 0, 1],
        'g': [1, 0, 1, 0, 1, 1],
        'a': [0, 1, 0, 0, 1, 1],
        'i': [0, 1, 0, 1, 0, 1],
        'u': [0, 1, 0, 1, 1, 1],
    }

- Train a network with 6 input units, 20 hidden units and 6 output units
  (`sigmoid`) on 1000 syllables, for 10 passes.

- Test it on a new sequence. Plot the error on each of the first 30
  letters, and write the letter to be predicted next to each point. Which
  letters are well predicted?

- Plot the error on the feature Consonant alone, then on the feature High
  alone. When the network cannot know the next letter, does it know
  *something* about it?

- Now remove the memory: reset the context to 0.5 before each time step,
  both in training and in test (add an argument to your functions `run`
  and `train`). Which predictions suffer? Which ones do
  not?

A solution: [elman_4.py](elman_4.py).

## Exercise 5: discovering words

There are no silences between words in fluent speech. How could an infant,
who does not know any word yet, find where they start and end?

- Generate a sequence of 1270 words chosen at random from this list, and
  join them without spaces:

        lexicon = ("many years ago a boy and girl lived by the sea "
                   "they played happily together").split()

- Train a network with 20 hidden units to predict the next letter, for 10
  passes. Use one-hot codes and `softmax`.

- On a new sequence, compute the *surprisal* of each letter: `-log2(p)`,
  where `p` is the probability that the network had given to this letter.
  It is 0 bits for a letter predicted with certainty, 1 bit if `p` = 1/2,
  2 bits if `p` = 1/4, etc. Plot it for some 40 letters. What do you
  observe at the beginning of words?

- Use this to cut the sequence into words: place a boundary before each
  letter that is more surprising than average. What proportion of your
  boundaries are correct (*precision*)? What proportion of the true
  boundaries did you find (*recall*)? What precision would you get by
  placing boundaries at random?

- Look at the errors. Where does the network put boundaries that should not
  be there? Are these errors reasonable?

Eight-month-old infants can use this kind of information: after two minutes
of listening to a continuous stream of syllables, they distinguish "words"
from sequences that straddle word boundaries ([Saffran, Aslin & Newport,
1996](https://doi.org/10.1126/science.274.5294.1926)).

A solution: [elman_5.py](elman_5.py).

## Exercise 6: discovering lexical classes

Finally, let the network read words rather than letters. The file
[sentence_defs.py](sentence_defs.py) contains word categories (`NOUN-HUM`:
man, woman...) and sentence templates (`NOUN-HUM VERB-EAT NOUN-FOOD`...).

- Make a list, `vocabulary`, of all the different words (some belong to
  several categories).

- Generate 10000 sentences: choose a template at random, then replace each
  category by one of its words. Join all the sentences into a single list
  of words, without any mark between them.

- Train a network with 50 hidden units to predict the next word, for 6
  passes (one-hot codes and `softmax`). Note that these codes contain no
  information about the words: *cat* is as different from *dog* as from
  *smash*.

- What does the network expect after *man*? After *man eat*? After *dragon
  eat*? Precede these words by a complete sentence, such as *man sleep*.
  What does this say about its memory? Using the templates, compute what
  the probabilities should be after *dragon eat*, and compare.

- Run the network on the sentences, without learning, and compute the mean
  hidden activations evoked by each word, over all its occurrences. Words
  that the network treats in the same way have similar mean activations.

- Store these means in a matrix, `means`, with one row per word, in the
  order of `vocabulary`. Display their similarities as a tree (this
  requires the SciPy library):

        from scipy.cluster.hierarchy import dendrogram, linkage
        dendrogram(linkage(means, method='ward'), labels=vocabulary,
                   orientation='left')

- Which groups of words do you recognize? Nobody told the network about
  nouns, verbs or animals. Where does this information come from?

- Where are *think*, *sleep* and *exist*? **Tip**: what can come after them, and
  what can come after *bread*?

- In Figure 7 of the article, the first division of the tree separates
  verbs from nouns. Is this the case here? Then try other random seeds, and
  other methods (`'average'`, `'complete'`). Which groups are always there?

A solution: [elman_6.py](elman_6.py).

# Discussion

- In this network, where is time represented? Compare with a network that
  receives the whole sequence at once.
- Is prediction a plausible way of learning for the brain?
- Does the network of exercise 5 know what a word is? Does the network of
  exercise 6 know what a noun is? What is missing?
- Hopfield networks are also recurrent, and are also said to have a
  "memory". What are the differences? Think of what is stored, where, and
  of what the network does over time.
- What would happen if the network had to remember something for 20 time
  steps? How could you test it?

# Differences with the article

Our simulations follow the article in spirit, but not in every detail:

- We use 8 hidden units instead of 2 for the XOR, 50 instead of 150 for the
  sentences. We also use fewer passes in exercises 3 and 4.
- Letters (exercise 5) and words have a one-hot code with `softmax`
  outputs. Elman used `sigmoid` outputs, and random 5-bit codes for
  letters.
- In exercise 5, the order of words is random. Elman used sentences.
- `learn_step` follows the gradient of the *cross-entropy*, now standard
  for outputs that represent probabilities.
- In exercise 6, our tree is less tidy than Figure 7. Groups such as
  humans, animals or food do appear, but the tree does not separate all
  the verbs from all the nouns. We do not know which difference between
  the simulations explains this.
- Table 3 of the article only gives examples of words. We completed it to
  reach the same number of words, 29.

# Going further

- Elman's learning rule does not send errors back in time. The complete
  method is called *backpropagation through time*. Try to implement it for
  two time steps. Does it help for the XOR?
- Elman, J. L. 1990. "Finding Structure in Time." Cognitive Science 14 (2):
  179–211. The last simulation, on words in context, is worth reading:
  <https://doi.org/10.1207/s15516709cog1402_1>
- Hochreiter, S., and J. Schmidhuber. 1997. "Long Short-Term Memory."
  Neural Computation 9 (8): 1735–80. Recurrent networks that remember for
  longer: <https://doi.org/10.1162/neco.1997.9.8.1735>
- Vaswani, A., et al. 2017. "Attention Is All You Need." Large language
  models are also trained to predict the next word, but without recurrence:
  <https://arxiv.org/abs/1706.03762>
