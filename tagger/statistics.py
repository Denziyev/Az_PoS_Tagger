import numpy as np

def compute_statistics(data, word2idx, tag2idx):
    n_tags = len(tag2idx)
    n_words = len(word2idx)
    start_probs = np.zeros(n_tags)
    transitions = np.zeros((n_tags, n_tags))
    emissions = np.zeros((n_tags, n_words))

    for sentence in data:
        prev_tag_idx = None
        for word, tag in sentence:
            word_idx = word2idx.get(word, word2idx["<UNK>"])
            tag_idx = tag2idx[tag]

            if prev_tag_idx is None:
                start_probs[tag_idx] += 1
            else:
                transitions[prev_tag_idx, tag_idx] += 1

            emissions[tag_idx, word_idx] += 1
            prev_tag_idx = tag_idx

    start_probs = (start_probs + 1e-6) / (start_probs.sum() + 1e-6)
    transitions = (transitions + 1e-6)
    transitions /= transitions.sum(axis=1, keepdims=True)
    emissions = (emissions + 1e-6)
    emissions /= emissions.sum(axis=1, keepdims=True)

    return start_probs, transitions, emissions