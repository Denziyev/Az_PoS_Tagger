from collections import Counter

def replace_rare_words(dataset, min_freq=2, custom_counts=None):
    if custom_counts is None:
        word_counts = Counter(word.lower() for sentence in dataset for word, _ in sentence)
    else:
        word_counts = custom_counts

    replaced = []
    for sentence in dataset:
        new_sentence = []
        for word, tag in sentence:
            if word_counts.get(word.lower(), 0) < min_freq:
                new_sentence.append(("<UNK>", tag))
            else:
                new_sentence.append((word.lower(), tag))
        replaced.append(new_sentence)
    return replaced


def build_vocab(data):
    words = set(word for sentence in data for word, _ in sentence)
    tags = set(tag for sentence in data for _, tag in sentence)
    words.add("<UNK>")
    tags.add("DUMMY_TAG")
    tags.add("Durğu_işarəsi") 
    word2idx = {w: i for i, w in enumerate(sorted(words))}
    tag2idx = {t: i for i, t in enumerate(sorted(tags))}
    idx2tag = {i: t for t, i in tag2idx.items()}
    return word2idx, tag2idx, idx2tag