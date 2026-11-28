import collections


class MostFrequentTag:
    """Tag each word with the tag it had most often in training; unseen words
    get the overall most frequent tag."""

    def fit(self, sentences):
        self.lexicon = collections.defaultdict(collections.Counter)
        for s in sentences:
            for w, t in s:
                self.lexicon[w.lower()][t] += 1
        self.default = collections.Counter(t for s in sentences for _, t in s).most_common(1)[0][0]
        return self

    def predict(self, sents_words):
        return [[self.lexicon[w.lower()].most_common(1)[0][0] if w.lower() in self.lexicon else self.default
                 for w in s] for s in sents_words]
