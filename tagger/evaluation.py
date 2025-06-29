from sklearn.metrics import accuracy_score

def compute_accuracy(test_data, test_sentences, model, word2idx, idx2tag):
    true_tags = [[tag for _, tag in sent] for sent in test_data]
    predicted_tags = []

    for sentence in test_sentences:
        X = [[word2idx.get(word.lower(), word2idx["<UNK>"])] for word in sentence]
        pred = model.predict(X)
        tags = [idx2tag[i] for i in pred]
        predicted_tags.append(tags)

    flat_true = [t for s in true_tags for t in s]
    flat_pred = [p for s in predicted_tags for p in s]

    accuracy = accuracy_score(flat_true, flat_pred)
    return accuracy
