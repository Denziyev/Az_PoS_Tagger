from hmmlearn.hmm import CategoricalHMM  
import numpy as np
import tagger.config as config

# -------------------- 5. HMM öyrət --------------------
def train_hmm_model(start_probs, transitions, emissions, n_components):
    model = CategoricalHMM(n_components=n_components, init_params="")
    model.startprob_ = start_probs
    model.transmat_ = transitions
    model.emissionprob_ = emissions
    return model

# -------------------- 6. Tokenləri indeksə çevir --------------------
def make_index_sequence(sentence, word2idx):
    return np.array([[word2idx.get(word.lower(), word2idx["<UNK>"]) ] for word in sentence])

# -------------------- 7. Confidence ilə tagging --------------------
def tag_with_confidence(model, sentence, word2idx, idx2tag, threshold=config.CONF_THRESHOLD):
    X = make_index_sequence(sentence, word2idx)
    logprob, state_seq = model.decode(X, algorithm="viterbi")
    probs = model.predict_proba(X)
    tagged = []
    for i, word in enumerate(sentence):
        tag_idx = state_seq[i]
        confidence = probs[i][tag_idx]
        tag = idx2tag[tag_idx] if confidence >= threshold else None
        tagged.append((tag, confidence))
    return tagged