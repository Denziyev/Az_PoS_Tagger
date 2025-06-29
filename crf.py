import re

# AZ_SUFFIXES = ['lar', 'lər', 'dır', 'dir', 'dur', 'dür', 'maq', 'mək', 'mış', 'miş', 'muş', 'müş',
#                'ca', 'cə', 'ki', 'li', 'sız', 'siz', 'lu', 'lü', 'ın', 'in', 'un', 'ün', 'nı', 'ni', 'nu', 'nü']

# def is_punct(word):
#     return bool(re.fullmatch(r"[.,!?;:\"'()\[\]–…]", word))

# def has_suffix(word):
#     return [f'suf={suf}' for suf in AZ_SUFFIXES if word.lower().endswith(suf)]

# def word2features(sent, i):
#     word = sent[i][0]
#     features = {
#         'bias': 1.0,
#         'word': word,
#         'word.lower()': word.lower(),
#         'word[-3:]': word[-3:],
#         'word[-2:]': word[-2:],
#         'word[-1:]': word[-1:],
#         'word[:3]': word[:3],
#         'word[:2]': word[:2],
#         'word[:1]': word[:1],
#         'word.isupper()': word.isupper(),
#         'word.istitle()': word.istitle(),
#         'word.isdigit()': word.isdigit(),
#         'word.ispunct()': is_punct(word),
#         'word.isalpha()': word.isalpha(),
#         'word.length': len(word),
#         'word.is_stop': word.lower() in {'və', 'bir', 'bu', 'o', 'mən', 'sən', 'ki', 'belə', 'də', 'heç'},
#     }

#     # Azərbaycan dili şəkilçiləri
#     for suffix in has_suffix(word):
#         features[suffix] = True

#     # Əvvəlki söz
#     if i > 0:
#         word1 = sent[i-1][0]
#         features.update({
#             '-1:word.lower()': word1.lower(),
#             '-1:word.istitle()': word1.istitle(),
#             '-1:word.isupper()': word1.isupper(),
#         })
#         for suffix in has_suffix(word1):
#             features['-1:' + suffix] = True
#     else:
#         features['BOS'] = True

#     # Sonrakı söz
#     if i < len(sent) - 1:
#         word1 = sent[i+1][0]
#         features.update({
#             '+1:word.lower()': word1.lower(),
#             '+1:word.istitle()': word1.istitle(),
#             '+1:word.isupper()': word1.isupper(),
#         })
#         for suffix in has_suffix(word1):
#             features['+1:' + suffix] = True
#     else:
#         features['EOS'] = True

#     return features


AZ_SUFFIXES = ['lar', 'lər', 'dır', 'dir', 'dur', 'dür', 'maq', 'mək', 'mış', 'miş', 'muş', 'müş',
               'ca', 'cə', 'ki', 'li', 'sız', 'siz', 'lu', 'lü', 'ın', 'in', 'un', 'ün', 'nı', 'ni', 'nu', 'nü']

stopwords_az = {'və', 'bir', 'bu', 'o', 'mən', 'sən', 'ki', 'belə', 'də', 'heç', 'ilə', 'üçün'}

def is_punct(word):
    return bool(re.fullmatch(r"[.,!?;:\"'()\[\]–…\-]", word))

def has_suffix(word):
    return [f'suf={suf}' for suf in AZ_SUFFIXES if word.lower().endswith(suf)]

def char_ngrams(word, n):
    return [word[i:i+n] for i in range(len(word)-n+1)]

def simple_rule_based_lemmatizer(word):
    # Qayda-əsaslı sadə lemmatizer (sadəcə nümunə)
    for suf in AZ_SUFFIXES:
        if word.lower().endswith(suf) and len(word) > len(suf) + 2:
            return word[:-len(suf)]
    return word

def word2features(sent, i):
    word = sent[i][0]
    lower_word = word.lower()
    lemma = simple_rule_based_lemmatizer(word)
    features = {
        'bias': 1.0,
        'word': word,
        'word.lower()': lower_word,
        'lemma': lemma,
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.ispunct()': is_punct(word),
        'word.isalpha()': word.isalpha(),
        'word.length': len(word),
        'word.is_stop': lower_word in stopwords_az,
        'word[:1]': word[:1],
        'word[:2]': word[:2],
        'word[:3]': word[:3],
        'word[-1:]': word[-1:],
        'word[-2:]': word[-2:],
        'word[-3:]': word[-3:],
    }

    # char n-gram features ayrıca əlavə et
    for tri in char_ngrams(lower_word, 3):
        features[f'char_tri={tri}'] = True
    for bi in char_ngrams(lower_word, 2):
        features[f'char_bi={bi}'] = True
    for uni in char_ngrams(lower_word, 1):
        features[f'char_uni={uni}'] = True

    # Azərbaycan dili şəkilçiləri
    for suffix in has_suffix(word):
        features[suffix] = True

    # Əvvəlki söz
    if i > 0:
        prev_word = sent[i-1][0]
        prev_lower = prev_word.lower()
        features.update({
            '-1:word': prev_word,
            '-1:word.lower()': prev_lower,
            '-1:word.istitle()': prev_word.istitle(),
            '-1:word.isupper()': prev_word.isupper(),
            '-1:word.ispunct()': is_punct(prev_word),
            '-1:word.length': len(prev_word),
            '-1:word.is_stop': prev_lower in stopwords_az,
            '-1:lemma': simple_rule_based_lemmatizer(prev_word),
        })
        for suffix in has_suffix(prev_word):
            features['-1:' + suffix] = True
    else:
        features['BOS'] = True

    # Sonrakı söz
    if i < len(sent) - 1:
        next_word = sent[i+1][0]
        next_lower = next_word.lower()
        features.update({
            '+1:word': next_word,
            '+1:word.lower()': next_lower,
            '+1:word.istitle()': next_word.istitle(),
            '+1:word.isupper()': next_word.isupper(),
            '+1:word.ispunct()': is_punct(next_word),
            '+1:word.length': len(next_word),
            '+1:word.is_stop': next_lower in stopwords_az,
            '+1:lemma': simple_rule_based_lemmatizer(next_word),
        })
        for suffix in has_suffix(next_word):
            features['+1:' + suffix] = True
    else:
        features['EOS'] = True

    # POS transition kimi 2 sözlü n-gram feature
    if i > 0:
        features['-1:word+word'] = sent[i-1][0] + "_" + word
    if i < len(sent) - 1:
        features['word+1:word'] = word + "_" + sent[i+1][0]

    return features



def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]

def sent2labels(sent):
    return [label for _, label in sent]

def sent2tokens(sent):
    return [token for token, _ in sent]




from sklearn_crfsuite import CRF
from sklearn_crfsuite import metrics
from sklearn.model_selection import train_test_split

def train_crf_model(train_sents):
    X = [sent2features(s) for s in train_sents] 
    y = [sent2labels(s) for s in train_sents]

    # CRF modeli yaradılır
    crf = CRF(
        algorithm='lbfgs',
        c1=0.1,     # L1 regularization
        c2=0.1,     # L2 regularization
        max_iterations=100,
        all_possible_transitions=True
    )

    crf.fit(X, y)
    return crf


from sklearn.metrics import accuracy_score

def compute_token_accuracy(model, test_data):
    X_test = [sent2features(s) for s in test_data]
    y_test = [sent2labels(s) for s in test_data]
    y_pred = model.predict(X_test)

    flat_true = [label for sent in y_test for label in sent]
    flat_pred = [label for sent in y_pred for label in sent]

    return accuracy_score(flat_true, flat_pred)


def tag_sentence_crf(model, sentence: str):
    tokens = [(token, "") for token in sentence.strip().split()]
    feats = sent2features(tokens)
    predicted_tags = model.predict_single(feats)

    print("\n🔍 Cümlə üzərində POS tagging nəticəsi:")
    for (word, _), tag in zip(tokens, predicted_tags):
        print(f"{word:15} → {tag}")


from tagger.loader import load_data_from_file

# 1. Data yüklə
data = load_data_from_file("./data/raw/clean_az.txt")  # Sənin mövcud formatındadır

# 2. Train/Test ayır
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)


def run_crf_tagger(test_sentence: str):
    # 1. CRF modelini öyrət
    crf_model = train_crf_model(train_data)

    # 2. Accuracy hesabla
    accuracy = compute_token_accuracy(crf_model, test_data)
    print(f"\n🔍 Token-level accuracy: {accuracy:.2%}")

    # 3. Cümləni etiketlə
    tag_sentence_crf(crf_model, test_sentence)

if __name__ == "__main__":
    # 1. Test cümləsi
    test_sentence = "Bugün Gülbadamın ad günüdür."

    # 2. CRF modelini öyrət
    crf_model = train_crf_model(train_data)

    # 3. Accuracy hesabla
    accuracy = compute_token_accuracy(crf_model, test_data)
    print(f"\n🔍 Token-level accuracy: {accuracy:.2%}")

    # 4. Cümləni etiketlə
    tag_sentence_crf(crf_model, test_sentence)




