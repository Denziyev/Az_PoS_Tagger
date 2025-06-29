import os
import re
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn_crfsuite import CRF
from sklearn.metrics import accuracy_score
from tagger.loader import load_data_from_file, load_data_with_confidence, tokenize_and_split_punctuation
from tagger.basemodel import tag_with_confidence, make_index_sequence
from tagger.self_training import (
    write_labeled_data_with_confidence,
    refine_dummy_tags,
    export_fully_labeled_sentences
)
from tagger.utils import safe_print
import tagger.config as config

# ================= Faydalı Funksiyalar =====================



stopwords_az = {'və', 'bir', 'bu', 'o', 'mən', 'sən', 'ki', 'belə', 'də', 'heç', 'ilə', 'üçün'}


CEMLIK_SUFFIXES = ['lar', 'lər']

HAL_SUFFIXES = [
    'ı', 'i', 'u', 'ü', 'a', 'ə', 'ya', 'yə',
    'da', 'də', 'ta', 'tə', 'dan', 'dən', 'tan', 'tən',
    'la', 'lə'
]

YIYELIK_SUFFIXES = [
    'ım', 'im', 'um', 'üm', 'm',
    'ın', 'in', 'un', 'ün', 'n',
    'ı', 'i', 'u', 'ü',
    'ımız', 'imiz', 'umuz', 'ümüz',
    'nız', 'niz', 'nuz', 'nüz',
    'ları', 'ləri'
]

SIFET_SUFFIXES = ['lı', 'li', 'lu', 'lü', 'sız', 'siz', 'suz', 'süz', 'salı', 'səli', 'vari']

ZERF_SUFFIXES = ['ca', 'cə', 'casına', 'cəsinə', 'tək', 'kimi', 'ikən', 'kən', 'araq', 'ərək', 'ınca', 'incə', 'dək', 'can']

FEL_SUFFIXES = [
    'maq', 'mək', 'ır', 'ir', 'ur', 'ür',
    'ar', 'ər', 'dı', 'di', 'du', 'dü', 'tı', 'ti', 'tu', 'tü',
    'mış', 'miş', 'muş', 'müş',
    'acaq', 'əcək', 'sa', 'sə',
    'malı', 'məli', 'maz', 'məz',
    'an', 'ən', 'araq', 'ərək', 'ınca', 'incə', 'kən', 'ikən'
]

SHEXS_SUFFIXES = ['m', 'sən', 'dir', 'ik', 'siniz', 'lər', 'əm']

AZ_SUFFIXES = (
    CEMLIK_SUFFIXES+ HAL_SUFFIXES + YIYELIK_SUFFIXES +
    SIFET_SUFFIXES + ZERF_SUFFIXES + FEL_SUFFIXES + SHEXS_SUFFIXES
)

def has_pos_suffix_type(word):
    lw = word.lower()
    return {
        'has_cəmlik_suffix': any(lw.endswith(suf) for suf in CEMLIK_SUFFIXES),
        'has_hal_suffix': any(lw.endswith(suf) for suf in HAL_SUFFIXES),
        'has_yiyəlik_suffix': any(lw.endswith(suf) for suf in YIYELIK_SUFFIXES),
        'has_sifət_suffix': any(lw.endswith(suf) for suf in SIFET_SUFFIXES),
        'has_zərf_suffix': any(lw.endswith(suf) for suf in ZERF_SUFFIXES),
        'has_fel_suffix': any(lw.endswith(suf) for suf in FEL_SUFFIXES),
        'has_şəxs_suffix': any(lw.endswith(suf) for suf in SHEXS_SUFFIXES)
    }

def is_roman_numeral(word):
    # Sadə Roma rəqəmi regex: I, II, III, IV, V, VI, VII, VIII, IX, X, XI...C, D, M
    return bool(re.fullmatch(r"M{0,4}(CM|CD|D?C{0,3})?(XC|XL|L?X{0,3})?(IX|IV|V?I{0,3})", word.upper()))

def simple_rule_based_lemmatizer(word):
    for suf in AZ_SUFFIXES:
        if word.lower().endswith(suf) and len(word) > len(suf) + 2:
            return word[:-len(suf)]
    return word

def is_punct(word):
    return bool(re.fullmatch(r"[.,!?;:\"'()\[\]–…\-]", word))

def char_ngrams(word, n):
    return [word[i:i+n] for i in range(len(word)-n+1)]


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
        'word.is_title_inside_sentence': i > 0 and word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.ispunct()': is_punct(word),
        'word.isalpha()': word.isalpha(),
        'word.length': len(word),
        'word.is_stop': lower_word in stopwords_az,
        'word[:3]': word[:3],
        'word[-3:]': word[-3:]
    }

    if is_roman_numeral(word):
        features['word.is_roman'] = True
        features['IS_ROMAN_NUMERAL'] = True
        features['strong_isim_candidate'] = True
        features['POS_booster_for_roman'] = True
        features['word.is_special_roman'] = True
        return features

    if i > 0 and word.istitle():
        features['word.is_title_inside_sentence'] = True
        features['strong_isim_candidate'] = True
        features['POS_booster_for_title_inside'] = True
        features['IS_SPECIAL_TITLE_PATTERN'] = True
        features['word.is_special_title'] = True
        return features
    
 

    # Char n-grams
    for tri in char_ngrams(lower_word, 3):
        features[f'char_tri={tri}'] = True
    for bi in char_ngrams(lower_word, 2):
        features[f'char_bi={bi}'] = True
    for uni in char_ngrams(lower_word, 1):
        features[f'char_uni={uni}'] = True



    # Əsas suffix feature-ları
    for suffix in has_pos_suffix_type(word):
        features[suffix] = True

    # Previous word
    if i > 0:
        prev_word = sent[i-1][0]
        prev_lower = prev_word.lower()
        features.update({
            '-1:word': prev_word,
            '-1:word.lower()': prev_lower,
            '-1:word.istitle()': prev_word.istitle(),
            '-1:word.isupper()': prev_word.isupper(),
            '-1:word.ispunct()': is_punct(prev_word),
            '-1:word.is_stop': prev_lower in stopwords_az,
            '-1:lemma': simple_rule_based_lemmatizer(prev_word),
            '-1:word.is_title_inside_sentence': i > 1 and prev_word.istitle()
        })
        features.update({f'-1:{k}': v for k, v in has_pos_suffix_type(prev_word).items()})
        for suffix in has_pos_suffix_type(prev_word):
            features['-1:' + suffix] = True
    else:
        features['BOS'] = True

    # Next word
    if i < len(sent) - 1:
        next_word = sent[i+1][0]
        next_lower = next_word.lower()
        features.update({
            '+1:word': next_word,
            '+1:word.lower()': next_lower,
            '+1:word.istitle()': next_word.istitle(),
            '+1:word.isupper()': next_word.isupper(),
            '+1:word.ispunct()': is_punct(next_word),
            '+1:word.is_stop': next_lower in stopwords_az,
            '+1:lemma': simple_rule_based_lemmatizer(next_word),
            '+1:word.is_title_inside_sentence': i < len(sent)-2 and next_word.istitle()
        })
        features.update({f'+1:{k}': v for k, v in has_pos_suffix_type(next_word).items()})
        for suffix in has_pos_suffix_type(next_word):
            features['+1:' + suffix] = True
    else:
        features['EOS'] = True

    return features



def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]

def sent2labels(sent):
    return [label for _, label in sent]

# ================= CRF Model Funksiyaları =====================

def train_crf_model(train_sents):
    X = [sent2features(s) for s in train_sents]
    y = [sent2labels(s) for s in train_sents]
    crf = CRF(algorithm='lbfgs', c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
    crf.fit(X, y)
    return crf

def compute_token_accuracy(model, test_data):
    X_test = [sent2features(s) for s in test_data]
    y_test = [sent2labels(s) for s in test_data]
    y_pred = model.predict(X_test)
    flat_true = [label for sent in y_test for label in sent]
    flat_pred = [label for sent in y_pred for label in sent]
    return accuracy_score(flat_true, flat_pred)

def tag_sentence_crf_with_confidence(model, sentence):
    print("🔍 Cümlə üzərində POS tagging başlayır...")
    print("🔍 Cümlə:", sentence)
    tokens = tokenize_and_split_punctuation(sentence.strip())
    print("🔍 Tokenlər:", tokens)
    feats = sent2features([(t, '') for t in tokens])
    probs = model.predict_marginals_single(feats)
    results = []
    for word, prob_dict in zip(tokens, probs):
        best_tag = max(prob_dict, key=prob_dict.get)
        confidence = prob_dict[best_tag]
        results.append((word, (best_tag if confidence >= config.CONF_THRESHOLD else "DUMMY_TAG", confidence)))
    return results

def convert_to_pseudo_data(model, raw_sentences):
    pseudo_sentences = []
    pseudo_confidences = []
    for sentence in raw_sentences:
        results = tag_sentence_crf_with_confidence(model, " ".join(sentence))
        pseudo_sent = [(word, tag) for word, (tag, _) in results]
        confs = [(word, conf) for word, (_, conf) in results]
        pseudo_sentences.append(pseudo_sent)
        pseudo_confidences.append(confs)
    return pseudo_sentences, pseudo_confidences

def dummy_ratio(dataset):
    total = sum(len(s) for s in dataset)
    dummy_count = sum(1 for s in dataset for _, tag in s if tag == "DUMMY_TAG")
    return dummy_count / total if total > 0 else 0

def refine_dummy_tags_crf(model, data, threshold=config.CONF_THRESHOLD):
    refined = []
    refined_confs = []
    for sentence in data:
        words = [word for word, _ in sentence]
        feats = sent2features([(w, "") for w in words])
        probs = model.predict_marginals_single(feats)
        predicted = model.predict_single(feats)

        new_sentence = []
        new_conf_seq = []

        for i, (word, old_tag) in enumerate(sentence):
            tag_conf = probs[i].get(predicted[i], 0.0)
            if old_tag == "DUMMY_TAG" or tag_conf < threshold:
                best_tag = max(probs[i], key=probs[i].get)
                new_tag = best_tag if probs[i][best_tag] >= threshold else "DUMMY_TAG"
            else:
                new_tag = old_tag
            new_sentence.append((word, new_tag))
            new_conf_seq.append((word, probs[i].get(new_tag, 0.0)))

        refined.append(new_sentence)
        refined_confs.append(new_conf_seq)
    return refined, refined_confs

import re

import re

def smart_regex_sentence_split(text: str) -> list:
    # Abbreviaturaları qorumaq üçün "." işarəsini <DOT> ilə əvəz et
    abbreviations = r"(Mr|Mrs|Dr|Ms|St|vs|etc|i\.e|e\.g|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    text = re.sub(rf'\b{abbreviations}\.', lambda m: m.group(0).replace(".", "<DOT>"), text)

    # Əsas split: [.!?] sonra, istər boşluq olsun, istər olmasın, böyük hərflə başlayan yeni söz varsa split et
    # “, ", ', A-Z, ƏÖÜÇŞİI ilə başlayan yeni cümlələrə split et
    split_pattern = r'(?<=[.!?])(?:\s+)?(?=[“"\'A-ZƏÖÜÇŞİI])'
    sentences = re.split(split_pattern, text)

    # <DOT> yenidən "." olsun
    sentences = [s.replace("<DOT>", ".") for s in sentences]

    # Boşluqları təmizləyək
    return [s.strip() for s in sentences if s.strip()]






# ================= Self-training Loop =====================

def run_crf_self_training(test_text: str):
    print("🔍 Verilər yüklənir...")
    raw_data = load_data_from_file(config.DATA_PATH)
    pseudo_data, pseudo_conf, pseudo_counts = (
        load_data_with_confidence(config.PSEUDO_PATH_FOR_CRF)
        if os.path.exists(config.PSEUDO_PATH_FOR_CRF) else ([], [], Counter())
    )
    train_data, test_data = train_test_split(raw_data, test_size=0.2, random_state=42)

    print("🔍 Model öyrədilir...")
    crf_model = train_crf_model(train_data)

    print("🔍 Test cümləsi pseudo-label olunur...")
    sentences = smart_regex_sentence_split(test_text)
    print("🔍 Cümlələr:", sentences)
    tokenized_sentences = [tokenize_and_split_punctuation(s.strip()) for s in sentences if s.strip()]
    print("🔍 Test cümləsi:",tokenized_sentences)
    pseudo_sents, pseudo_confs = convert_to_pseudo_data(crf_model, tokenized_sentences)
    
    print("🔍 Pseudo cümlələr_data:", pseudo_data)
    print("🔍 Pseudo cümlələr_test:", pseudo_sents)
    print("🔍 Pseudo data fayla yazılır...")
    all_pseudo_data = pseudo_data + pseudo_sents
    print("🔍 Pseudo cümlələr_all:", all_pseudo_data)
    all_pseudo_confs = pseudo_conf + pseudo_confs
    pseudo_path = config.PSEUDO_PATH_FOR_CRF
    write_labeled_data_with_confidence(all_pseudo_data, all_pseudo_confs, pseudo_path)

    print("🔍 Tam etiketlənmiş cümlələr ixrac olunur...")
    export_fully_labeled_sentences(all_pseudo_data, all_pseudo_confs, "fully_labeled.txt")

    if dummy_ratio(all_pseudo_data) > 0.05:
        print("🔧 Refining dummy tags...")
        new_crf_model = train_crf_model(train_data + all_pseudo_data)
        refined, refined_confs = refine_dummy_tags_crf(new_crf_model, all_pseudo_data)
        write_labeled_data_with_confidence(refined, refined_confs, pseudo_path)
        all_pseudo_data = refined
        all_pseudo_confs = refined_confs

    print("🔁 Final model təlimi başlayır...")
    final_model = train_crf_model(train_data + all_pseudo_data)

    for sent in tokenized_sentences:
        results = tag_sentence_crf_with_confidence(final_model, " ".join(sent))
        for word, (tag, conf) in results:
            safe_print(f"{word:15} →  {tag or 'DUMMY_TAG':10} ({conf:.2%} ehtimal)")
        print("")

    accuracy = compute_token_accuracy(final_model, test_data)
    print(f"\n✅ Token-level accuracy: {accuracy:.2%}")
