from tagger.loader import load_data_from_file, load_data_with_confidence, tokenize_and_split_punctuation
from tagger.preprocessing import replace_rare_words, build_vocab
from tagger.statistics import compute_statistics
from tagger.basemodel import train_hmm_model, tag_with_confidence
from tagger.self_training import (
    self_train_with_confidence, write_labeled_data_with_confidence,
    refine_dummy_tags, dummy_ratio, export_fully_labeled_sentences
)
from tagger.utils import safe_print
from collections import Counter
from sklearn.model_selection import train_test_split
import os
from tagger.evaluation import compute_accuracy
import tagger.config as config

# def run_pos_tagger(test_sentence: str):

#     raw_data = load_data_from_file(config.DATA_PATH)
#     pseudo_data, pseudo_conf, pseudo_counts = (
#         load_data_with_confidence(config.PSEUDO_PATH)
#         if os.path.exists(config.PSEUDO_PATH) else ([], [], Counter())
#     )

#     train_data, _ = raw_data, []
#     total_counts = Counter(word.lower() for sentence in train_data for word, _ in sentence) + pseudo_counts
#     train_data = replace_rare_words(train_data, min_freq=2, custom_counts=total_counts)
#     word2idx, tag2idx, idx2tag = build_vocab(train_data)

#     start_probs, transitions, emissions = compute_statistics(train_data, word2idx, tag2idx)
#     model = train_hmm_model(start_probs, transitions, emissions, len(tag2idx))

#     tokens = tokenize_and_split_punctuation(test_sentence.strip())
#     pseudo_sentences, pseudo_confidences = self_train_with_confidence(model, [tokens], word2idx, idx2tag, config.CONF_THRESHOLD)

#     all_data = pseudo_data + pseudo_sentences
#     all_conf = pseudo_conf + pseudo_confidences
#     combined_counts = total_counts
#     write_labeled_data_with_confidence(all_data, all_conf, config.PSEUDO_PATH)



#     dummy_pct = dummy_ratio(all_data)
#     if dummy_pct > 0.05:
#         model = train_hmm_model(*compute_statistics(train_data + all_data, word2idx, tag2idx), len(tag2idx))
#         refined = refine_dummy_tags(model, all_data, word2idx, idx2tag, config.CONF_THRESHOLD)
#         write_labeled_data_with_confidence(refined, all_conf, config.PSEUDO_PATH)
#         all_data = refined

#     combined_data = replace_rare_words(train_data + all_data, min_freq=2, custom_counts=combined_counts)
#     model = train_hmm_model(*compute_statistics(combined_data, word2idx, tag2idx), len(tag2idx))

#     results = tag_with_confidence(model, tokens, word2idx, idx2tag, config.CONF_THRESHOLD)

#     print("\n🔍 Taglənmiş nəticə:")
#     for word, (tag, conf) in zip(tokens, results):
#         safe_print(f"{word:15} →  {tag or 'DUMMY_TAG':10} ({conf:.2%} ehtimal)")

def run_pos_tagger(test_sentence: str):

    # 1. Raw və Pseudo datanı yüklə
    raw_data = load_data_from_file(config.DATA_PATH)
    pseudo_data, pseudo_conf, pseudo_counts = (
        load_data_with_confidence(config.PSEUDO_PATH)
        if os.path.exists(config.PSEUDO_PATH) else ([], [], Counter())
    )

    # 🔍 1.1 Test datasını ayır
    train_data, test_data = train_test_split(raw_data, test_size=0.1, random_state=42)

    # 2. Əvəzlənmə və vocab
    total_counts = Counter(word.lower() for sentence in train_data for word, _ in sentence) + pseudo_counts
    train_data = replace_rare_words(train_data, min_freq=2, custom_counts=total_counts)
    word2idx, tag2idx, idx2tag = build_vocab(train_data)

    # 3. Modeli train et
    start_probs, transitions, emissions = compute_statistics(train_data, word2idx, tag2idx)
    model = train_hmm_model(start_probs, transitions, emissions, len(tag2idx))

    # 4. Yeni test cümləsini etiketlə və pseudo fayla yaz
    tokens = tokenize_and_split_punctuation(test_sentence.strip())
    pseudo_sentences, pseudo_confidences = self_train_with_confidence(model, [tokens], word2idx, idx2tag, config.CONF_THRESHOLD)

    all_data = pseudo_data + pseudo_sentences
    all_conf = pseudo_conf + pseudo_confidences
    write_labeled_data_with_confidence(all_data, all_conf, config.PSEUDO_PATH)
    export_fully_labeled_sentences(all_data, all_conf, "data/pseudo/without_dummy.txt")

    # 5. Refine dummy varsa
    dummy_pct = dummy_ratio(all_data)
    if dummy_pct > 0.05:
        model = train_hmm_model(*compute_statistics(train_data + all_data, word2idx, tag2idx), len(tag2idx))
        refined, refined_confs = refine_dummy_tags(model, all_data, word2idx, idx2tag, config.CONF_THRESHOLD)
        write_labeled_data_with_confidence(refined, refined_confs, config.PSEUDO_PATH)
        all_data = refined
        all_conf = refined_confs

    # 6. Final train + pseudo ilə model
    combined_data = replace_rare_words(train_data + all_data, min_freq=2, custom_counts=total_counts)
    model = train_hmm_model(*compute_statistics(combined_data, word2idx, tag2idx), len(tag2idx))

    # 7. Cümlənin nəticəsi
    results = tag_with_confidence(model, tokens, word2idx, idx2tag, config.CONF_THRESHOLD)
    print("\n🔍 Taglənmiş nəticə:")
    for word, (tag, conf) in zip(tokens, results):
        safe_print(f"{word:15} →  {tag or 'DUMMY_TAG':10} ({conf:.2%} ehtimal)")

    # ✅ 8. ACCURACY hesabla
    test_sentences = [[word for word, _ in sent] for sent in test_data]
    accuracy = compute_accuracy(test_data, test_sentences, model, word2idx, idx2tag)
    print(f"\n✅ Test dəqiqliyi (accuracy): {accuracy:.2%}")
