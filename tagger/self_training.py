from tagger.basemodel import tag_with_confidence, make_index_sequence
import tagger.config as config

def self_train_with_confidence(model, sentences, word2idx, idx2tag, threshold=config.CONF_THRESHOLD):
    pseudo_sentences = []
    pseudo_confidences = []
    for sentence in sentences:
        result = tag_with_confidence(model, sentence, word2idx, idx2tag, threshold)
        tagged = [(word, tag if tag is not None else "DUMMY_TAG") for word, (tag, _) in zip(sentence, result)]
        confs = [(word, conf) for word, (_, conf) in zip(sentence, result)]
        pseudo_sentences.append(tagged)
        pseudo_confidences.append(confs)
    return pseudo_sentences, pseudo_confidences



def refine_dummy_tags(model, data, word2idx, idx2tag, threshold=config.CONF_THRESHOLD):
    print("\n🔍before refining: ", dummy_ratio(data))
    print("\n🔍 Refining dummy tags...")
    refined = []
    new_confidences = []

    for sentence in data:
        words = [word for word, _ in sentence]
        X = make_index_sequence(words, word2idx)
        logprob, state_seq = model.decode(X, algorithm="viterbi")
        probs = model.predict_proba(X)

        new_sentence = []
        new_conf_seq = []

        for i, (word, tag) in enumerate(sentence):
            tag_idx = state_seq[i]
            conf = probs[i][tag_idx]

            if tag == "DUMMY_TAG":
                tag = idx2tag[tag_idx] if conf >= threshold else "DUMMY_TAG"

            new_sentence.append((word, tag))
            new_conf_seq.append((word, conf))

        refined.append(new_sentence)
        new_confidences.append(new_conf_seq)

    print("\n🔍after refining: ", dummy_ratio(refined))
    return refined, new_confidences



def dummy_ratio(dataset):
    total = sum(len(s) for s in dataset)
    print("number of sentences:", total)
    dummy_count = sum(1 for s in dataset for _, tag in s if tag == "DUMMY_TAG")
    return dummy_count / total if total > 0 else 0


def write_labeled_data_with_confidence(sentences, confidences, file_path):
    with open(file_path, "w", encoding="utf-8") as f:
        for sentence, conf_seq in zip(sentences, confidences):
            line = " ".join(f"{word}/{tag}/{conf:.2f}" for (word, tag), (_, conf) in zip(sentence, conf_seq))
            f.write(line + "\n")


def export_fully_labeled_sentences(data, confidences, export_path="fully_labeled.txt"):
    count = 0
    with open(export_path, "w", encoding="utf-8") as f:
        for sentence, conf_seq in zip(data, confidences):
            print("sentence:", sentence)
            print("conf_seq:", conf_seq)
            if all(tag != "DUMMY_TAG" for _, tag in sentence):
                line = " ".join(
                    f"{word}/{tag}/{conf:.2f}"
                    for (word, tag), (_, conf) in zip(sentence, conf_seq)
                )
                f.write(line + "\n")
                count += 1

    print(f"\n✅ {count} fully labeled sentence(s) written to '{export_path}'")


