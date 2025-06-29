from collections import Counter
import re


# -------------------- Tokenizer --------------------
def tokenize_and_split_punctuation(text):
    return re.findall(r"\w+|[.,!?;:\"'()\u00ab\u00bb…-]", text, re.UNICODE)

# -------------------- Load Raw Data --------------------
def load_data_from_file(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        sentence = []
        for line in f:
            tokens = line.strip().split()
            for token in tokens:
                parts = token.rsplit("/", 1)
                if len(parts) == 2:
                    word, tag = parts
                    subtokens = tokenize_and_split_punctuation(word)
                    for subtoken in subtokens:
                        if re.fullmatch(r"[.,!?;:\"'()\u00ab\u00bb…-]", subtoken):
                            sentence.append((subtoken, "Durğu_işarəsi"))
                        else:
                            sentence.append((subtoken, tag))
                    if word == ".":
                        if sentence:
                            data.append(sentence)
                            sentence = []
            if sentence:
                data.append(sentence)
    return data

# -------------------- Load Pseudo Data --------------------
def load_data_with_confidence(file_path):
    dataset = []
    confidences = []
    word_counter = Counter()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            sentence = []
            conf_seq = []
            tokens = line.strip().split()
            for token in tokens:
                parts = token.rsplit("/", 2)
                if len(parts) == 3:
                    word, tag, conf = parts
                    subtokens = tokenize_and_split_punctuation(word)
                    for subtoken in subtokens:
                        if re.fullmatch(r"[.,!?;:\"'()\u00ab\u00bb…-]", subtoken):
                            sentence.append((subtoken, "Durğu_işarəsi"))
                            conf_seq.append((subtoken, 1.0))
                            word_counter[subtoken.lower()] += 1
                        else:
                            sentence.append((subtoken, tag))
                            conf_seq.append((subtoken, float(conf)))
                            word_counter[subtoken.lower()] += 1
                    if word == ".":
                        if sentence:
                            dataset.append(sentence)
                            sentence = []
            if sentence:
                dataset.append(sentence)
                confidences.append(conf_seq)
    return dataset, confidences, word_counter