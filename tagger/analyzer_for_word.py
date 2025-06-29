from collections import Counter
import tagger.config as config
from tagger.loader import load_data_from_file, load_data_with_confidence

def analyze_word(word):
    word = word.lower()

    # 🔹 RAW DATA
    raw_data = load_data_from_file(config.DATA_PATH)
    raw_counts = Counter()
    raw_total = 0

    for sentence in raw_data:
        for w, tag in sentence:
            if w.lower() == word:
                raw_counts[tag] += 1
                raw_total += 1

    # 🔹 PSEUDO DATA
    pseudo_data, _, _ = load_data_with_confidence(config.PSEUDO_PATH)
    pseudo_counts = Counter()
    pseudo_total = 0

    for sentence in pseudo_data:
        for w, tag in sentence:
            if w.lower() == word:
                pseudo_counts[tag] += 1
                pseudo_total += 1

    total_counts = raw_counts + pseudo_counts
    total_total = raw_total + pseudo_total

    # 📊 Nəticəni çap et
    print(f"\n📊 '{word}' sözünün təhlili:\n")

    print("📘 RAW DATA:")
    if raw_total == 0:
        print("  ❌ Söz tapılmadı.")
    else:
        for tag, count in raw_counts.items():
            print(f"  {tag:15} → {count:3d} dəfə ({(count / raw_total) * 100:.2f}%)")

    print("\n📗 PSEUDO DATA:")
    if pseudo_total == 0:
        print("  ❌ Söz tapılmadı.")
    else:
        for tag, count in pseudo_counts.items():
            print(f"  {tag:15} → {count:3d} dəfə ({(count / pseudo_total) * 100:.2f}%)")

    print("\n🧾 ÜMUMİ TOPLAM:")
    if total_total == 0:
        print("  ❌ Heç bir mənbədə söz tapılmadı.")
    else:
        for tag, count in total_counts.items():
            print(f"  {tag:15} → {count:3d} dəfə ({(count / total_total) * 100:.2f}%)")




