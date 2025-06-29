from tagger.runner import run_pos_tagger
from tagger.analyzer_for_word import analyze_word
from crff import run_crf_self_training as run_crf_tagger

if __name__ == "__main__":
      choice = input("Nə etmək istəyirsən? (analyze/hmmtagging/crftagging): ").strip()
      if choice == "analyze":
        word = input("Söz daxil et: ")
        analyze_word(word)
      elif choice == "test":
        test_sentence = input("Test cümləsini daxil et: ")
        run_pos_tagger(test_sentence)
      elif choice == "crftagging":
        test_sentence = input("Test cümləsini daxil et: ")
        run_crf_tagger(test_sentence) 