from .baseline import MostFrequentTag
from .hmm import NgramHMM
from .crf import CRFTagger
from .hybrid import HybridTagger

__all__ = ["MostFrequentTag", "NgramHMM", "CRFTagger", "HybridTagger"]
