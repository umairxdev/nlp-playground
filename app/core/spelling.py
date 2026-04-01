"""
Spelling corrector using edit-distance candidates + frequency-based probability.
Based on Peter Norvig's spell corrector algorithm.
"""
from collections import Counter
from .preprocessor import tokenize


class SpellingCorrector:
    def __init__(self, corpus_text: str):
        self.words_freq = Counter(tokenize(corpus_text))
        self._total = sum(self.words_freq.values())

    def probability(self, word: str) -> float:
        return self.words_freq[word] / self._total if self._total else 0.0

    def edits1(self, word: str) -> set[str]:
        letters = "abcdefghijklmnopqrstuvwxyz"
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        return set(deletes + replaces + inserts + transposes)

    def edits2(self, word: str) -> set[str]:
        return {e2 for e1 in self.edits1(word) for e2 in self.edits1(e1)}

    def known(self, words: list[str]) -> set[str]:
        return {w for w in words if w in self.words_freq}

    def candidates(self, word: str) -> set[str]:
        return (
            self.known([word])
            or self.known(self.edits1(word))
            or self.known(self.edits2(word))
            or {word}
        )

    def correct_word(self, word: str) -> str:
        return max(self.candidates(word.lower()), key=self.probability)

    def correct_sentence(self, sentence: str) -> dict:
        """
        Returns:
          {
            "original": sentence,
            "corrected": corrected sentence string,
            "changes": [{"original": w, "corrected": c, "changed": bool}, ...]
          }
        """
        original_words = sentence.split()
        changes = []
        corrected_words = []
        for word in original_words:
            corrected = self.correct_word(word)
            changed = corrected != word.lower()
            changes.append({"original": word, "corrected": corrected, "changed": changed})
            corrected_words.append(corrected)
        return {
            "original": sentence,
            "corrected": " ".join(corrected_words),
            "changes": changes,
        }
