"""
Bigram language model for sentence completion.
"""
import random
from collections import defaultdict
from .preprocessor import tokenize


class BigramModel:
    def __init__(self, corpus_text: str):
        word_list = tokenize(corpus_text)
        self.bigrams: dict[str, list[str]] = defaultdict(list)
        for i in range(len(word_list) - 1):
            self.bigrams[word_list[i]].append(word_list[i + 1])

    def next_word(self, word: str) -> str | None:
        """Return a random next word, or None if unseen."""
        word = word.lower()
        if word in self.bigrams:
            return random.choice(self.bigrams[word])
        return None

    def top_next_words(self, word: str, n: int = 5) -> list[dict]:
        """Return top-n most frequent next words with counts."""
        word = word.lower()
        if word not in self.bigrams:
            return []
        freq: dict[str, int] = {}
        for w in self.bigrams[word]:
            freq[w] = freq.get(w, 0) + 1
        total = sum(freq.values())
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:n]
        return [{"word": w, "count": c, "probability": round(c / total, 4)} for w, c in sorted_words]

    def complete_sentence(self, sentence: str, max_words: int = 5) -> str:
        """Greedily complete a sentence by appending predicted words."""
        words = sentence.strip().lower().split()
        for _ in range(max_words):
            nw = self.next_word(words[-1])
            if nw is None:
                break
            words.append(nw)
        return " ".join(words)
