"""
N-gram language model: MLE, Laplace, Add-k, Backoff, Perplexity.
"""
import math
from collections import Counter
from .preprocessor import tokenize


class NgramLanguageModel:
    def __init__(self, corpus_text: str):
        word_list = tokenize(corpus_text)
        self.word_list = word_list
        self.vocab = set(word_list)
        self.V = len(self.vocab)

        pairs = list(zip(word_list, word_list[1:]))
        self.unigram_counts: Counter = Counter(word_list)
        self.bigram_counts: Counter = Counter(pairs)
        self.total_words = len(word_list)

    # ---- Probability functions ----

    def mle_prob(self, w1: str, w2: str) -> float:
        denom = self.unigram_counts[w1]
        return self.bigram_counts[(w1, w2)] / denom if denom else 0.0

    def laplace_prob(self, w1: str, w2: str) -> float:
        return (self.bigram_counts[(w1, w2)] + 1) / (self.unigram_counts[w1] + self.V)

    def add_k_prob(self, w1: str, w2: str, k: float = 0.5) -> float:
        return (self.bigram_counts[(w1, w2)] + k) / (self.unigram_counts[w1] + k * self.V)

    def backoff_prob(self, w1: str, w2: str) -> float:
        if self.bigram_counts[(w1, w2)] > 0:
            return self.mle_prob(w1, w2)
        return self.unigram_counts[w2] / self.total_words if self.total_words else 0.0

    # ---- Sentence probability ----

    def sentence_prob(self, sentence: str, method: str = "mle") -> float:
        ws = tokenize(sentence)
        if len(ws) < 2:
            return 0.0
        prob_fn = {
            "mle": self.mle_prob,
            "laplace": self.laplace_prob,
            "backoff": self.backoff_prob,
        }.get(method, self.mle_prob)
        prob = 1.0
        for i in range(len(ws) - 1):
            p = prob_fn(ws[i], ws[i + 1])
            if p == 0:
                return 0.0
            prob *= p
        return prob

    def log_prob(self, sentence: str, method: str = "laplace") -> float:
        ws = tokenize(sentence)
        if len(ws) < 2:
            return float("-inf")
        prob_fn = {
            "mle": self.mle_prob,
            "laplace": self.laplace_prob,
            "add_k": self.add_k_prob,
            "backoff": self.backoff_prob,
        }.get(method, self.laplace_prob)
        lp = 0.0
        for i in range(len(ws) - 1):
            p = prob_fn(ws[i], ws[i + 1])
            lp += math.log(p) if p > 0 else float("-inf")
        return lp

    def perplexity(self, sentence: str, method: str = "laplace") -> float | None:
        ws = tokenize(sentence)
        N = len(ws)
        if N < 2:
            return None
        lp = self.log_prob(sentence, method)
        if lp == float("-inf"):
            return None
        return round(math.exp(-lp / N), 4)

    # ---- Ngram stats for a sentence ----

    def get_ngram_stats(self, sentence: str) -> dict:
        ws = tokenize(sentence)
        bigrams = list(zip(ws, ws[1:]))
        stats = []
        for w1, w2 in bigrams:
            stats.append({
                "bigram": f"{w1} \u2192 {w2}",
                "count": self.bigram_counts[(w1, w2)],
                "mle": round(self.mle_prob(w1, w2), 6),
                "laplace": round(self.laplace_prob(w1, w2), 6),
                "add_k": round(self.add_k_prob(w1, w2), 6),
                "backoff": round(self.backoff_prob(w1, w2), 6),
            })
        return {
            "tokens": ws,
            "bigrams": stats,
            "perplexity": {
                "mle": self.perplexity(sentence, "mle"),
                "laplace": self.perplexity(sentence, "laplace"),
                "add_k": self.perplexity(sentence, "add_k"),
                "backoff": self.perplexity(sentence, "backoff"),
            },
        }
