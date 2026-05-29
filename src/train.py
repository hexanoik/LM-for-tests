# improved_ngram.py
import re
import math
import random
from collections import defaultdict, Counter
from pathlib import Path
import sys

# Добавляем родительскую директорию в sys.path для импортов
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# -------------------------
# Простая токенизация (можно заменить на SentencePiece/BPE)
# -------------------------
class Tokenizer:
    def __init__(self, lowercase=True, min_freq=2):
        self.lowercase = lowercase
        self.min_freq = min_freq
        self.token_to_id = {}
        self.id_to_token = {}
        self.unigram_freq = Counter()

    def preprocess(self, text):
        if self.lowercase:
            text = text.lower()
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text):
        return re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9']+|[.,!?;:()\"—-]", text)

    def build(self, texts):
        cnt = Counter()
        for t in texts:
            toks = self.tokenize(self.preprocess(t))
            cnt.update(toks)
        # special tokens
        specials = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        idx = 0
        for s in specials:
            self.token_to_id[s] = idx; self.id_to_token[idx] = s; idx += 1
        for tok, f in cnt.most_common():
            if f >= self.min_freq:
                self.token_to_id[tok] = idx; self.id_to_token[idx] = tok; idx += 1
        # store unigram frequency (ids)
        for tok, f in cnt.items():
            tid = self.token_to_id.get(tok, self.token_to_id["<UNK>"])
            self.unigram_freq[tid] += f

    def encode(self, text):
        toks = ["<BOS>"] + self.tokenize(self.preprocess(text)) + ["<EOS>"]
        return [self.token_to_id.get(t, self.token_to_id["<UNK>"]) for t in toks]

    def decode(self, ids):
        return " ".join(self.id_to_token.get(i, "<UNK>") for i in ids)


# -------------------------
# Modified Kneser-Ney-ish model + cache + beam
# -------------------------
class MKNGenerator:
    def __init__(self, tokenizer, max_n=5, discount=0.75, cache_lambda=0.2):
        self.tok = tokenizer
        self.max_n = max_n
        self.discount = discount
        self.cache_lambda = cache_lambda
        # counts[n-1][prefix_tuple] = Counter(next_id -> count)
        self.counts = [defaultdict(Counter) for _ in range(self.max_n)]
        self.vocab_size = len(self.tok.token_to_id)
        # continuation sets for unigram kn
        self.continuation_sets = defaultdict(set)
        self.total_bigram_types = 0
        # precompute unigram ordering
        self.top_unigrams = []

    def train(self, texts, shuffle=True):
        if shuffle:
            random.shuffle(texts)
        for text in texts:
            ids = self.tok.encode(text)
            L = len(ids)
            for n in range(1, self.max_n + 1):
                for i in range(L - n + 1):
                    if n == 1:
                        prefix = ()
                    else:
                        prefix = tuple(ids[i:i + n - 1])
                    next_id = ids[i + n - 1]
                    self.counts[n - 1][prefix][next_id] += 1
        # continuation sets (for unigram KN)
        if self.max_n >= 2:
            bigram_layer = self.counts[1]  # 2-gram layer
            for prefix, ctr in bigram_layer.items():
                for nxt in ctr:
                    self.continuation_sets[nxt].add(prefix)
            self.total_bigram_types = sum(len(ctr) for ctr in bigram_layer.values())
        # top unigrams
        self.top_unigrams = [tid for tid, _ in self.tok.unigram_freq.most_common(200)]

    # recursive KN prob
    def kn_prob(self, context, next_id, order):
        # order = n (1..max_n)
        if order == 1:
            if self.total_bigram_types > 0:
                return len(self.continuation_sets.get(next_id, ())) / max(1, self.total_bigram_types)
            # fallback to unigram freq
            tot = sum(self.tok.unigram_freq.values())
            return (self.tok.unigram_freq.get(next_id, 0) + 1) / (tot + self.vocab_size)
        layer = self.counts[order - 1]
        prefix = tuple(context[-(order - 1):]) if order > 1 else ()
        prefix_cnt = sum(layer.get(prefix, {}).values())
        if prefix_cnt > 0:
            c_hw = layer[prefix].get(next_id, 0)
            D = self.discount
            prob = max(c_hw - D, 0) / prefix_cnt
            N1plus = len(layer[prefix])  # number of distinct continuations
            lambda_w = (D * N1plus) / prefix_cnt
            backoff = self.kn_prob(context[1:], next_id, order - 1)
            return prob + lambda_w * backoff
        else:
            # backoff immediately
            return self.kn_prob(context[1:], next_id, order - 1)

    def cache_prob(self, recent_ids, next_id):
        if not recent_ids:
            return 0.0
        cnt = recent_ids.count(next_id)
        return cnt / len(recent_ids)

    def score_next(self, context, next_id, recent_ids):
        p_kn = self.kn_prob(context, next_id, min(self.max_n, len(context) + 1))
        p_cache = self.cache_prob(recent_ids, next_id)
        return (1 - self.cache_lambda) * p_kn + self.cache_lambda * p_cache

    # beam search generation
    def generate(self, start_text="", beam_width=6, max_len=40, candidate_expand=50, recent_cache_len=100):
        context_ids = self.tok.encode(start_text)
        # remove final EOS from context so generation can end naturally
        if context_ids and context_ids[-1] == self.tok.token_to_id["<EOS>"]:
            context_ids = context_ids[:-1]
        # beam entries: (logprob, ids)
        beams = [(0.0, context_ids[:])]
        completed = []
        recent_ids = context_ids[-recent_cache_len:]
        for step in range(max_len):
            new_beams = []
            for logp, ids in beams:
                ctx = ids[-(self.max_n - 1):] if len(ids) > 0 else []
                # build candidate set: continuations from highest order + top unigrams + cache tokens
                candidates = set()
                for n in range(self.max_n, 0, -1):
                    prefix = tuple(ctx[-(n - 1):]) if n > 1 else ()
                    layer = self.counts[n - 1]
                    if prefix in layer:
                        candidates.update(layer[prefix].keys())
                # add top unigrams to avoid emptiness
                candidates.update(self.top_unigrams[:candidate_expand])
                # add cache tokens
                candidates.update(recent_ids)
                # score candidates
                scored = []
                for c in candidates:
                    p = self.score_next(ids, c, recent_ids)
                    if p <= 0:
                        continue
                    # repetition penalty: discourage tokens that appear too often in ids
                    rep_penalty = 1.0
                    rep_count = ids.count(c)
                    if rep_count > 1:
                        rep_penalty = 1.0 / (1 + 0.8 * (rep_count - 1))
                    scored.append((math.log(p) + math.log(rep_penalty), c))
                # pick top expansions for this beam
                scored.sort(reverse=True)
                for add_logp, token in scored[:beam_width]:
                    new_ids = ids + [token]
                    new_logp = logp + add_logp
                    # if token is EOS -> move to completed
                    if token == self.tok.token_to_id["<EOS>"]:
                        completed.append((new_logp, new_ids))
                    else:
                        new_beams.append((new_logp, new_ids))
            # keep top beams
            beams = sorted(new_beams, reverse=True)[:beam_width]
            # update cache: recent tokens from best beam
            if beams:
                # choose best beam to update recent cache heuristically
                recent_ids = (beams[0][1][-recent_cache_len:]) 
            if not beams:
                break
        # combine completed and live beams
        candidates = completed + beams
        if not candidates:
            return ""
        best = max(candidates, key=lambda x: x[0])[1]
        # decode and strip BOS
        if best and best[0] == self.tok.token_to_id["<BOS>"]:
            best = best[1:]
        return self.tok.decode(best)

# -------------------------
# Usage example (если в проекте есть train_texts)
# -------------------------
if __name__ == "__main__":
    try:
        from src.Data_base import train_texts  # ваш список текстов
    except ImportError:
        from Data_base import train_texts  # fallback для прямого запуска из src/
    
    tok = Tokenizer(lowercase=True, min_freq=2)
    tok.build(train_texts)
    model = MKNGenerator(tok, max_n=5, discount=0.75, cache_lambda=0.25)
    print("Training counts...")
    model.train(train_texts)
    print("Generate sample:")
    print(model.generate("жизнь иногда", beam_width=5, max_len=30))
