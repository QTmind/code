import math
from collections import Counter

query = "information retrieval techniques"
documents = {
    "D1": "advanced information retrieval methods",
    "D2": "data mining techniques for analysis",
}

def tokenize(text):
    return text.lower().split()

N = len(documents)
doc_tokens = {d: tokenize(t) for d, t in documents.items()}
df = Counter()
for tokens in doc_tokens.values():
    for term in set(tokens):
        df[term] += 1

def tfidf(tokens):
    tf = Counter(tokens)
    return {t: c * math.log(N / df[t]) for t, c in tf.items()}

query_vec = tfidf(tokenize(query))
doc_vecs = {d: tfidf(t) for d, t in doc_tokens.items()}

def dot(a, b):
    return sum(w * b.get(t, 0.0) for t, w in a.items())

def norm(v):
    return math.sqrt(sum(w * w for w in v.values()))

print(f"Query norm = {norm(query_vec):.4f}")
sims = {}
for d, vec in doc_vecs.items():
    shared = [t for t in query_vec if vec.get(t, 0.0) > 0]
    sims[d] = dot(query_vec, vec) / (norm(query_vec) * norm(vec))
    print(f"\n{d}: shared terms = {shared}")
    print(f"  dot = {dot(query_vec, vec):.4f}, norm = {norm(vec):.4f}")
    print(f"  cosine = {sims[d]:.4f}")

print(f"\nMore aligned with the query: {max(sims, key=sims.get)}")