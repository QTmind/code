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

def idf(term):
    return math.log(N / df[term])

def tfidf_vector(tokens):
    tf = Counter(tokens)
    return {t: c * idf(t) for t, c in tf.items()}

query_vec = tfidf_vector(tokenize(query))
doc_vecs = {d: tfidf_vector(t) for d, t in doc_tokens.items()}

print("Query term weights:")
for term in tokenize(query):
    print(f"  {term:12s} df={df[term]}, IDF={idf(term):.4f}")

print("\nRanking scores (dot product):")
scores = {}
for d, vec in doc_vecs.items():
    scores[d] = sum(w * vec.get(t, 0.0) for t, w in query_vec.items())
    print(f"  {d}: {scores[d]:.4f}")

ranked = sorted(scores, key=scores.get, reverse=True)
print("\nFinal ranking:", " > ".join(ranked))