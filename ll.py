# Evaluate the TF-IDF ranking against manual relevance judgments
ranking = ["D1", "D2"]          # ranking produced by TF-IDF in Question 1
relevance = {"D1": 1, "D2": 0}  # manual relevance judgments

def precision_at_k(ranking, relevance, k):
    hits = sum(relevance[doc] for doc in ranking[:k])
    return hits / k

def reciprocal_rank(ranking, relevance):
    for position, doc in enumerate(ranking, start=1):
        if relevance[doc] == 1:
            return 1.0 / position
    return 0.0

print("Relevance judgments:", relevance)
print("TF-IDF ranking:", ranking)
print(f"Precision@1 = {precision_at_k(ranking, relevance, 1):.2f}")
print(f"Precision@2 = {precision_at_k(ranking, relevance, 2):.2f}")
print(f"Reciprocal rank = {reciprocal_rank(ranking, relevance):.2f}")

query_terms = {"information", "retrieval", "techniques"}
doc_terms = {
    "D1": set("advanced information retrieval methods".split()),
    "D2": set("data mining techniques for analysis".split()),
}
print("\nQuery-term coverage per document:")
for doc, terms in doc_terms.items():
    shared = query_terms & terms
    print(f"  {doc}: matches {len(shared)} of 3 query terms -> {sorted(shared)}")