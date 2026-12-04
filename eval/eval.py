import json
import re

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
col = chromadb.PersistentClient(path="./db").get_or_create_collection("docs_v2")

POOL = 15
KS = (1, 3, 5)


def norm(t):
    return re.sub(r"\s+", " ", t.lower())


def candidates(q):
    res = col.query(query_embeddings=embedder.encode([q]).tolist(), n_results=POOL)
    return res["documents"][0]


def rerank(q, docs):
    scores = reranker.predict([(q, d) for d in docs])
    return [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])]


def first_hit_rank(docs, kw):
    for rank, d in enumerate(docs, start=1):
        if norm(kw) in norm(d):
            return rank
    return None


def run(path="eval_set.json"):
    data = json.load(open(path, encoding="utf-8"))
    ranks = {"baseline": [], "reranked": []}
    for item in data:
        docs = candidates(item["question"])
        ranks["baseline"].append(first_hit_rank(docs, item["keyword"]))
        ranks["reranked"].append(
            first_hit_rank(rerank(item["question"], docs), item["keyword"])
        )

    n = len(data)
    print(f"\n{n} questions\n")
    print(f"{'setup':<10}" + "".join(f"Hit@{k:<5}" for k in KS) + "MRR")
    for name, rs in ranks.items():
        row = "".join(f"{sum(1 for r in rs if r and r <= k)/n:<10.0%}" for k in KS)
        mrr = sum(1 / r for r in rs if r) / n
        print(f"{name:<10}{row}{mrr:.3f}")

    print(f"\nMisses (not in top {POOL}):")
    for item, r in zip(data, ranks["baseline"]):
        if r is None:
            print(" -", item["question"])


if __name__ == "__main__":
    run()