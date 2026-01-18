from sentence_transformers import CrossEncoder

class ReRanker:
    def __init__(self, model_name="BAAI/bge-reranker-large"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, docs, top_k=5):
        pairs = [(query, doc) for doc, _ in docs]
        scores = self.model.predict(pairs)

        ranked = sorted(
            list(zip(docs, scores)),
            key=lambda x: x[1],
            reverse=True
        )

        return [(doc, float(score)) for ((doc, _), score) in ranked[:top_k]]
