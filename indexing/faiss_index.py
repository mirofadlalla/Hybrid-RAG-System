import faiss
import numpy as np
import pickle

class FaissIndexer:
    def __init__(self, dim):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []

    def add(self, embeddings, texts):
        self.index.add(embeddings.astype(np.float32))
        self.texts.extend(texts)

    def search(self, query_vector, top_k=5):
        scores, indices = self.index.search(query_vector.astype(np.float32), top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            results.append((self.texts[idx], float(scores[0][i])))
        return results

    def save(self, path="faiss.index"):
        faiss.write_index(self.index, path)
        with open("faiss_texts.pkl", "wb") as f:
            pickle.dump(self.texts, f)

    def load(self, path="faiss.index"):
        self.index = faiss.read_index(path)
        with open("faiss_texts.pkl", "rb") as f:
            self.texts = pickle.load(f)
