import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    def __init__(self, model_name="BAAI/bge-m3", batch_size=16):
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def normalize(self, vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / norms
    
    def embedded(self , texts):

        embs = self.model.encode(
            texts , 
            batch_size=self.batch_size , 
            convert_to_numpy=True,
            normalize_embeddings=False
        )

        return self.normalize(embs)