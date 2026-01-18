from indexing.embedder import EmbeddingEngine
from indexing.faiss_index import FaissIndexer
from indexing.bm25_index import BM25Indexer
from retrieval.fusion import RRFFusion
from retrieval.rerank import ReRanker
from indexing.chunker import RecursiveChunker

class SmartHybridRetriever:
    def __init__(self, chunks, embeddings):
        self.embedder = EmbeddingEngine()
        self.faiss = FaissIndexer(dim=embeddings.shape[1])
        self.faiss.add(embeddings, chunks)

        self.bm25 = BM25Indexer(chunks)
        self.fusion = RRFFusion()
        self.reranker = ReRanker()

    def expand_query(self, query):
        # بسيط الآن (هنخليه LLM later)
        return [
            query,
            "Explain: " + query,
            "Detailed answer about " + query
        ]

    def retrieve(self, query, top_k=5):
        expanded = self.expand_query(query)

        dense_all = []
        sparse_all = []

        for q in expanded:
            q_vec = self.embedder.embed([q])
            dense_all.extend(self.faiss.search(q_vec, top_k=10))
            sparse_all.extend(self.bm25.search(q, top_k=10))

        fused = self.fusion.fuse(dense_all, sparse_all, top_k=15)
        reranked = self.reranker.rerank(query, fused, top_k=top_k)

        return reranked
    
# Example usage:
text = open("data/docs.txt").read()

chunker = RecursiveChunker()
chunks = chunker.chunk_text(text)

embedder = EmbeddingEngine()
embeddings = embedder.embed(chunks)

retriever = SmartHybridRetriever(chunks, embeddings)

results = retriever.retrieve("What is LoRA fine-tuning?")
for r in results:
    print(r)
