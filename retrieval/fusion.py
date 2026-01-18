# هنا بنجمع نتائج Dense + Sparse ونرتّبهم بطريقة ذكية زي أنظمة البحث الاحترافية.
# بدون Fusion:
# FAISS يجيب semantic قريب
# BM25 يجيب lexical قريب
# لكن مفيش نظام يقرر مين الأهم.
# Fusion = توحيد الرؤية.


# 🎯 الهدف

# دمج نتائج البحث من:
# Dense Retriever (FAISS)
# Sparse Retriever (BM25)
# باستخدام:
# 👉 Reciprocal Rank Fusion (RRF) — أقوى طريقة Production


# 🧠 فكرة RRF

# مش بنجمع scores مباشرة (لأن scale مختلف)
# لكن بنجمع حسب ترتيب كل نتيجة.

# المعادلة:
# RRF(d) = Σ 1 / (k + rank_i(d))


# حيث:
# rank_i = ترتيب المستند في كل retriever
# k ثابت (عادة 60) لمنع rank 1 من السيطرة المطلقة

from collections import defaultdict

class RRFFusion:
    def __init__(self, k=60):
        self.k = k

    def fuse(self, dense_results, sparse_results, top_k=10):
        scores = defaultdict(float)

        # Dense ranking
        for rank, (doc, _) in enumerate(dense_results, start=1):
            scores[doc] += 1 / (self.k + rank)

        # Sparse ranking
        for rank, (doc, _) in enumerate(sparse_results, start=1):
            scores[doc] += 1 / (self.k + rank)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return fused[:top_k]
