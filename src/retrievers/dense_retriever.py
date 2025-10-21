from sentence_transformers import SentenceTransformer, util
from .base_retriever import BaseRetriever
import torch

class DenseRetriever(BaseRetriever):
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.corpus_embeddings = None
        self.corpus = []

    def index(self, documents):
        self.corpus = documents
        self.corpus_embeddings = self.model.encode(documents, convert_to_tensor=True)

    def retrieve(self, query, top_k=5):
        query_emb = self.model.encode(query, convert_to_tensor=True)
        scores = util.pytorch_cos_sim(query_emb, self.corpus_embeddings)[0]
        top_results = torch.topk(scores, k=top_k)
        return [
            {"doc": self.corpus[idx], "score": float(scores[idx])}
            for idx in top_results.indices
        ]
