from src.retrievers.dense_retriever import DenseRetriever
from src.generators.hf_generator import HFGenerator

class ClassicRAGPipeline:
    """Vanilla RAG: retrieve top-k docs and generate from concatenated context."""

    def __init__(self, retriever=None, generator=None):
        self.retriever = retriever or DenseRetriever()
        self.generator = generator or HFGenerator()

    def run(self, query, documents, top_k=5):
        self.retriever.index(documents)
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        context = "\n".join([r["doc"] for r in retrieved])
        return self.generator.generate(query, context)
