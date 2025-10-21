from abc import ABC, abstractmethod
from typing import List, Dict

class BaseRetriever(ABC):
    """Abstract base class for all retrievers."""

    @abstractmethod
    def index(self, documents: List[str]) -> None:
        """Index the provided documents."""
        pass

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve top-k relevant documents for a query."""
        pass
