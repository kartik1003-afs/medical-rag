import os
from langchain_community.vectorstores import FAISS
from retrieval.embedding_model import get_embedding_model
from langchain_core.documents import Document

class FAISSRetriever:
    """
    Job-scoped ephemeral FAISS retriever.
    Isolated per task_id to prevent unbounded index growth and cross-query paper leakage.
    """
    def __init__(self, task_id: str = None, hf_token: str = None):
        self.task_id = task_id
        self.embeddings = get_embedding_model(hf_token=hf_token)
        self.vector_store = None

    def add_documents(self, documents: list[Document]):
        if not documents:
            return

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)

    def search(self, query: str, k: int = 3):
        if not self.vector_store:
            return []
        return self.vector_store.similarity_search(query, k=k)

    def search_with_score(self, query: str, k: int = 3):
        if not self.vector_store:
            return []
        return self.vector_store.similarity_search_with_score(query, k=k)

