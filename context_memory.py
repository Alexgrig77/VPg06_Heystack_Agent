"""
Память диалога в Pinecone через интеграцию Haystack (PineconeDocumentStore).
Хранение и поиск контекста по косинусному сходству для продолжения диалога как у персонального помощника.
"""

import os
import uuid
from typing import List, Optional

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.writers import DocumentWriter
from haystack.core.pipeline import Pipeline
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore


OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
DEFAULT_TOP_K = 10
PINECONE_SPEC = {"serverless": {"region": "us-east-1", "cloud": "aws"}}
OPENAI_API_BASE_URL = os.getenv("OPENAI_BASE_URL")


def _document_store(index: Optional[str] = None, namespace: str = "chat_memory") -> PineconeDocumentStore:
    index = index or os.getenv("PINECONE_INDEX_NAME", "rag-index")
    return PineconeDocumentStore(
        index=index,
        namespace=namespace,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=PINECONE_SPEC,
    )


class ContextMemory:
    """
    Запись реплик диалога в Pinecone и выборка релевантного контекста по эмбеддингу запроса (косинусное сходство).
    Для изоляции диалогов используется namespace = str(chat_id); store и pipeline кэшируются по namespace.
    """

    def __init__(
        self,
        index_name: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
    ):
        self._index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "rag-index")
        self._top_k = top_k
        self._stores: dict[str, PineconeDocumentStore] = {}
        self._index_pipelines: dict[str, Pipeline] = {}
        self._query_pipelines: dict[str, Pipeline] = {}

    def _store(self, chat_id: int) -> PineconeDocumentStore:
        ns = str(chat_id)
        if ns not in self._stores:
            self._stores[ns] = _document_store(index=self._index_name, namespace=ns)
        return self._stores[ns]

    def _get_index_pipeline(self, chat_id: int) -> Pipeline:
        ns = str(chat_id)
        if ns not in self._index_pipelines:
            store = self._store(chat_id)
            embedder_kwargs: dict[str, object] = {"model": OPENAI_EMBEDDING_MODEL}
            if OPENAI_API_BASE_URL:
                embedder_kwargs["api_base_url"] = OPENAI_API_BASE_URL
            embedder = OpenAIDocumentEmbedder(**embedder_kwargs)
            writer = DocumentWriter(document_store=store)
            pipe = Pipeline()
            pipe.add_component("embedder", embedder)
            pipe.add_component("writer", writer)
            pipe.connect("embedder.documents", "writer.documents")
            self._index_pipelines[ns] = pipe
        return self._index_pipelines[ns]

    def _get_query_pipeline(self, chat_id: int) -> Pipeline:
        ns = str(chat_id)
        if ns not in self._query_pipelines:
            store = self._store(chat_id)
            text_embedder_kwargs: dict[str, object] = {"model": OPENAI_EMBEDDING_MODEL}
            if OPENAI_API_BASE_URL:
                text_embedder_kwargs["api_base_url"] = OPENAI_API_BASE_URL
            text_embedder = OpenAITextEmbedder(**text_embedder_kwargs)
            retriever = PineconeEmbeddingRetriever(document_store=store, top_k=self._top_k)
            pipe = Pipeline()
            pipe.add_component("text_embedder", text_embedder)
            pipe.add_component("retriever", retriever)
            pipe.connect("text_embedder.embedding", "retriever.query_embedding")
            self._query_pipelines[ns] = pipe
        return self._query_pipelines[ns]

    def add_turn(self, chat_id: int, role: str, text: str) -> None:
        """Сохранить одну реплику (user или assistant) в память (namespace = chat_id)."""
        content = f"{role}: {text}"
        doc = Document(id=str(uuid.uuid4()), content=content, meta={"role": role, "text": text})
        pipe = self._get_index_pipeline(chat_id)
        pipe.run({"embedder": {"documents": [doc]}})

    def get_context(self, chat_id: int, query: str, top_k: Optional[int] = None) -> str:
        """Получить релевантный контекст диалога по запросу (косинусное сходство в namespace chat_id)."""
        pipe = self._get_query_pipeline(chat_id)
        result = pipe.run({"text_embedder": {"text": query}})
        docs: List[Document] = result.get("retriever", {}).get("documents", [])
        if not docs:
            return ""
        lines = []
        for d in docs:
            meta = d.meta or {}
            role = meta.get("role", "user")
            text = meta.get("text", d.content)
            if text:
                lines.append(f"{role}: {text}")
        return "\n".join(lines)
