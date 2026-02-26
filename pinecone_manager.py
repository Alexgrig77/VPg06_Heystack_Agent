"""
Модуль для работы с векторной БД Pinecone: запись и чтение векторов/документов.
Для чат-бота: перед записью в долговременную память проверяется косинусное сходство
с уже сохранёнными фрагментами (низкое → новая информация, высокое → пропуск/обновление).
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Callable, Optional

from pinecone import Pinecone

# Порог косинусного сходства: выше = дубликат/вариация (пропуск или обновление слота),
# ниже = новая информация (записываем). Можно переопределить через env MEMORY_SIMILARITY_THRESHOLD.
SIMILARITY_THRESHOLD = float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.85"))

# Опционально: эмбеддинги через OpenAI (если передан текст)
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class PineconeManager:
    """
    Класс для управления чтением и записью в индекс Pinecone.
    Поддерживает запись векторов и документов (с эмбеддингом), чтение по вектору и по тексту.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        index_host: Optional[str] = None,
        namespace: Optional[str] = None,
        embed_model: str = "text-embedding-3-small",
        embed_dim: Optional[int] = None,
        embedding_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        pool_threads: int = 10,
        connection_pool_maxsize: int = 10,
    ):
        """
        Args:
            api_key: API-ключ Pinecone (по умолчанию из env PINECONE_API_KEY).
            index_name: Имя индекса (по умолчанию из env PINECONE_INDEX_NAME).
            index_host: Хост индекса (приоритет над index_name).
            namespace: Пространство имён по умолчанию для операций.
            embed_model: Модель OpenAI для эмбеддинга текста.
            embed_dim: Размерность эмбеддинга (для проверок; опционально).
            embedding_fn: Своя функция (list[str]) -> list[list[float]]. Если задана, OpenAI не используется.
            pool_threads: Потоки пула для HTTP-клиента.
            connection_pool_maxsize: Размер пула соединений.
        """
        self._api_key = api_key or os.getenv("PINECONE_API_KEY")
        if not self._api_key:
            raise ValueError("Укажите api_key или переменную окружения PINECONE_API_KEY")

        self._pc = Pinecone(api_key=self._api_key)
        self._index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        self._index_host = index_host
        self._namespace = namespace
        self._embed_model = embed_model
        self._embed_dim = embed_dim
        self._embedding_fn = embedding_fn
        self._pool_threads = pool_threads
        self._connection_pool_maxsize = connection_pool_maxsize
        self._index = None

    def _get_index(self):
        """Ленивая инициализация индекса."""
        if self._index is None:
            kwargs = {
                "pool_threads": self._pool_threads,
                "connection_pool_maxsize": self._connection_pool_maxsize,
            }
            if self._index_host:
                self._index = self._pc.Index(host=self._index_host, **kwargs)
            elif self._index_name:
                self._index = self._pc.Index(name=self._index_name, **kwargs)
            else:
                raise ValueError("Укажите index_name или index_host")
        return self._index

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Получить эмбеддинги для списка текстов."""
        if self._embedding_fn:
            return self._embedding_fn(texts)
        if OpenAI is None:
            raise ImportError("Для эмбеддинга по тексту установите openai или передайте embedding_fn")
        client_kw: dict[str, Any] = {"api_key": os.getenv("OPENAI_API_KEY")}
        if os.getenv("OPENAI_BASE_URL"):
            client_kw["base_url"] = os.getenv("OPENAI_BASE_URL")
        client = OpenAI(**client_kw)
        result = client.embeddings.create(input=texts, model=self._embed_model)
        order = {e.index: e.embedding for e in result.data}
        return [order[i] for i in range(len(texts))]

    # --- Запись ---

    def upsert_vectors(
        self,
        vectors: list[dict[str, Any]],
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """
        Записать/обновить векторы. Каждый элемент: {"id": str, "values": list[float], "metadata": dict (опц.)}.
        """
        idx = self._get_index()
        ns = namespace if namespace is not None else self._namespace
        return idx.upsert(vectors=vectors, namespace=ns, **kwargs)

    def upsert_vectors_simple(
        self,
        ids: list[str],
        values: list[list[float]],
        metadatas: Optional[list[dict[str, Any]]] = None,
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """Удобная запись: отдельные списки id, values и опционально metadatas."""
        metadatas = metadatas or [{}] * len(ids)
        if len(metadatas) != len(ids):
            metadatas = (metadatas + [{}] * len(ids))[:len(ids)]
        vectors = [
            {"id": i, "values": v, "metadata": m}
            for i, v, m in zip(ids, values, metadatas)
        ]
        return self.upsert_vectors(vectors, namespace=namespace, **kwargs)

    def upsert_documents(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """Записать документы: тексты преобразуются в эмбеддинги и сохраняются как векторы."""
        embeddings = self._embed_texts(texts)
        return self.upsert_vectors_simple(
            ids=ids, values=embeddings, metadatas=metadatas, namespace=namespace, **kwargs
        )

    def upsert_document(
        self,
        id_: str,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """Записать один документ (текст → эмбеддинг → вектор)."""
        return self.upsert_documents(
            ids=[id_], texts=[text], metadatas=[metadata or {}], namespace=namespace, **kwargs
        )

    def upsert_from_records(
        self,
        records: list[dict[str, Any]],
        id_field: str = "id",
        text_field: str = "text",
        values_field: Optional[str] = "values",
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """
        Записать из списка записей. Каждая запись — dict.
        Если есть values_field — используем как вектор; иначе text_field → эмбеддинг.
        id_field — ключ для id. Остальные поля попадают в metadata.
        """
        ids = []
        values_list: list[list[float]] = []
        metadatas = []
        embed_indices: list[int] = []
        embed_texts: list[str] = []

        skip_keys = {id_field, text_field, values_field or ""}
        for r in records:
            id_val = r.get(id_field)
            if id_val is None:
                continue
            ids.append(str(id_val))
            metadatas.append({k: v for k, v in r.items() if k not in skip_keys})

            if values_field and values_field in r:
                values_list.append(r[values_field])
            else:
                values_list.append([])
                embed_indices.append(len(ids) - 1)
                embed_texts.append(r.get(text_field, ""))

        if embed_texts:
            embeddings = self._embed_texts(embed_texts)
            for idx, vec in zip(embed_indices, embeddings):
                values_list[idx] = vec

        return self.upsert_vectors_simple(
            ids=ids, values=values_list, metadatas=metadatas, namespace=namespace, **kwargs
        )

    def store_fragment_if_new(
        self,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
        fragment_id: Optional[str] = None,
        update_if_similar: bool = False,
        top_k_check: int = 1,
    ) -> dict[str, Any]:
        """
        Запись фрагмента в долговременную память с проверкой на дубликаты.
        Считается косинусное сходство с уже сохранёнными фрагментами (query top_k_check).
        Если сходство >= SIMILARITY_THRESHOLD — считаем дубликатом/вариацией:
          при update_if_similar=True обновляем существующий слот, иначе не записываем.
        Если сходство ниже порога или совпадений нет — записываем как новую информацию.

        Returns:
            dict с ключами: action ("inserted"|"updated"|"skipped"), stored (bool), id (str), is_new (bool),
            при дубликате без обновления: score (float), reason ("duplicate");
            при обновлении: updated=True.
        """
        ns = namespace if namespace is not None else self._namespace
        metadata = metadata or {}
        vec = self._embed_texts([text])[0]
        resp = self.query_by_vector(
            vector=vec,
            top_k=max(1, top_k_check),
            namespace=ns,
            include_metadata=False,
            include_values=False,
        )
        best = resp.matches[0] if resp.matches else None
        best_score = float(best.score) if (best and best.score is not None) else 0.0

        if best and best_score >= SIMILARITY_THRESHOLD:
            existing_id = best.id
            if update_if_similar:
                self.upsert_vectors_simple(
                    ids=[existing_id],
                    values=[vec],
                    metadatas=[metadata],
                    namespace=ns,
                )
                return {
                    "action": "updated",
                    "stored": True,
                    "id": existing_id,
                    "is_new": False,
                    "updated": True,
                    "score": best_score,
                }
            return {
                "action": "skipped",
                "stored": False,
                "id": existing_id,
                "is_new": False,
                "score": best_score,
                "reason": "duplicate",
            }

        new_id = fragment_id or str(uuid.uuid4())
        self.upsert_vectors_simple(
            ids=[new_id],
            values=[vec],
            metadatas=[metadata],
            namespace=ns,
        )
        return {"action": "inserted", "stored": True, "id": new_id, "is_new": True}

    # --- Чтение ---

    def query_by_vector(
        self,
        vector: list[float],
        top_k: int = 10,
        namespace: Optional[str] = None,
        filter_: Optional[dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Поиск по вектору (ближайшие top_k записей)."""
        idx = self._get_index()
        ns = namespace if namespace is not None else self._namespace
        return idx.query(
            vector=vector,
            top_k=top_k,
            namespace=ns,
            filter=filter_,
            include_metadata=include_metadata,
            include_values=include_values,
            **kwargs,
        )

    def query_by_text(
        self,
        text: str,
        top_k: int = 10,
        namespace: Optional[str] = None,
        filter_: Optional[dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Поиск по тексту: текст → эмбеддинг → query по вектору."""
        [vec] = self._embed_texts([text])
        return self.query_by_vector(
            vector=vec,
            top_k=top_k,
            namespace=namespace,
            filter_=filter_,
            include_metadata=include_metadata,
            include_values=include_values,
            **kwargs,
        )

    def query_by_texts(
        self,
        texts: list[str],
        top_k: int = 10,
        namespace: Optional[str] = None,
        filter_: Optional[dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False,
        **kwargs: Any,
    ) -> list[Any]:
        """Пакетный поиск по списку текстов (несколько query подряд)."""
        embeddings = self._embed_texts(texts)
        return [
            self.query_by_vector(
                vector=vec,
                top_k=top_k,
                namespace=namespace,
                filter_=filter_,
                include_metadata=include_metadata,
                include_values=include_values,
                **kwargs,
            )
            for vec in embeddings
        ]

    def fetch(
        self,
        ids: list[str],
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """Получить векторы по списку id."""
        idx = self._get_index()
        ns = namespace if namespace is not None else self._namespace
        return idx.fetch(ids=ids, namespace=ns, **kwargs)

    def fetch_one(self, id_: str, namespace: Optional[str] = None, **kwargs: Any) -> dict:
        """Получить один вектор по id. Возвращает тот же формат, что и fetch (по ключу id)."""
        result = self.fetch(ids=[id_], namespace=namespace, **kwargs)
        return result.get("vectors", {}).get(id_, {})

    def delete(
        self,
        ids: Optional[list[str]] = None,
        filter_: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
        delete_all: bool = False,
        **kwargs: Any,
    ) -> dict:
        """Удалить по id, по filter или всё в namespace (delete_all=True)."""
        idx = self._get_index()
        ns = namespace if namespace is not None else self._namespace
        return idx.delete(
            ids=ids, filter=filter_, namespace=ns, delete_all=delete_all, **kwargs
        )

    @property
    def index(self):
        """Доступ к объекту индекса Pinecone при необходимости низкоуровневых вызовов."""
        return self._get_index()
