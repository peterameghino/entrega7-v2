"""Doble en memoria del SDK de Pinecone v10 (solo la superficie que usa `rag.pinecone_store`). Sin red ni claves.

Reproduce las formas de respuesta del SDK real: `indexes.exists/create/describe`, `index(host=)` y en el plano de
datos `upsert`, `query` (similitud coseno), `fetch`, `list` paginado y `delete`. Registra cada llamada para que los
tests verifiquen lotes, idempotencia y que nunca se crea ni se borra nada de más.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


class FakeIndex:
    def __init__(self, dimension: int, page_size: int = 7) -> None:
        self.dimension = dimension
        self.page_size = page_size  # páginas chicas: obliga a seguir la paginación de list()
        self.namespaces: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}
        self.calls: list[tuple[str, Any]] = []
        self.fail_with: Exception | None = None

    def _check(self, name: str, detail: Any = None) -> None:
        self.calls.append((name, detail))
        if self.fail_with is not None:
            raise self.fail_with

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str = "", **kwargs: Any) -> SimpleNamespace:
        self._check("upsert", len(vectors))
        store = self.namespaces.setdefault(namespace, {})
        for v in vectors:
            assert len(v["values"]) == self.dimension, "dimensión distinta a la del índice"
            assert all(isinstance(x, (str, int, float, bool)) for x in v["metadata"].values()), "metadata inválida"
            store[v["id"]] = (list(v["values"]), dict(v["metadata"]))
        return SimpleNamespace(upserted_count=len(vectors))

    def query(
        self, *, vector: list[float], top_k: int, namespace: str = "", include_metadata: bool = False, **kwargs: Any
    ) -> SimpleNamespace:
        self._check("query", top_k)
        store = self.namespaces.get(namespace, {})
        scored = sorted(((_cosine(vector, v), vid) for vid, (v, _) in store.items()), key=lambda t: (-t[0], t[1]))
        return SimpleNamespace(
            matches=[
                SimpleNamespace(id=vid, score=score, metadata=dict(store[vid][1]) if include_metadata else None)
                for score, vid in scored[:top_k]
            ]
        )

    def fetch(self, *, ids: list[str], namespace: str = "", **kwargs: Any) -> SimpleNamespace:
        self._check("fetch", len(ids))
        store = self.namespaces.get(namespace, {})
        return SimpleNamespace(
            vectors={i: SimpleNamespace(id=i, metadata=dict(store[i][1])) for i in ids if i in store}
        )

    def list(self, *, namespace: str = "", **kwargs: Any):
        self._check("list", namespace)
        ids = sorted(self.namespaces.get(namespace, {}))
        for start in range(0, len(ids), self.page_size):
            yield SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in ids[start : start + self.page_size]])

    def delete(
        self, *, ids: list[str] | None = None, delete_all: bool = False, namespace: str = "", **kwargs: Any
    ) -> None:
        self._check("delete", "all" if delete_all else list(ids or []))
        store = self.namespaces.setdefault(namespace, {})
        if delete_all:
            store.clear()
        for i in ids or []:
            store.pop(i, None)


def index_model(
    name: str, dimension: int = 768, metric: str = "cosine", ready: bool = True, field: str = "_values"
) -> SimpleNamespace:
    """Forma de `IndexModel` del SDK v10: dimensión y métrica en `schema.fields` (`_values` = API de vectores).

    Como el servicio real, un índice de vectores densos se describe además con el campo implícito `_sparse_values`.
    """
    fields: dict[str, SimpleNamespace] = {field: SimpleNamespace(dimension=dimension, metric=metric)}
    if field == "_values":
        fields["_sparse_values"] = SimpleNamespace(description=None)
    return SimpleNamespace(
        name=name,
        host=f"{name}-fake.svc.example.test" if ready else None,
        status=SimpleNamespace(ready=ready, state="Ready" if ready else "Initializing"),
        schema=SimpleNamespace(fields=fields),
        deployment=SimpleNamespace(cloud="aws", region="us-east-1"),
    )


class _Indexes:
    def __init__(self, client: FakePinecone) -> None:
        self.client = client

    def exists(self, name: str) -> bool:
        self.client.calls.append(("exists", name))
        return name in self.client.models

    def create(self, *, name: str, schema: dict[str, Any], deployment: dict[str, str], **kwargs: Any) -> Any:
        assert not {"dimension", "metric", "spec"} & set(kwargs), "parámetros obsoletos del SDK v10"
        ((field, spec),) = schema["fields"].items()
        dimension, metric = spec["dimension"], spec["metric"]
        self.client.calls.append(("create", {"name": name, "field": field, **spec, **deployment}))
        self.client.models[name] = index_model(name, dimension, metric, field=field)
        self.client.data[name] = FakeIndex(dimension)
        return self.client.models[name]

    def describe(self, name: str) -> Any:
        self.client.calls.append(("describe", name))
        return self.client.models[name]


class FakePinecone:
    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.data: dict[str, FakeIndex] = {}
        self.calls: list[tuple[str, Any]] = []
        self.indexes = _Indexes(self)

    def add_index(
        self, name: str, dimension: int = 768, metric: str = "cosine", ready: bool = True, field: str = "_values"
    ) -> FakeIndex:
        self.models[name] = index_model(name, dimension, metric, ready, field)
        self.data[name] = FakeIndex(dimension)
        return self.data[name]

    def index(self, *, host: str) -> FakeIndex:
        self.calls.append(("index", host))
        name = next(n for n, m in self.models.items() if m.host == host)
        return self.data[name]
