import logging
from dataclasses import fields
from typing import Any

import numpy as np
import pytest
from haystack import Document, default_to_dict
from haystack.dataclasses.sparse_embedding import SparseEmbedding
from pymilvus import RRFRanker, WeightedRanker
from pymilvus.client.abstract import BaseRanker

from milvus_haystack import MilvusDocumentStore
from milvus_haystack.document_store import MilvusStoreError
from milvus_haystack.function import BM25BuiltInFunction
from milvus_haystack.milvus_embedding_retriever import (
    MilvusEmbeddingRetriever,
    MilvusHybridRetriever,
    MilvusSparseEmbeddingRetriever,
)

logger = logging.getLogger(__name__)

DEFAULT_CONNECTION_ARGS = {
    "uri": "http://localhost:19530",  # This uri works for Milvus docker service
    # "uri": "./milvus_test.db",  # This uri works for Milvus Lite
}


def l2_normalization(x: list[float]) -> list[float]:
    v = np.array(x)
    l2_norm = np.linalg.norm(v)
    if l2_norm == 0:
        return np.zeros_like(v)
    normalized_v = v / l2_norm
    return normalized_v.tolist()


def assert_docs_equal_except_score(doc1: Document, doc2: Document):
    field_names = [field.name for field in fields(Document) if field.name != "score"]

    for field_name in field_names:
        value1 = getattr(doc1, field_name)
        value2 = getattr(doc2, field_name)
        assert value1 == value2


class TestMilvusEmbeddingTests:
    @pytest.fixture
    def document_store(self) -> MilvusDocumentStore:
        return MilvusDocumentStore(
            collection_name="TestMilvusEmbedding",
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
        )

    def test_run(self, document_store: MilvusDocumentStore):
        documents = []
        for i in range(10):
            doc = Document(
                content="A Foo Document",
                meta={
                    "name": f"name_{i}",
                    "page": "100",
                    "chapter": "intro",
                    "number": 2,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 63 + [0.1 * i]),
            )
            documents.append(doc)
        document_store.write_documents(documents)
        retriever = MilvusEmbeddingRetriever(
            document_store,
        )
        query_embedding = l2_normalization([0.5] * 64)
        res = retriever.run(query_embedding)
        assert len(res["documents"]) == 10
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    def test_run_sets_score_without_mutation_warning(self, document_store: MilvusDocumentStore, recwarn):
        document = Document(content="A scored document", embedding=l2_normalization([0.5] * 64))
        document_store.write_documents([document])

        result = MilvusEmbeddingRetriever(document_store).run(l2_normalization([0.5] * 64))

        assert document.score is None
        assert result["documents"][0].score is not None
        assert not any("Mutating attribute 'score'" in str(warning.message) for warning in recwarn)

    @pytest.mark.parametrize("search_params", [None, {"params": {}}], ids=["default", "explicit-without-metric"])
    def test_run_preserves_scores_when_reopening_collection(
        self, document_store: MilvusDocumentStore, search_params: dict[str, Any] | None
    ):
        query_embedding = [1.0, 0.0, 0.0, 0.0]
        document_store.write_documents(
            [
                Document(id="closest", content="Closest document", embedding=query_embedding),
                Document(id="orthogonal", content="Orthogonal document", embedding=[0.0, 1.0, 0.0, 0.0]),
            ]
        )
        original_documents = MilvusEmbeddingRetriever(document_store).run(query_embedding)["documents"]

        reopened_store = MilvusDocumentStore(
            collection_name=document_store.collection_name,
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            search_params=search_params,
        )
        reopened_documents = MilvusEmbeddingRetriever(reopened_store).run(query_embedding)["documents"]

        expected_ids = ["closest", "orthogonal"]
        expected_scores = pytest.approx([1.0, 0.5])
        assert [document.id for document in original_documents] == expected_ids
        assert [document.score for document in original_documents] == expected_scores
        assert [document.id for document in reopened_documents] == expected_ids
        assert [document.score for document in reopened_documents] == expected_scores

    def test_run_using_filters(self, document_store: MilvusDocumentStore):
        """Test that filters are properly applied at runtime"""
        documents = []
        for i in range(10):
            doc = Document(
                content=f"Document {i}",
                meta={
                    "name": f"name_{i}",
                    "page": str(100 + i),
                    "chapter": "intro" if i < 5 else "outro",
                    "number": i,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 63 + [0.1 * i]),
            )
            documents.append(doc)
        document_store.write_documents(documents)

        # Test with runtime filters
        retriever = MilvusEmbeddingRetriever(document_store)
        query_embedding = l2_normalization([0.5] * 64)

        # Filter: chapter == "intro" (should return 5 documents)
        filters: dict[str, Any] = {"field": "chapter", "operator": "==", "value": "intro"}
        res = retriever.run(query_embedding, filters=filters)
        assert len(res["documents"]) == 5
        for doc in res["documents"]:
            assert doc.meta["chapter"] == "intro"

        # Filter: number >= 5 (should return 5 documents)
        filters = {"field": "number", "operator": ">=", "value": 5}  # type: ignore[no-redef]
        res = retriever.run(query_embedding, filters=filters)
        assert len(res["documents"]) == 5
        for doc in res["documents"]:
            assert doc.meta["number"] >= 5

    def test_to_dict(self, document_store: MilvusDocumentStore):
        expected_dict = {
            "type": "milvus_haystack.document_store.MilvusDocumentStore",
            "init_parameters": {
                "collection_name": "TestMilvusEmbedding",
                "collection_description": "",
                "collection_properties": None,
                "connection_args": DEFAULT_CONNECTION_ARGS,
                "consistency_level": "Strong",
                "index_params": None,
                "search_params": None,
                "drop_old": False,
                "primary_field": "id",
                "text_field": "text",
                "vector_field": "vector",
                "enable_dynamic_field": True,
                "sparse_vector_field": None,
                "sparse_index_params": None,
                "sparse_search_params": None,
                "builtin_function": [],
                "partition_key_field": None,
                "partition_names": None,
                "replica_number": 1,
                "timeout": None,
            },
        }
        retriever = MilvusEmbeddingRetriever(document_store)
        result = retriever.to_dict()

        assert result["type"] == "milvus_haystack.milvus_embedding_retriever.MilvusEmbeddingRetriever"
        assert result["init_parameters"]["document_store"] == expected_dict
        assert result["init_parameters"]["filters"] is None
        assert result["init_parameters"]["top_k"] == 10

    def test_from_dict(self, document_store: MilvusDocumentStore):
        retriever_dict = {
            "type": "milvus_haystack.milvus_embedding_retriever.MilvusEmbeddingRetriever",
            "init_parameters": {
                "document_store": {
                    "type": "milvus_haystack.document_store.MilvusDocumentStore",
                    "init_parameters": {
                        "collection_name": "TestMilvusEmbedding",
                        "collection_description": "",
                        "collection_properties": None,
                        "connection_args": DEFAULT_CONNECTION_ARGS,
                        "consistency_level": "Strong",
                        "index_params": None,
                        "search_params": None,
                        "drop_old": False,
                        "primary_field": "id",
                        "text_field": "text",
                        "vector_field": "vector",
                        "enable_dynamic_field": True,
                        "sparse_vector_field": None,
                        "sparse_index_params": None,
                        "sparse_search_params": None,
                        "builtin_function": [],
                        "partition_key_field": None,
                        "partition_names": None,
                        "replica_number": 1,
                        "timeout": None,
                    },
                },
                "filters": None,
                "top_k": 10,
            },
        }

        retriever = MilvusEmbeddingRetriever(document_store)

        reconstructed_retriever = MilvusEmbeddingRetriever.from_dict(retriever_dict)
        for field in vars(reconstructed_retriever):
            if field.startswith("__"):
                continue
            elif field == "document_store":
                for doc_store_field in vars(document_store):
                    if doc_store_field.startswith("__") or doc_store_field == "_milvus_client":
                        continue
                    if doc_store_field == "builtin_function":
                        for func, func_reconstructed in zip(
                            getattr(document_store, doc_store_field),
                            getattr(reconstructed_retriever.document_store, doc_store_field),
                            strict=True,
                        ):
                            for k, v in func.to_dict().items():
                                if k == "function_name":
                                    continue
                                assert v == func_reconstructed.to_dict()[k]
                    elif doc_store_field == "drop_old":
                        assert reconstructed_retriever.document_store.drop_old is False
                    else:
                        assert getattr(reconstructed_retriever.document_store, doc_store_field) == getattr(
                            document_store, doc_store_field
                        )
            else:
                assert getattr(reconstructed_retriever, field) == getattr(retriever, field)


class TestMilvusSparseEmbeddingTests:
    @pytest.fixture
    def document_store(self) -> MilvusDocumentStore:
        return MilvusDocumentStore(
            collection_name="TestMilvusSparseEmbedding",
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
            sparse_vector_field="sparse_vector",
        )

    @pytest.fixture
    def documents(self) -> list[Document]:
        documents = []
        for i in range(10):
            doc = Document(
                content="A Foo Document",
                meta={
                    "name": f"name_{i}",
                    "page": "100",
                    "chapter": "intro",
                    "number": 2,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 64),
                sparse_embedding=SparseEmbedding(indices=[0, 1, 2 + i], values=[1.0, 2.0, 3.0]),
            )
            documents.append(doc)
        return documents

    def test_run(self, document_store: MilvusDocumentStore, documents: list[Document]):
        document_store.write_documents(documents)
        retriever = MilvusSparseEmbeddingRetriever(
            document_store,
        )
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2 + 5], values=[1.0, 2.0, 3.0])
        res = retriever.run(sparse_query_embedding)
        assert len(res["documents"]) == 10
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    def test_run_using_filters(self, document_store: MilvusDocumentStore):
        """Test that filters are properly applied at runtime for sparse retrieval"""
        documents = []
        for i in range(10):
            doc = Document(
                content=f"Document {i}",
                meta={
                    "name": f"name_{i}",
                    "page": str(100 + i),
                    "chapter": "intro" if i < 5 else "outro",
                    "number": i,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 64),
                sparse_embedding=SparseEmbedding(indices=[0, 1, 2 + i], values=[1.0, 2.0, 3.0]),
            )
            documents.append(doc)
        document_store.write_documents(documents)

        # Test with runtime filters
        retriever = MilvusSparseEmbeddingRetriever(document_store)
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2 + 5], values=[1.0, 2.0, 3.0])

        # Filter: chapter == "outro" (should return 5 documents)
        filters: dict[str, Any] = {"field": "chapter", "operator": "==", "value": "outro"}
        res = retriever.run(sparse_query_embedding, filters=filters)
        assert len(res["documents"]) == 5
        for doc in res["documents"]:
            assert doc.meta["chapter"] == "outro"

        # Filter: number < 3 (should return 3 documents)
        filters = {"field": "number", "operator": "<", "value": 3}  # type: ignore[no-redef]
        res = retriever.run(sparse_query_embedding, filters=filters)
        assert len(res["documents"]) == 3
        for doc in res["documents"]:
            assert doc.meta["number"] < 3

    def test_fail_without_sparse_field(self, documents: list[Document]):
        document_store = MilvusDocumentStore(
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
            vector_field="vector",
            # Missing sparse_vector_field
        )
        document_store.write_documents(documents)
        retriever = MilvusSparseEmbeddingRetriever(
            document_store,
        )
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2], values=[1.0, 2.0, 3.0])
        with pytest.raises(MilvusStoreError):
            retriever.run(
                query_sparse_embedding=sparse_query_embedding,
            )

    def test_to_dict(self, document_store: MilvusDocumentStore):
        expected_dict = {
            "type": "milvus_haystack.document_store.MilvusDocumentStore",
            "init_parameters": {
                "collection_name": "TestMilvusSparseEmbedding",
                "collection_description": "",
                "collection_properties": None,
                "connection_args": DEFAULT_CONNECTION_ARGS,
                "consistency_level": "Strong",
                "index_params": None,
                "search_params": None,
                "drop_old": False,
                "primary_field": "id",
                "text_field": "text",
                "vector_field": "vector",
                "enable_dynamic_field": True,
                "sparse_vector_field": "sparse_vector",
                "sparse_index_params": None,
                "sparse_search_params": None,
                "builtin_function": [],
                "partition_key_field": None,
                "partition_names": None,
                "replica_number": 1,
                "timeout": None,
            },
        }
        retriever = MilvusSparseEmbeddingRetriever(document_store)
        result = retriever.to_dict()

        assert result["type"] == "milvus_haystack.milvus_embedding_retriever.MilvusSparseEmbeddingRetriever"
        assert result["init_parameters"]["document_store"] == expected_dict
        assert result["init_parameters"]["filters"] is None
        assert result["init_parameters"]["top_k"] == 10

    def test_from_dict(self, document_store: MilvusDocumentStore):
        retriever_dict = {
            "type": "milvus_haystack.milvus_embedding_retriever.MilvusSparseEmbeddingRetriever",
            "init_parameters": {
                "document_store": {
                    "type": "milvus_haystack.document_store.MilvusDocumentStore",
                    "init_parameters": {
                        "collection_name": "TestMilvusSparseEmbedding",
                        "collection_description": "",
                        "collection_properties": None,
                        "connection_args": DEFAULT_CONNECTION_ARGS,
                        "consistency_level": "Strong",
                        "index_params": None,
                        "search_params": None,
                        "drop_old": False,
                        "primary_field": "id",
                        "text_field": "text",
                        "vector_field": "vector",
                        "enable_dynamic_field": True,
                        "sparse_vector_field": "sparse_vector",
                        "sparse_index_params": None,
                        "sparse_search_params": None,
                        "builtin_function": [],
                        "partition_key_field": None,
                        "partition_names": None,
                        "replica_number": 1,
                        "timeout": None,
                    },
                },
                "filters": None,
                "top_k": 10,
            },
        }

        retriever = MilvusSparseEmbeddingRetriever(document_store)

        reconstructed_retriever = MilvusSparseEmbeddingRetriever.from_dict(retriever_dict)
        for field in vars(reconstructed_retriever):
            if field.startswith("__"):
                continue
            elif field == "document_store":
                for doc_store_field in vars(document_store):
                    if doc_store_field.startswith("__") or doc_store_field == "_milvus_client":
                        continue
                    if doc_store_field == "builtin_function":
                        for func, func_reconstructed in zip(
                            getattr(document_store, doc_store_field),
                            getattr(reconstructed_retriever.document_store, doc_store_field),
                            strict=True,
                        ):
                            for k, v in func.to_dict().items():
                                if k == "function_name":
                                    continue
                                assert v == func_reconstructed.to_dict()[k]
                    elif doc_store_field == "drop_old":
                        assert reconstructed_retriever.document_store.drop_old is False
                    else:
                        assert getattr(reconstructed_retriever.document_store, doc_store_field) == getattr(
                            document_store, doc_store_field
                        )
            else:
                assert getattr(reconstructed_retriever, field) == getattr(retriever, field)


class TestMilvusHybridTests:
    @pytest.fixture
    def document_store(self) -> MilvusDocumentStore:
        return MilvusDocumentStore(
            collection_name="TestMilvusHybrid",
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
            vector_field="vector",
            sparse_vector_field="sparse_vector",
        )

    @pytest.fixture
    def documents(self) -> list[Document]:
        documents = []
        for i in range(10):
            doc = Document(
                content="A Foo Document",
                meta={
                    "name": f"name_{i}",
                    "page": "100",
                    "chapter": "intro",
                    "number": 2,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 63 + [0.45 + 0.01 * i]),
                sparse_embedding=SparseEmbedding(indices=[0, 1, 2 + i], values=[1.0, 2.0, 3.0]),
            )
            documents.append(doc)
        return documents

    def test_run(self, document_store: MilvusDocumentStore, documents: list[Document]):
        document_store.write_documents(documents)
        retriever = MilvusHybridRetriever(
            document_store,
        )
        query_embedding = l2_normalization([0.5] * 64)
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2 + 5], values=[1.0, 2.0, 3.0])
        res = retriever.run(
            query_embedding=query_embedding,
            query_sparse_embedding=sparse_query_embedding,
        )
        assert len(res["documents"]) == 10
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    def test_run_using_filters(self, document_store: MilvusDocumentStore):
        """Test that filters are properly applied at runtime for hybrid retrieval"""
        documents = []
        for i in range(10):
            doc = Document(
                content=f"Hybrid Document {i}",
                meta={
                    "name": f"name_{i}",
                    "page": str(100 + i),
                    "chapter": "intro" if i < 5 else "outro",
                    "number": i,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 63 + [0.45 + 0.01 * i]),
                sparse_embedding=SparseEmbedding(indices=[0, 1, 2 + i], values=[1.0, 2.0, 3.0]),
            )
            documents.append(doc)
        document_store.write_documents(documents)

        # Test with runtime filters
        retriever = MilvusHybridRetriever(document_store)
        query_embedding = l2_normalization([0.5] * 64)
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2 + 5], values=[1.0, 2.0, 3.0])

        # Filter: chapter == "intro" (should return 5 documents)
        filters: dict[str, Any] = {"field": "chapter", "operator": "==", "value": "intro"}
        res = retriever.run(
            query_embedding=query_embedding,
            query_sparse_embedding=sparse_query_embedding,
            filters=filters,
        )
        assert len(res["documents"]) == 5
        for doc in res["documents"]:
            assert doc.meta["chapter"] == "intro"

        # Filter: number in [2, 4, 6, 8] (should return 4 documents)
        filters = {"field": "number", "operator": "in", "value": [2, 4, 6, 8]}  # type: ignore[no-redef]
        res = retriever.run(
            query_embedding=query_embedding,
            query_sparse_embedding=sparse_query_embedding,
            filters=filters,
        )
        assert len(res["documents"]) == 4
        for doc in res["documents"]:
            assert doc.meta["number"] in [2, 4, 6, 8]

    def test_fail_without_sparse_field(self, documents: list[Document]):
        document_store = MilvusDocumentStore(
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
            vector_field="vector",
            # Missing sparse_vector_field
        )
        document_store.write_documents(documents)
        retriever = MilvusHybridRetriever(
            document_store,
        )
        query_embedding = l2_normalization([0.5] * 64)
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2], values=[1.0, 2.0, 3.0])
        with pytest.raises(MilvusStoreError):
            retriever.run(
                query_embedding=query_embedding,
                query_sparse_embedding=sparse_query_embedding,
            )

    def test_to_dict(self, document_store: MilvusDocumentStore):
        expected_dict = {
            "type": "milvus_haystack.document_store.MilvusDocumentStore",
            "init_parameters": {
                "collection_name": "TestMilvusHybrid",
                "collection_description": "",
                "collection_properties": None,
                "connection_args": DEFAULT_CONNECTION_ARGS,
                "consistency_level": "Strong",
                "index_params": None,
                "search_params": None,
                "drop_old": False,
                "primary_field": "id",
                "text_field": "text",
                "vector_field": "vector",
                "enable_dynamic_field": True,
                "sparse_vector_field": "sparse_vector",
                "sparse_index_params": None,
                "sparse_search_params": None,
                "builtin_function": [],
                "partition_key_field": None,
                "partition_names": None,
                "replica_number": 1,
                "timeout": None,
            },
        }
        retriever = MilvusHybridRetriever(document_store)
        result = retriever.to_dict()

        assert result["type"] == "milvus_haystack.milvus_embedding_retriever.MilvusHybridRetriever"
        assert result["init_parameters"]["document_store"] == expected_dict
        assert result["init_parameters"]["filters"] is None
        assert result["init_parameters"]["top_k"] == 10
        assert result["init_parameters"]["reranker"] == default_to_dict(RRFRanker(), k=60)

    def test_from_dict(self, document_store: MilvusDocumentStore):
        retriever_dict = {
            "type": "milvus_haystack.milvus_embedding_retriever.MilvusHybridRetriever",
            "init_parameters": {
                "document_store": {
                    "type": "milvus_haystack.document_store.MilvusDocumentStore",
                    "init_parameters": {
                        "collection_name": "TestMilvusHybrid",
                        "collection_description": "",
                        "collection_properties": None,
                        "connection_args": DEFAULT_CONNECTION_ARGS,
                        "consistency_level": "Strong",
                        "index_params": None,
                        "search_params": None,
                        "drop_old": False,
                        "primary_field": "id",
                        "text_field": "text",
                        "vector_field": "vector",
                        "enable_dynamic_field": True,
                        "sparse_vector_field": "sparse_vector",
                        "sparse_index_params": None,
                        "sparse_search_params": None,
                        "builtin_function": [],
                        "partition_key_field": None,
                        "partition_names": None,
                        "replica_number": 1,
                        "timeout": None,
                    },
                },
                "filters": None,
                "top_k": 10,
                "reranker": {"type": "pymilvus.client.abstract.RRFRanker", "init_parameters": {}},
            },
        }

        retriever = MilvusHybridRetriever(document_store)

        reconstructed_retriever = MilvusHybridRetriever.from_dict(retriever_dict)
        for field in vars(reconstructed_retriever):
            if field.startswith("__"):
                continue
            elif field == "document_store":
                for doc_store_field in vars(document_store):
                    if doc_store_field.startswith("__") or doc_store_field == "_milvus_client":
                        continue
                    if doc_store_field == "builtin_function":
                        for func, func_reconstructed in zip(
                            getattr(document_store, doc_store_field),
                            getattr(reconstructed_retriever.document_store, doc_store_field),
                            strict=True,
                        ):
                            for k, v in func.to_dict().items():
                                if k == "function_name":
                                    continue
                                assert v == func_reconstructed.to_dict()[k]
                    elif doc_store_field == "drop_old":
                        assert reconstructed_retriever.document_store.drop_old is False
                    else:
                        assert getattr(reconstructed_retriever.document_store, doc_store_field) == getattr(
                            document_store, doc_store_field
                        )
            elif field == "reranker":
                assert default_to_dict(getattr(reconstructed_retriever, field)) == default_to_dict(RRFRanker())
            else:
                assert getattr(reconstructed_retriever, field) == getattr(retriever, field)

    def test_run_with_topk(self, document_store: MilvusDocumentStore, documents: list[Document]):
        document_store.write_documents(documents)
        retriever = MilvusHybridRetriever(document_store)
        query_embedding = l2_normalization([0.5] * 64)
        sparse_query_embedding = SparseEmbedding(indices=[0, 1, 2 + 5], values=[1.0, 2.0, 3.0])
        res = retriever.run(
            query_embedding=query_embedding,
            query_sparse_embedding=sparse_query_embedding,
            top_k=5,
        )
        assert len(res["documents"]) == 5
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    @pytest.mark.parametrize(
        "reranker",
        [RRFRanker(k=20), WeightedRanker(0.35, 0.65, norm_score=False)],
    )
    def test_ranker_parameters_round_trip(self, document_store: MilvusDocumentStore, reranker: BaseRanker):
        retriever = MilvusHybridRetriever(document_store, reranker=reranker)

        reconstructed = MilvusHybridRetriever.from_dict(retriever.to_dict())

        assert reconstructed.reranker.dict() == reranker.dict()


class TestMilvusBuiltInFunction:
    @pytest.fixture
    def document_store(self) -> MilvusDocumentStore:
        document_store = MilvusDocumentStore(
            collection_name="TestMilvusBuiltInFunction",
            connection_args=DEFAULT_CONNECTION_ARGS,
            consistency_level="Strong",
            drop_old=True,
            text_field="text",
            vector_field="vector",
            sparse_vector_field="sparse",
            # sparse_search_params={
            #     "metric_type": "BM25",
            # },
            sparse_index_params={
                "index_type": "SPARSE_INVERTED_INDEX",
                "metric_type": "BM25",
            },
            builtin_function=[
                BM25BuiltInFunction(
                    function_name="bm25_function",
                    input_field_names="text",
                    output_field_names="sparse",
                    # You can customize the analyzer_params and enable_match here.
                    # See https://milvus.io/docs/analyzer-overview.md for more details.
                    # analyzer_params=analyzer_params_custom,
                    # enable_match=True,
                )
            ],
        )
        return document_store

    @pytest.fixture
    def documents(self) -> list[Document]:
        documents = []
        for i in range(10):
            doc = Document(
                content=f"Foo Document{i}",
                meta={
                    "name": f"name_{i}",
                    "page": "100",
                    "chapter": "intro",
                    "number": 2,
                    "date": "1969-07-21T20:17:40",
                },
                embedding=l2_normalization([0.5] * 64),
            )
            documents.append(doc)
        return documents

    def test_run_sparse_with_builtin_bm25_function(
        self, document_store: MilvusDocumentStore, documents: list[Document]
    ):
        document_store.write_documents(documents)
        retriever = MilvusSparseEmbeddingRetriever(
            document_store,
        )
        res = retriever.run(query_text="Document5")
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    def test_run_hybrid_with_builtin_bm25_function(
        self, document_store: MilvusDocumentStore, documents: list[Document]
    ):
        document_store.write_documents(documents)
        retriever = MilvusHybridRetriever(
            document_store,
        )
        query_embedding = l2_normalization([0.5] * 64)
        res = retriever.run(query_embedding, query_text="Document5")
        assert len(res["documents"]) == 10
        assert_docs_equal_except_score(res["documents"][0], documents[5])

    def test_to_dict(self, document_store: MilvusDocumentStore):
        expected_dict = {
            "type": "milvus_haystack.document_store.MilvusDocumentStore",
            "init_parameters": {
                "collection_name": "TestMilvusBuiltInFunction",
                "collection_description": "",
                "collection_properties": None,
                "connection_args": DEFAULT_CONNECTION_ARGS,
                "consistency_level": "Strong",
                "index_params": None,
                "search_params": None,
                "drop_old": False,
                "primary_field": "id",
                "text_field": "text",
                "vector_field": "vector",
                "enable_dynamic_field": True,
                "sparse_vector_field": "sparse",
                "sparse_index_params": {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"},
                "sparse_search_params": None,
                "builtin_function": [
                    {
                        "type": "milvus_haystack.function.BM25BuiltInFunction",
                        "init_parameters": {
                            "function_name": "bm25_function",
                            "input_field_names": "text",
                            "output_field_names": "sparse",
                            "analyzer_params": None,
                            "enable_match": False,
                        },
                    }
                ],
                "partition_key_field": None,
                "partition_names": None,
                "replica_number": 1,
                "timeout": None,
            },
        }
        retriever = MilvusHybridRetriever(document_store)
        result = retriever.to_dict()

        assert result["type"] == "milvus_haystack.milvus_embedding_retriever.MilvusHybridRetriever"
        assert result["init_parameters"]["document_store"] == expected_dict
        assert result["init_parameters"]["filters"] is None
        assert result["init_parameters"]["top_k"] == 10
        assert result["init_parameters"]["reranker"] == default_to_dict(RRFRanker(), k=60)

    def test_from_dict(self, document_store: MilvusDocumentStore):
        retriever_dict = {
            "type": "milvus_haystack.milvus_embedding_retriever.MilvusHybridRetriever",
            "init_parameters": {
                "document_store": {
                    "type": "milvus_haystack.document_store.MilvusDocumentStore",
                    "init_parameters": {
                        "collection_name": "TestMilvusBuiltInFunction",
                        "collection_description": "",
                        "collection_properties": None,
                        "connection_args": DEFAULT_CONNECTION_ARGS,
                        "consistency_level": "Strong",
                        "index_params": None,
                        "search_params": None,
                        "drop_old": False,
                        "primary_field": "id",
                        "text_field": "text",
                        "vector_field": "vector",
                        "enable_dynamic_field": True,
                        "sparse_vector_field": "sparse",
                        "sparse_index_params": {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"},
                        "sparse_search_params": None,
                        "builtin_function": [
                            {
                                "type": "milvus_haystack.function.BM25BuiltInFunction",
                                "init_parameters": {
                                    "function_name": "bm25_function",
                                    "input_field_names": "text",
                                    "output_field_names": "sparse",
                                    "analyzer_params": None,
                                    "enable_match": False,
                                },
                            }
                        ],
                        "partition_key_field": None,
                        "partition_names": None,
                        "replica_number": 1,
                        "timeout": None,
                    },
                },
                "filters": None,
                "top_k": 10,
                "reranker": {"type": "pymilvus.client.abstract.RRFRanker", "init_parameters": {}},
            },
        }

        retriever = MilvusHybridRetriever(document_store)

        reconstructed_retriever = MilvusHybridRetriever.from_dict(retriever_dict)
        for field in vars(reconstructed_retriever):
            if field.startswith("__"):
                continue
            elif field == "document_store":
                for doc_store_field in vars(document_store):
                    if doc_store_field.startswith("__") or doc_store_field == "_milvus_client":
                        continue
                    if doc_store_field == "builtin_function":
                        for func, func_reconstructed in zip(
                            getattr(document_store, doc_store_field),
                            getattr(reconstructed_retriever.document_store, doc_store_field),
                            strict=True,
                        ):
                            for k, v in func.to_dict().items():
                                if k == "function_name":
                                    continue
                                assert v == func_reconstructed.to_dict()[k]
                    elif doc_store_field == "drop_old":
                        assert reconstructed_retriever.document_store.drop_old is False
                    else:
                        assert getattr(reconstructed_retriever.document_store, doc_store_field) == getattr(
                            document_store, doc_store_field
                        )
            elif field == "reranker":
                assert default_to_dict(getattr(reconstructed_retriever, field)) == default_to_dict(RRFRanker())
            else:
                assert getattr(reconstructed_retriever, field) == getattr(retriever, field)
