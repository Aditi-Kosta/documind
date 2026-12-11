from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.core.db import Database
from app.core.repositories import documents
from app.core.util import new_id
from app.index import lexical, vectors
from app.index.hybrid import retrieve


@pytest.fixture()
def db(tmp_path):
    database = Database(tmp_path / "test.db")
    database.connect()
    yield database
    database.close()


def make_document(db: Database, title: str, category: str = "Work") -> dict:
    document = documents.create_document(
        db,
        sha256=new_id(),
        original_filename="file.pdf",
        rel_path="vault/Work/Offers/file.pdf",
        mime="application/pdf",
        size_bytes=10,
    )
    documents.update_document(
        db, document["id"], title=title, category=category, status="ready"
    )
    return documents.get_document(db, document["id"])


def index(db: Database, document: dict, texts: list[str]) -> list[dict]:
    records = documents.add_chunks(
        db,
        document["id"],
        [
            {"chunk_index": index_, "page_no": index_ + 1, "text": text, "token_count": 20}
            for index_, text in enumerate(texts)
        ],
    )
    lexical.index_chunks(db, document, records)
    return records


def test_lexical_search_finds_stemmed_terms(db):
    document = make_document(db, "Internship offer")
    index(db, document, ["The internship ran from 1 June to 31 July at Acme."])

    hits = lexical.search(db, "internships")
    assert hits
    assert hits[0]["document_id"] == document["id"]
    assert hits[0]["page_no"] == 1


def test_lexical_search_ignores_fts_syntax(db):
    document = make_document(db, "Notes")
    index(db, document, ["Operating systems notes about scheduling."])
    # Characters that would be FTS operators must not raise.
    assert lexical.search(db, 'scheduling AND NEAR("x") * ') is not None


def test_lexical_search_respects_category(db):
    work = make_document(db, "Offer", category="Work")
    study = make_document(db, "Lecture", category="Academics")
    index(db, work, ["internship offer letter from Acme"])
    index(db, study, ["internship lecture notes"])

    hits = lexical.search(db, "internship", category="Academics")
    assert [hit["document_id"] for hit in hits] == [study["id"]]


def test_vector_search_orders_by_similarity(db):
    document = make_document(db, "Vectors")
    records = index(db, document, ["alpha beta", "gamma delta"])
    documents.set_embedding(db, records[0]["id"], np.array([1, 0, 0], dtype=np.float32).tobytes())
    documents.set_embedding(db, records[1]["id"], np.array([0, 1, 0], dtype=np.float32).tobytes())
    db.set_meta("vectors_version", "v1")

    hits = vectors.search(db, np.array([0.95, 0.05, 0], dtype=np.float32), limit=5)
    assert hits
    assert hits[0]["chunk_id"] == records[0]["id"]


def test_vector_search_applies_minimum_similarity(db):
    document = make_document(db, "Vectors")
    records = index(db, document, ["alpha"])
    documents.set_embedding(db, records[0]["id"], np.array([0, 1, 0], dtype=np.float32).tobytes())
    db.set_meta("vectors_version", "v1")

    assert vectors.search(db, np.array([1, 0, 0], dtype=np.float32), min_similarity=0.5) == []


def test_vector_index_invalidates_when_chunks_change(db):
    document = make_document(db, "Vectors")
    records = index(db, document, ["alpha"])
    documents.set_embedding(db, records[0]["id"], np.array([1, 0], dtype=np.float32).tobytes())
    db.set_meta("vectors_version", "v1")
    assert len(vectors.search(db, np.array([1, 0], dtype=np.float32))) == 1

    extra = documents.add_chunks(
        db, document["id"], [{"chunk_index": 5, "page_no": 1, "text": "beta", "token_count": 2}]
    )
    documents.set_embedding(db, extra[0]["id"], np.array([0, 1], dtype=np.float32).tobytes())
    db.set_meta("vectors_version", "v2")
    assert len(vectors.search(db, np.array([0, 1], dtype=np.float32), min_similarity=0.5)) == 1


class FakeClient:
    llm_model = "fake-model"

    def __init__(self, vector):
        self.vector = vector

    async def embed(self, texts, kind="doc"):
        return [np.asarray(self.vector, dtype=np.float32) for _ in texts]


@pytest.mark.asyncio
async def test_hybrid_merges_lexical_and_vector_hits(db):
    offer = make_document(db, "Internship offer")
    books = make_document(db, "Book invoice", category="Personal")

    offer_chunks = index(db, offer, ["The internship runs from June to July at Acme."])
    book_chunks = index(db, books, ["Two textbooks and a notebook were purchased."])

    documents.set_embedding(db, offer_chunks[0]["id"], np.array([1, 0], dtype=np.float32).tobytes())
    documents.set_embedding(db, book_chunks[0]["id"], np.array([0, 1], dtype=np.float32).tobytes())
    db.set_meta("vectors_version", "v1")

    client = FakeClient([0, 1])
    contexts = await retrieve(db, client, "internship", Settings())

    doc_ids = {context["doc_id"] for context in contexts}
    assert offer["id"] in doc_ids, "lexical hit should be present"
    assert books["id"] in doc_ids, "vector hit should be present"
    assert [context["ref"] for context in contexts] == list(range(1, len(contexts) + 1))


@pytest.mark.asyncio
async def test_hybrid_returns_nothing_for_unrelated_query(db):
    document = make_document(db, "Unrelated")
    index(db, document, ["Completely different subject matter about gardening."])

    contexts = await retrieve(db, FakeClient([0, 1]), "quantum chromodynamics", Settings())
    assert contexts == []
