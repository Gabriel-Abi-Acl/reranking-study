"""Os sinais lexicais explicam a mudança de posição sem consultar o gabarito."""

import pytest

from reranking_study.evidence import rank_evidence
from reranking_study.retrievers import Bm25Retriever
from reranking_study.types import Document

QUESTION = "Qual é o prazo de empréstimo?"
PASSAGES = {
    "recibo": "Qual é o prazo de devolução? Consulte o recibo do empréstimo.",
    "regra": "O prazo de empréstimo para obras do acervo geral é de vinte e um dias corridos.",
}


def test_pair_changes_order_in_readme_example() -> None:
    rule, receipt = rank_evidence(QUESTION, PASSAGES)
    assert (rule["id"], rule["before"], rule["after"]) == ("regra", 2, 1)
    assert (receipt["id"], receipt["before"], receipt["after"]) == ("recibo", 1, 2)
    assert rule["terms"] == receipt["terms"] == ["prazo", "empréstimo"]
    assert rule["pairs"] == ["prazo empréstimo"]
    assert receipt["pairs"] == []
    assert rule["score"] == 3.0
    assert receipt["score"] == 2.0
    assert rule["bm25"] < receipt["bm25"]


def test_candidates_and_original_scores_come_from_bm25_only() -> None:
    bm25 = Bm25Retriever()
    bm25.index([Document(key, text) for key, text in PASSAGES.items()])
    for k in (1, 2, 5):
        rows = rank_evidence(QUESTION, PASSAGES, k=k)
        original = sorted(rows, key=lambda row: row["before"])
        assert [(row["id"], row["bm25"]) for row in original] == [
            (hit.doc_id, hit.score) for hit in bm25.retrieve(QUESTION, k)
        ]
    # Com k=1 o segundo estágio não recebe a regra, mesmo quando ela pontuaria melhor.
    assert rank_evidence(QUESTION, PASSAGES, k=1)[0]["id"] == "recibo"


def test_terms_and_ordered_pairs_count_once_in_query_order() -> None:
    row = rank_evidence("NÃO sai, não sai em 2 dias", {"a": "2 dias. Não sai. Não sai."})[0]
    assert row["terms"] == ["não", "sai", "2", "dias"]
    assert row["pairs"] == ["não sai", "sai não", "2 dias"]
    assert row["score"] == 7.0


def test_equal_scores_keep_bm25_order_even_when_ids_sort_differently() -> None:
    passages = {"a": "livro azul capa dura", "z": "livro", "b": "mapa"}
    result = rank_evidence("livro", passages)
    assert result == rank_evidence("livro", dict(reversed(passages.items())))
    assert [row["id"] for row in result] == ["z", "a", "b"]
    assert [row["score"] for row in result] == [1.0, 1.0, 0.0]
    assert all(row["before"] == row["after"] for row in result)


def test_reversed_pair_does_not_earn_a_bonus() -> None:
    row = rank_evidence("sala de estudo", {"x": "Estudo na sala."})[0]
    assert row["pairs"] == []
    assert row["score"] == 2.0


def test_no_candidates_and_invalid_depth() -> None:
    assert rank_evidence(QUESTION, {}) == []
    assert rank_evidence(QUESTION, PASSAGES, k=0) == []
    with pytest.raises(ValueError, match="k must be"):
        rank_evidence(QUESTION, PASSAGES, k=-1)
