"""Reordenação lexical explicável da demonstração Busca com evidências."""

from itertools import pairwise
from typing import TypedDict

from reranking_study.retrievers import Bm25Retriever
from reranking_study.tokenize import tokenize
from reranking_study.types import Document

# Só o segundo estágio faz este filtro. As negações continuam no texto.
_STOPWORDS = frozenset(
    "a à ao aos as às com como da das de do dos e é em na nas no nos o os para por "
    "qual quais quando quanto quantos quanta quantas que quem onde são".split()
)


class RankedEvidence(TypedDict):
    id: str
    before: int
    after: int
    bm25: float
    score: float
    terms: list[str]
    pairs: list[str]


def _features(text: str) -> tuple[list[str], list[str]]:
    tokens = [token for token in tokenize(text) if token not in _STOPWORDS]
    # Formar pares antes de remover repetições preserva a vizinhança original.
    return tokens, [f"{a} {b}" for a, b in pairwise(tokens)]


def rank_evidence(question: str, passages: dict[str, str], *, k: int = 5) -> list[RankedEvidence]:
    """Reordena até k candidatos do BM25, com posições a partir de 1.

    Cada termo ou par consecutivo em comum vale um ponto, uma única vez.
    A ordenação estável preserva o ranking do BM25 em caso de empate.
    """
    retriever = Bm25Retriever()
    retriever.index([Document(doc_id, text) for doc_id, text in passages.items()])
    hits = retriever.retrieve(question, k)
    query_tokens, query_pairs = _features(question)
    # A explicação segue a ordem da pergunta, inclusive quando os termos se repetem.
    unique_terms = dict.fromkeys(query_tokens)
    unique_pairs = dict.fromkeys(query_pairs)
    rows: list[RankedEvidence] = []
    for rank, hit in enumerate(hits, start=1):
        tokens, neighbors = _features(hit.text)
        term_set, pair_set = set(tokens), set(neighbors)
        terms = [term for term in unique_terms if term in term_set]
        pairs = [pair for pair in unique_pairs if pair in pair_set]
        rows.append(
            RankedEvidence(
                id=hit.doc_id,
                before=rank,
                after=rank,
                bm25=hit.score,
                score=float(len(terms) + len(pairs)),
                terms=terms,
                pairs=pairs,
            )
        )
    rows.sort(key=lambda row: row["score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["after"] = rank
    return rows
