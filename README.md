# Reordenação de resultados em RAG

Quando dois trechos repetem as palavras da pergunta, qual deles deve chegar primeiro ao modelo? Neste estudo, acompanhe a posição de cada candidato antes e depois da reordenação e veja quais palavras explicam a diferença.

## Busca com evidências

[**Abrir a demonstração interativa**](https://gabriel-abi-acl.github.io/eval-harness/busca/) · [Algoritmo](src/reranking_study/evidence.py) · [Testes](tests/test_evidence.py)

> Qual é o prazo de empréstimo?

| Trecho sintético | Posição no BM25 | Após reordenar | Pontos |
| --- | ---: | ---: | ---: |
| O **prazo de empréstimo** para obras do acervo geral é de vinte e um dias corridos. | 2º | **1º** | 3 |
| Qual é o **prazo** de devolução? Consulte o recibo do **empréstimo**. | 1º | 2º | 2 |

O BM25 dá mais peso a palavras raras no conjunto. Aqui, apenas o recibo repete “qual”. No segundo estágio, a função remove palavras frequentes, como “qual” e “de”, da pergunta e dos trechos. Cada termo distinto em comum vale um ponto. Cada par distinto de termos consecutivos na mesma ordem vale mais um. Os dois trechos contêm “prazo” e “empréstimo”, mas só a regra mantém o par depois do filtro.

O segundo estágio mantém a ordem do BM25 nos empates e só avalia os candidatos que recebeu. **Experimente mudar `k` para 1**. A regra fica de fora antes da reordenação, por isso o recibo permanece em primeiro.

### Reproduza o exemplo

Depois de [instalar o projeto](#como-rodar), execute `uv run python` na raiz e cole o exemplo.

```python
from reranking_study.evidence import rank_evidence

question = "Qual é o prazo de empréstimo?"
passages = {
    "recibo": "Qual é o prazo de devolução? Consulte o recibo do empréstimo.",
    "regra": "O prazo de empréstimo para obras do acervo geral é de vinte e um dias corridos.",
}
for row in rank_evidence(question, passages, k=2):
    print(row["id"], row["before"], "→", row["after"], row["terms"], row["pairs"])
```

A função retorna até cinco candidatos por padrão. `bm25` guarda o valor da busca original e `score` soma os termos e pares compartilhados. As escalas são diferentes. A regra opera só sobre o texto, sem gabarito, modelo ou rede. Uma frase com a quantidade errada pode receber a mesma pontuação.

Na demonstração, o [estudo de cortes](https://github.com/Gabriel-Abi-Acl/chunking-study) divide os documentos, este projeto seleciona e reordena os trechos e o [estudo de RAG](https://github.com/Gabriel-Abi-Acl/rag-study) monta o contexto. O exemplo acima isola a reordenação com apenas dois trechos.

## Objetivo

O experimento completo usa o mesmo conjunto de perguntas para comparar quatro estratégias.

1. Busca densa.
2. Busca lexical com BM25.
3. Busca híbrida com fusão dos dois rankings por Reciprocal Rank Fusion (RRF).
4. Reordenação dos primeiros N candidatos de cada busca com um cross-encoder ou LLM.

O avaliador mede recall@k, MRR@10, nDCG@k com relevância graduada, variação do nDCG@10 em relação à busca original, latência por estágio e chamadas do reordenador. Registra tokens e custo quando o componente fornece esses dados. A comparação com modelos reais está pendente.

## Hipóteses

- O híbrido com RRF recupera mais documentos relevantes quando a consulta mistura termos literais e paráfrases?
- O ganho em MRR e nDCG@k com a reordenação compensa a latência e o custo por consulta?
- O BM25 continua competitivo quando a consulta repete o vocabulário do documento?

## Metodologia

- Cada estratégia indexa em memória o mesmo corpus sintético. A avaliação usa as mesmas perguntas e o mesmo gabarito de relevância graduada.
- O primeiro estágio devolve candidatos. Se há reranker, ele reordena apenas o top-N e o pipeline devolve top-k. Se k passa de N, o restante acompanha a ordem do primeiro estágio.
- A busca densa offline usa um hash determinístico (SHA-256 por token, vetor normalizado pela norma L2) para verificar o funcionamento do código. A [avaliação](#avaliação-offline) também aceita embeddings de modelo com ativação explícita.
- BM25 é Okapi em Python puro. IDF no estilo Lucene, `ln(1 + (N - df + 0.5) / (df + 0.5))`, com `k1 = 1.5` e `b = 0.75`. Cada termo distinto da consulta contribui uma vez.
- RRF usa `1 / (k + posição)` com `k = 60` e posição começando em 1. A fusão ignora a escala dos escores de origem.
- recall@k e MRR tratam grau maior que 0 como relevante. nDCG@k usa ganho `2^grau - 1` e desconto `log2(posição + 1)`.
- Configuração sensível vem de variável de ambiente. Chaves ficam fora do git.

O [corpus mínimo](src/reranking_study/corpus.py) serve aos testes. A comparação usa o [conjunto v1](data/eval/v1), descrito a seguir.

## Conjunto de avaliação (v1)

Os [72 trechos](data/eval/v1/passages.jsonl) incluem 12 quase-duplicatas. Cada instituição fictícia contribui com 18 trechos. São elas a Biblioteca Municipal de Vila Serpa, a Relojoaria Lume, a Cooperativa Agrícola Ribeirão Lanoso e o Museu do Bondinho de Vila Serpa.

O conjunto de [48 perguntas](data/eval/v1/queries.jsonl) inclui 12 de correspondência lexical, 12 de paráfrase, 12 com distratores e 12 multi-passagem.

| Categoria | O que a pergunta exige |
| --- | --- |
| `lexical` | Encontrar os termos que aparecem no texto. |
| `paraphrase` | Reconhecer uma informação expressa com outras palavras. |
| `distractor` | Distinguir trechos com termos em comum, mas que tratam de fatos diferentes. |
| `multi` | Recuperar dois trechos necessários para responder. |

### Como foi construído

Os textos foram escritos à mão em português. Cada variante ligada ao original por `near_duplicate_of` altera apenas um fato, como horário, preço, prazo, lugar ou negação.

O grau 2 identifica uma evidência necessária, inclusive cada metade nas perguntas `multi`. O grau 1 marca contexto útil, mas insuficiente. Os demais trechos têm grau 0 implícito. Os [carregadores](src/reranking_study/eval_data.py) validam IDs únicos, referências a trechos existentes, categorias permitidas, graus explícitos em {1, 2} e pelo menos um grau 2 por pergunta.

### Limitações

Uma pessoa atribuiu os graus, sem segunda revisão. O conjunto é pequeno e cobre um único idioma. As paráfrases foram elaboradas manualmente para variar o vocabulário. Uma palavra ou negação pode alterar o sentido de um trecho sem alterar muito a pontuação lexical.

## Como rodar

Use Python 3.11 ou superior e [uv](https://docs.astral.sh/uv/). Os testes e as demonstrações funcionam sem chaves de API.

```bash
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

### Exemplo com o avaliador

O exemplo abaixo mede a recuperação de um único documento usando o reordenador de teste.

```python
from reranking_study import Bm25Retriever, Document, FakeReranker, RetrievalPipeline, recall_at_k

documents = [Document("doc-bm25", "BM25 pontua termos raros em documentos curtos.")]
retriever = Bm25Retriever()
retriever.index(documents)
pipeline = RetrievalPipeline(retriever, reranker=FakeReranker(), rerank_top_n=5)
result = pipeline.run("BM25", k=1)
print(result.ids, dict(result.stage_latency_ms))
print(recall_at_k(result.ids, {"doc-bm25": 1}, k=1))
```

## Avaliação offline

Use `--pipeline all` para executar as três buscas (`dense`, `bm25`, `hybrid_rrf`) e as três variantes com reordenação (`dense_rerank`, `bm25_rerank`, `hybrid_rrf_rerank`). O parâmetro `--rerank-top-n` define quantos candidatos passam pelo segundo estágio e tem valor padrão 10. O avaliador sempre mede as dez primeiras posições.

O avaliador offline usa o vetor de hash e o `FakeReranker`, que conta termos em comum. A demonstração interativa usa `rank_evidence`, que também pontua pares. Os resultados offline permitem verificar a integração entre busca, gabarito e agregação. Não são achados do estudo. Este README não publica recall, MRR, nDCG nem lift.

```bash
uv run evaluate-retrieval --pipeline all --output results/eval
uv run python -m reranking_study.evaluate --pipeline dense --output results/dense
```

A pasta `results/` fica fora do Git. O arquivo `records.jsonl` registra uma linha por consulta e estratégia. O arquivo `summary.json` agrega as consultas por estratégia e por categoria.

### Como ler o relatório

| Campo | Interpretação |
| --- | --- |
| `query_count` | Total de perguntas no conjunto ou de consultas por estratégia, incluindo erros. |
| `recall_at_1`, `recall_at_3`, `recall_at_5`, `recall_at_10` | Fração dos trechos relevantes encontrados até a posição indicada. |
| `mrr_at_10` | Inverso da posição do primeiro trecho relevante. Vale zero se nenhum aparecer entre os dez primeiros. |
| `ndcg_at_5`, `ndcg_at_10` | Qualidade da ordem comparada à ordem ideal do gabarito, considerando os graus de relevância. |
| `ndcg_at_10_lift` | nDCG@10 final menos o inicial na mesma consulta. Um valor negativo indica piora, zero entra na média e `null` indica ausência de reordenação. |
| `stage_latency_ms` | Média por estágio em milissegundos. `count` registra o número de medições. |
| `reranker_calls` | Chamadas ao reordenador, inclusive as que falharam. Vale zero quando a busca termina no primeiro estágio. |
| `prompt_tokens`, `completion_tokens`, `cost_usd` | Soma do uso informado, inclusive em falhas. Os componentes offline deixam esses campos como `null`. |

As médias de qualidade e latência usam as consultas individuais que terminaram sem erro. As demais ficam registradas no campo `error`. Sem medições válidas a média é `null`.

## Modelos opcionais

Para usar modelos reais no avaliador, escolha o extra do componente com `uv run --extra` e exporte as variáveis necessárias no ambiente local. O [exemplo de configuração](.env.example) inclui `OPENAI_BASE_URL` para quem usa outro endpoint. Mantenha as chaves e o arquivo `.env` fora do Git.

| Componente | Extra | Variáveis obrigatórias |
| --- | --- | --- |
| `--embedder openai` | `llm` | `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL` |
| `--reranker llm` | `llm` | `OPENAI_API_KEY`, `OPENAI_MODEL` |
| `--reranker cross-encoder` | `cross-encoder` | `CROSS_ENCODER_MODEL` |

Essas opções exigem `--allow-live`. Sem a autorização ou as variáveis obrigatórias, o avaliador sai com código 2 antes de chamar o modelo. Os reordenadores importam `openai` ou `sentence-transformers` na primeira chamada. O cross-encoder pode baixar o modelo nesse momento.

## Próximo experimento

Comparar embeddings, cross-encoder e LLM sobre o conjunto v1 e publicar os resultados por categoria. A medida central será a diferença de nDCG@10 antes e depois de reordenar os mesmos candidatos, acompanhada de latência e custo por consulta.
