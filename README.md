[README (1).md](https://github.com/user-attachments/files/37043509/README.1.md)

# Scientific Hybrid RAG: retrieval, grounding and honest evaluation

I built an end-to-end Retrieval-Augmented Generation (RAG) system over scientific literature (BEIR **SciFact**), then spent as much effort testing it as building it. It retrieves evidence, answers with citations, and gets audited for the ways it can be wrong.

`Python` · `Sentence-Transformers` · `ChromaDB` · `rank-bm25` · `BGE reranker` · `Gemini` · `BEIR` · `Google Colab (T4)`

## Results at a glance

| What I measured | Result |
|---|---|
| Corpus | 5,183 abstracts → 8,424 chunks |
| Best observed retrieval (300 queries) | Hybrid + reranker: Recall@10 **0.853**, MRR@10 **0.681**, nDCG@10 **0.718** |
| Generation calls | 15/15 succeeded |
| My preliminary review | 140/150 (93.3%) |
| Citation-list consistency | 13/15 (86.7%) |
| Latency, 15-question run | median 8.7 s, P95 44.5 s |

> **Scope:** a research and portfolio prototype, not a clinical or production system. The 15-question generation score is diagnostic, not a benchmark.

## Why this matters in industry

Teams in healthcare, pharma, legal, finance and enterprise search need LLM answers tied to their own documents. The demo is the easy part. The hard questions are the ones this project tests: Did we retrieve the right evidence? Is the extra model worth its latency? Does the citation really support the claim? Can we trust an LLM to grade an LLM?

## Architecture

![RAG pipeline](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/pipeline.png)

## The data

SciFact contains scientific claims as queries, abstracts as the corpus, and relevance labels (qrels). I used the 300-query test set.

- **Chunking:** 180 words with 30-word overlap, so a finding split at a boundary still appears whole in one chunk. I verified the overlap and reloaded the saved file to confirm all 8,424 chunks.
- **Scoring:** qrels are per document, so I de-duplicated chunks by parent document before computing metrics. Otherwise one long abstract could fill several ranks.

## What the data told me

### 1. Dense retrieval beat BM25, and plain hybrid did not beat dense

![Retrieval comparison](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/retrieval_comparison.png)

Hybrid search is often assumed to be an upgrade. Here, equal-weight fusion let the weaker BM25 ranking pull down the stronger dense ranking. Hybrid only came out on top, narrowly, after reranking.

### 2. A small sample would have misled me

![30 versus 300 queries](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/sample_size.png)

On the first 30 queries, hybrid led on MRR and nDCG. On all 300, dense led clearly.

### 3. One hard query explains the gap

![Failure case](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/failure_case_rank.png)

The query says *"0-dimensional biomaterials"*. The relevant abstract talks about *nanotechnologies* and *stem cells*. BM25 had no matching words and scored it 0.0. Embeddings placed it 6th, and fusion pushed it down to 16th. The cross-encoder did not recover it into the top 10 either. A reranker is not a guaranteed fix for domain vocabulary.

**Why RRF:** BM25 scores and cosine distances are on different scales, so adding them is meaningless. Reciprocal Rank Fusion combines ranks, `1/(60 + rank)`, and needs no training.

### 4. The reranker buys a little quality at a high price

![Quality versus latency](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/quality_vs_latency.png)

For a fair test, dense and dense + reranker used the **same top-100 candidate pool**. Recall@10 rose from 0.823 to 0.848 and nDCG@10 from 0.695 to 0.712, while latency rose from 0.03 s to 2.4 s. I did not run a significance test on this pair.

### 5. I cannot claim a statistical winner

![Bootstrap confidence intervals](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/bootstrap_ci.png)

Hybrid + reranker has the highest mean scores, but its lead over dense + reranker is not statistically established (paired bootstrap, 10,000 resamples).

## Grounded generation and evaluation

Gemini receives the top 5 numbered sources and is told to use only that evidence, cite it, and say when it is not enough. I tested 5 answerable, 5 partially answerable and 5 unanswerable questions.

![Review scores](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/human_scores.png)

The weakest results were Q06 and Q08. Both were fluent, cited, and passed the citation-number check.

- **Q06:** a lab study on human lung cells was presented as a human health risk.
- **Q08:** nanomaterials used for tracking and delivery were grouped under differentiation and transplantation.

### Latency has a long tail

![Generation latency](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/generation_latency.png)

The median was 8.7 s, but Q08 and Q11 took about 44 s each.

### An LLM judge missed these errors

![Judge versus my review](https://raw.githubusercontent.com/Bidishabiswas1704/Hybrid-Search-RAG-System-for-Scientific-Literature/main/images/judge_vs_human.png)

Stricter judge instructions and a claim-level audit still did not reliably catch Q08. A narrow audit that extracts each **material → application** pair from the source did flag it. I designed that audit after finding the error, so it still needs testing on unseen cases.

The judge was a Gemini Flash-Lite model, as was the generator, which may contribute to leniency. I have not tested that.

### Three citation checks that are not the same

| Check | Question it answers | Method |
|---|---|---|
| Identifier validity | Does source [n] exist? | Code |
| List consistency | Do inline citations match the final list? | Code (13/15 passed) |
| Semantic support | Does the source actually say this? | Human review, LLM audit as a helper |

## Problems I hit and how I handled them

| Problem | What I did | Trade-off |
|---|---|---|
| BM25 missed the relevant paper | Traced its rank through each stage, added dense + RRF | Hybrid helps some queries and hurts others |
| Reranker comparison was not like-for-like | Re-ran with identical candidate pools | Extra evaluation run |
| Gemini 3.8 Flash was slow (up to 286 s) and returned a 503 | Switched to 3.5 Flash-Lite (1.8 s on the same context) | Speed over a larger model; answer quality not compared systematically |
| Valid citation numbers hid weak support | Separated validity, consistency and support | Manual review does not scale |
| LLM judge was too lenient | Did not treat its scores as ground truth; added targeted audits | Audits are still LLM-based |

## The build in 12 parts

| Part | What I did | Why, and what else I could use |
|---|---|---|
| 1. Setup | Colab GPU, project folders, requirements | Quick to reproduce; pinned versions would be better |
| 2. Dataset | BEIR SciFact | Has relevance labels, so retrieval can be measured |
| 3. Chunking | 180 words, 30 overlap | Simple baseline; sentence or section-aware chunking is an alternative |
| 4. Embeddings | BGE-small, ChromaDB (cosine) | Small and fast; larger or biomedical models are worth testing |
| 5. Retrieval | Dense, BM25, RRF | Compare methods instead of assuming; weighted fusion is an alternative |
| 6. Benchmarking | Recall, MRR, nDCG, latency | Covers coverage, ranking and cost |
| 7. Reranking | BGE cross-encoder | Reads query and passage together; too slow to score the whole corpus |
| 8. Generation | Gemini with evidence-only prompt | No model training needed; depends on an external API |
| 9. Evaluation design | 15 questions, 3 answerability types | Tests abstention, not only answering |
| 10. Failure analysis | Re-read the source passages | Finds errors that averages hide |
| 11. Judge calibration | LLM judge, claim and mapping audits | Measures how far automated grading can be trusted |
| 12. Findings | Saved CSV/JSON reports | Makes results inspectable |

## Limitations

- The generation set is small and narrow: the 10 answerable and partial questions expect evidence from only 4 documents, mostly on stem-cell nanotechnology.
- Scoring was done by me alone with a coarse rubric.
- Retrieval settings were not tuned on a separate validation split.
- Latency depends on the Colab GPU and on API load.

## Toward production

1. Build a larger, held-out question set with two reviewers.
2. Tune chunking, `rrf_k`, candidate depth and fusion weights on validation data.
3. Test biomedical embedding and reranker models.
4. Rerank fewer candidates and batch or cache to cut latency.
5. Add claim-level entailment checks, study-type labels and human escalation.
6. Turn Q06 and Q08 into regression tests.
7. Serve behind an API with monitoring, cost tracking and access control.

## Run it

1. Open `HybridRAG_STAR_Portfolio_Notebook.ipynb` in Google Colab with a GPU runtime.
2. Add `GEMINI_API_KEY` in Colab Secrets.
3. Run the cells in order. The notebook mounts Google Drive for backup.

Model names and latency reflect the time of the experiment, so reruns may differ.

## What I can do for your team

Build a retrieval pipeline, measure it properly, find where it fails, and say clearly what the evidence does and does not show.

**Bidisha** · AI/ML Engineer
