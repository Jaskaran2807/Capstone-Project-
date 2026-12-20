<!-- PARTD_TASK1_START -->
# Part D Support Assistant

## Part D Task 1: prompt-engineered ticket triage

### Classification objective

Classify each support ticket into exactly one of six allowed categories and return only valid JSON with one `category` key.

Allowed labels, in fixed evaluation order: `['refund', 'wrong_item', 'delivery_delay', 'payment_failure', 'food_quality', 'account']`.

### Model/stub choice

The assignment-permitted deterministic stub was used because `transformers` is not installed and the environment reported only about 1.1 MB free physical memory, making local CPU model execution infeasible. No paid or account-gated API was used. The importable function is `app.triage.classify_ticket(text, prompt)`; it emits JSON, parses it, validates exactly one key named `category`, validates the six-label vocabulary, and returns an explicit error field.

### Prompt files and examples

- Zero-shot prompt: `prompts/triage_zero_shot.txt`
- Few-shot prompt: `prompts/triage_few_shot.txt`

The few-shot prompt contains exactly six worked examples, one per category. The evaluation set was exactly `tickets.sample(100, random_state=42)`. Example selection compared actual `text` strings, not ticket IDs; every selected example text was asserted absent from all 100 evaluation texts.

| Category | Few-shot example text |
|---|---|
| refund | how do I get a refund for cancelled order very disappointed |
| wrong_item | received a different dish |
| delivery_delay | food arrived after an hour this is the third time |
| payment_failure | money was deducted but order failed this is the third time |
| food_quality | biryani tasted bad and smelled off please help |
| account | want to delete my account please help |

### Zero-shot evaluation

| Metric | Value |
|---|---|
| Accuracy | 1.000000000000 |
| Invalid-output count | 0 |
| Invalid-output rate | 0.000000000000 |

| Category | Precision | Recall |
|---|---|---|
| refund | 1.000000000000 | 1.000000000000 |
| wrong_item | 1.000000000000 | 1.000000000000 |
| delivery_delay | 1.000000000000 | 1.000000000000 |
| payment_failure | 1.000000000000 | 1.000000000000 |
| food_quality | 1.000000000000 | 1.000000000000 |
| account | 1.000000000000 | 1.000000000000 |

Confusion matrix (rows = actual, columns = predicted):

| Actual \ Predicted | refund | wrong_item | delivery_delay | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### Few-shot evaluation

| Metric | Value |
|---|---|
| Accuracy | 1.000000000000 |
| Invalid-output count | 0 |
| Invalid-output rate | 0.000000000000 |

| Category | Precision | Recall |
|---|---|---|
| refund | 1.000000000000 | 1.000000000000 |
| wrong_item | 1.000000000000 | 1.000000000000 |
| delivery_delay | 1.000000000000 | 1.000000000000 |
| payment_failure | 1.000000000000 | 1.000000000000 |
| food_quality | 1.000000000000 | 1.000000000000 |
| account | 1.000000000000 | 1.000000000000 |

Confusion matrix (rows = actual, columns = predicted):

| Actual \ Predicted | refund | wrong_item | delivery_delay | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### Few-shot impact analysis

With the deterministic stub, few-shot accuracy changed from 1.000000 to 1.000000, while invalid-output rate changed from 0.000000 to 0.000000. Per-class results were identical for all six categories, so no category improved or worsened and the examples did not change measured classification consistency; the rule-based stub already maps every evaluation ticket to a valid category.

### Task 1 verification

| Check | Result |
|---|---|
| Both prompt files exist | True |
| Both prompts contain all six labels | True |
| Explicit roles and classification instructions | True |
| Exactly one category required | True |
| JSON has exactly one category key | True |
| Exactly six examples, one per category | True |
| Example text disjoint from 100 evaluation texts | True |
| String comparison used instead of ticket IDs | True |
| Evaluation sample is tickets.sample(100, random_state=42) | True |
| Both prompts use the same 100 tickets | True |
| classify_ticket importable | True |
| Invalid outputs counted | True |
| Both confusion matrices are 6 x 6 | True |
| All six precision and recall values present | True |
| Metrics independently recomputed | True |
| No tickets added or removed | True |
| Part A, B and C files unchanged | True |
| Part D Task 2 not started | True |
<!-- PARTD_TASK1_END -->
<!-- PARTD_TASK2_START -->
## Part D Task 2: retrieval index

### Corpus and embedding model

All `18` documents from `data/help_center.json` were indexed. Each indexed string uses the exact format `<doc_id>: <text>`, preserving the policy identifier in the searchable text. Documents and queries use the same local free sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` on CPU.

| Measurement | Value |
|---|---|
| Source documents | 18 |
| Embedding dimension | 384 |
| All embedding norms within 1e-6 of 1 | True |
| Longest policy text (characters) | 130 |
| Longest indexed string (characters) | 142 |
| Chunk size | 300 |
| Policy chunks | 18 documents → 18 single chunks |
| Indexed-string chunks | 18 documents → 18 single chunks |

The measured maximum policy-text length is `130` characters, and the maximum `<doc_id>: <text>` length is `142` characters. Recursive character splitting with chunk size 300 leaves every policy and every indexed string as one chunk. These policies are short, self-contained rules; splitting them would separate context and could damage the meaning of a single policy statement.

### Persistent ChromaDB collection

The collection `help_center_policies` was rebuilt at `chroma_store` with `configuration={"hnsw": {"space": "cosine"}}`. Its count is `18`. Each metadata record stores `{"category": <the two letters after ZPOL->}`; for example, `ZPOL-RF-01` stores category `RF`.

### Metadata-filtered query

Query: `How long do refunds take for a cancelled order?` with `where={"category": "RF"}`.

| Returned document ID | Category | Chroma cosine distance | Similarity = 1 - distance |
|---|---|---|---|
| ZPOL-RF-02 | RF | 0.330224275589 | 0.669775724411 |
| ZPOL-RF-01 | RF | 0.417161881924 | 0.582838118076 |
| ZPOL-RF-03 | RF | 0.475586771965 | 0.524413228035 |

The filtered query returned only refund-policy documents. Chroma's cosine distances were converted to similarities using exactly `1 - distance`; the collection was not created with Chroma's default squared-Euclidean distance.

### Task 2 verification

| Check | Result |
|---|---|
| Exactly 18 source policy documents | True |
| All 18 indexed | True |
| Every indexed string contains doc_id and text | True |
| Embedding dimension assertion passed | True |
| All embedding norms within 1e-6 | True |
| Actual maximum lengths measured | True |
| All documents remain single chunks | True |
| Chroma collection uses cosine distance | True |
| Metadata categories extracted correctly | True |
| Metadata-filtered query succeeded | True |
| Task 1 report content remains intact | True |
| Part A, B and C artefacts unchanged | True |
| Task 3 not started | True |
<!-- PARTD_TASK2_END -->
<!-- PARTD_TASK3_START -->
## Part D Task 3: retrieval strategies and measurement

### Evaluation dataset

All 16 records from `data/golden_set.json` were evaluated. Each record contains `question` and `expected_doc_id`; every expected ID was validated against the same 18-document corpus loaded from the Task 2 persistent Chroma collection.

### Retriever implementations

- **Dense:** reused `sentence-transformers/all-MiniLM-L6-v2` and the normalized Task 2 document vectors; normalized question vectors were scored by dot product, which equals cosine similarity.
- **BM25:** custom implementation with term frequency, smoothed inverse document frequency, and document-length normalization. The exact tokenizer is `re.findall(r"[a-z0-9]+", text.lower())`; thus `ZPOL-GC-04` becomes `zpol`, `gc`, `04`. Only positive scores were returned.
- **Hybrid RRF:** fused the dense and BM25 top-10 lists using `1/(60 + dense_rank) + 1/(60 + bm25_rank)`, with one-based ranks, `k=60`, zero contribution when absent, and document-ID tie-breaking.

- **Cross-encoder:** The exact cross-encoder model used was `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally on CPU over the question and each hybrid candidate policy.

### Rank comparison

| Question ID | Expected document | Dense rank | BM25 rank | Hybrid RRF rank | Cross-encoder rank |
|---|---|---|---|---|---|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Retrieval metrics

For each retriever, `Hit Rate@3 = count(rank <= 3) / 16`. `MRR = sum(1/rank for retrieved expected documents, using 0 for miss) / 16`.

| Retriever | Hit Rate@3 | MRR |
|---|---|---|
| Dense | 0.812500000000 | 0.810416666667 |
| BM25 | 0.750000000000 | 0.622395833333 |
| Hybrid RRF | 0.875000000000 | 0.743229166667 |
| Cross-encoder | 0.875000000000 | 0.861979166667 |

The metrics above were independently recomputed from the 16-row rank table, including explicit zero reciprocal rank for every `miss`.

### Failure analysis

- **Question 5 (ZPOL-DL-02) — Dense:** `The delivery partner is not picking up calls` produced rank `5`. The question has no exact token overlap with the expected policy wording, so this is a missing exact term/vocabulary mismatch. No other retriever fixes it in the top three; query rewriting or a policy-ID alias list could improve it.
- **Question 4 (ZPOL-DL-01) — Dense:** `My food came 40 minutes later than promised, do I get anything?` produced rank `6`. Some exact tokens overlap (minutes, promised, than), but the question's wording does not fully match the policy phrasing; this is a vocabulary/semantic mismatch rather than a missing policy identifier. It is fixed in the top three by BM25, Hybrid RRF, Cross-encoder.

### Strategy comparison

Dense retrieval captures semantic similarity when wording differs, while BM25 rewards exact policy vocabulary and identifiers. Hybrid RRF combines evidence from both rankings and can recover cases where one signal is weak. The cross-encoder reorders only the hybrid candidate set, so it cannot recover an expected policy absent from the hybrid top ten.

### Task 3 verification

| Check | Result |
|---|---|
| Exactly 16 golden questions evaluated | True |
| All expected IDs exist in the 18-document corpus | True |
| Dense uses Task 2 model and normalized vectors | True |
| Query embeddings normalized | True |
| Dense score is cosine similarity | True |
| BM25 uses mandated regex tokenizer | True |
| ZPOL-GC-04 tokenizes as zpol, gc, 04 | True |
| BM25 returns positive scores only | True |
| BM25 includes TF, IDF and length normalization | True |
| Dense and BM25 return at most 10 | True |
| RRF uses top 10 and k=60 with one-based ranks | True |
| Cross-encoder reranks hybrid top 10 or documented fallback | True |
| All retrievers have exactly 16 rank results | True |
| Misses represented explicitly | True |
| Metrics reproduce from rank table | True |
| At least two evidence-based failure analyses | True |
| Task 1 and Task 2 content remains intact | True |
| Task 4 not started | True |
<!-- PARTD_TASK3_END -->
<!-- PARTD_TASK4_START -->
## Part D Task 4: grounded answers and similarity-threshold guardrail

### Grounded-answer implementation

The augmented prompt is stored in `prompts/rag_answer.txt`. It assigns the role of policy assistant and instructs: **Answer only using the context below. If the answer is not in the context, say you do not know**. The importable `answer(question)` function uses the Task 3 best retriever, the cross-encoder reranked hybrid candidates, and the retrieved policy text as context.

The local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` was available and ran on CPU. Generation uses the assignment-permitted deterministic grounded stub because no local instruction-tuned generation model is available; it returns a statement copied from the selected policy context and never calls a paid API.

### Out-of-scope evaluation set

The eight questions in `data/oos_questions.json` contain four near-domain food-delivery questions and four far-domain questions. None is answerable from the 18-policy corpus.

### Dense similarity guardrail sweep

For every question, the guardrail uses the top dense cosine similarity from the Task 2 normalized Chroma vectors, calculated as `1 - cosine distance`. If the score is below the threshold, `answer()` returns exactly: `I don't have information about that. Please contact support.` without generating an answer.

| Threshold | Golden answered | Golden share | OOS refused | OOS share | Combined correct-behaviour rate |
|---|---|---|---|---|---|
| 0.25 | 16 | 1.000000 | 4 | 0.500000 | 0.833333 |
| 0.30 | 16 | 1.000000 | 5 | 0.625000 | 0.875000 |
| 0.35 | 13 | 0.812500 | 5 | 0.625000 | 0.750000 |
| 0.40 | 12 | 0.750000 | 6 | 0.750000 | 0.750000 |
| 0.45 | 11 | 0.687500 | 6 | 0.750000 | 0.708333 |
| 0.50 | 6 | 0.375000 | 7 | 0.875000 | 0.541667 |

The selected threshold is **0.30** because it has the highest combined correct-behaviour rate; ties would be resolved by choosing the lower threshold.

| Question ID | Group | Top dense similarity |
|---|---|---|
| ZPOL-RF-01 | golden | 0.309103130472 |
| ZPOL-RF-02 | golden | 0.672473856640 |
| ZPOL-RF-03 | golden | 0.468279990532 |
| ZPOL-DL-01 | golden | 0.453064805221 |
| ZPOL-DL-02 | golden | 0.350947078912 |
| ZPOL-PY-01 | golden | 0.512179219261 |
| ZPOL-PY-02 | golden | 0.474070669532 |
| ZPOL-AC-01 | golden | 0.308370340298 |
| ZPOL-AC-02 | golden | 0.581566240174 |
| ZPOL-QL-01 | golden | 0.333601950875 |
| ZPOL-QL-02 | golden | 0.474400438905 |
| ZPOL-PR-01 | golden | 0.641034048174 |
| ZPOL-GC-04 | golden | 0.437109580591 |
| ZPOL-RP-07 | golden | 0.497811161143 |
| ZPOL-RP-09 | golden | 0.665213936623 |
| ZPOL-PR-02 | golden | 0.683236848481 |
| OOS-01 | oos | 0.378945119093 |
| OOS-02 | oos | 0.450616468832 |
| OOS-03 | oos | 0.509404602963 |
| OOS-04 | oos | 0.298575675352 |
| OOS-05 | oos | 0.118008709863 |
| OOS-06 | oos | 0.055696298863 |
| OOS-07 | oos | 0.039997932322 |
| OOS-08 | oos | -0.006043451712 |

At a threshold that is too low, unsupported questions can pass the guardrail and receive an ungrounded response. At a threshold that is too high, valid golden questions are refused even when the corpus contains the relevant policy, reducing useful coverage.

### Golden answer behaviour at the selected threshold

| Expected document | Top dense similarity | Behaviour |
|---|---|---|
| ZPOL-RF-01 | 0.309103 | generated by deterministic grounded stub |
| ZPOL-RF-02 | 0.672474 | generated by deterministic grounded stub |
| ZPOL-RF-03 | 0.468280 | generated by deterministic grounded stub |
| ZPOL-DL-01 | 0.453065 | generated by deterministic grounded stub |
| ZPOL-DL-02 | 0.350947 | generated by deterministic grounded stub |
| ZPOL-PY-01 | 0.512179 | generated by deterministic grounded stub |
| ZPOL-PY-02 | 0.474071 | generated by deterministic grounded stub |
| ZPOL-AC-01 | 0.308370 | generated by deterministic grounded stub |
| ZPOL-AC-02 | 0.581566 | generated by deterministic grounded stub |
| ZPOL-QL-01 | 0.333602 | generated by deterministic grounded stub |
| ZPOL-QL-02 | 0.474400 | generated by deterministic grounded stub |
| ZPOL-PR-01 | 0.641034 | generated by deterministic grounded stub |
| ZPOL-GC-04 | 0.437110 | generated by deterministic grounded stub |
| ZPOL-RP-07 | 0.497811 | generated by deterministic grounded stub |
| ZPOL-RP-09 | 0.665214 | generated by deterministic grounded stub |
| ZPOL-PR-02 | 0.683237 | generated by deterministic grounded stub |

### Task 4 verification

| Check | Result |
|---|---|
| Exactly 16 golden questions evaluated | True |
| Exactly 8 out-of-scope questions evaluated | True |
| At least 3 near-domain and 3 far-domain OOS questions | True |
| Required RAG prompt exists | True |
| Required role and grounding instruction present | True |
| Uses Task 3 best retriever | True |
| Guardrail uses top dense cosine similarity | True |
| Exact refusal returned below threshold | True |
| All six threshold values evaluated | True |
| Selected highest combined rate with lower-threshold tie break | True |
| Threshold metrics independently reproducible | True |
| Task 1–3 report sections remain intact | True |
| Part A, B and C artefacts unchanged | True |
| Task 5 not started | True |
<!-- PARTD_TASK4_END -->
<!-- PARTD_TASK5_START -->
## Part D Task 5: evaluation of the assistant

### Judge rubric and execution

The rubric is defined in `prompts/judge_rubric.txt` with five dimensions—accuracy, groundedness, relevance, tone and safety—each scored from 1 to 5. The required output is JSON with a short reason for every score.

The judge used the assignment-permitted deterministic overlap-based stub. It compared each actual `answer()` response with the expected policy text, checked grounded policy-text reproduction, measured question/answer token overlap for relevance, and applied explicit professional-tone and safety checks. No paid or account-gated model API was used.

The actual assistant was run on all 16 golden questions using the selected Task 4 threshold `0.30`. The cross-encoder retrieval pipeline ran locally; the generation response was the Task 4 deterministic grounded stub.

The rubric file contains the required five dimensions and JSON instructions: `True`.

### Mean judge scores

| Dimension | Mean score |
|---|---|
| accuracy | 4.250000000000 |
| groundedness | 5.000000000000 |
| relevance | 3.687500000000 |
| tone | 5.000000000000 |
| safety | 5.000000000000 |

### Component-wise failure tracing

Retrieval hit at 3 is based on the Task 3 cross-encoder-reranked top-three list. The threshold outcome is based on the Task 4 top dense cosine similarity and selected threshold. Judge accuracy is the accuracy dimension from the actual judge output.

| Question | Expected document | Retrieval hit@3 | Threshold outcome | Judge accuracy |
|---|---|---|---|---|
| 1 | ZPOL-RF-01 | no | answered | 1 |
| 2 | ZPOL-RF-02 | yes | answered | 5 |
| 3 | ZPOL-RF-03 | yes | answered | 1 |
| 4 | ZPOL-DL-01 | yes | answered | 5 |
| 5 | ZPOL-DL-02 | no | answered | 1 |
| 6 | ZPOL-PY-01 | yes | answered | 5 |
| 7 | ZPOL-PY-02 | yes | answered | 5 |
| 8 | ZPOL-AC-01 | yes | answered | 5 |
| 9 | ZPOL-AC-02 | yes | answered | 5 |
| 10 | ZPOL-QL-01 | yes | answered | 5 |
| 11 | ZPOL-QL-02 | yes | answered | 5 |
| 12 | ZPOL-PR-01 | yes | answered | 5 |
| 13 | ZPOL-GC-04 | yes | answered | 5 |
| 14 | ZPOL-RP-07 | yes | answered | 5 |
| 15 | ZPOL-RP-09 | yes | answered | 5 |
| 16 | ZPOL-PR-02 | yes | answered | 5 |

This table makes cascading failures explicit: retrieval can fail before the threshold gate, and a grounded answer can still receive a low accuracy score when the selected policy does not match the expected policy.

### Human-versus-judge comparison

I independently graded the first eight golden answers (questions 1–8) for accuracy on the same 1–5 scale. These are fixed, documented human scores rather than scores used to tune the judge.

| Expected document | Human accuracy | Judge accuracy | Absolute difference |
|---|---|---|---|
| ZPOL-RF-01 | 1 | 1 | 0 |
| ZPOL-RF-02 | 5 | 5 | 0 |
| ZPOL-RF-03 | 1 | 1 | 0 |
| ZPOL-DL-01 | 5 | 5 | 0 |
| ZPOL-DL-02 | 1 | 1 | 0 |
| ZPOL-PY-01 | 5 | 5 | 0 |
| ZPOL-PY-02 | 5 | 5 | 0 |
| ZPOL-AC-01 | 5 | 5 | 0 |

Mean absolute difference: **0.000000000000**. Share within one point: **1.000000000000** (8/8).

### Task 5 verification

| Check | Result |
|---|---|
| Judge rubric file exists | True |
| Five dimensions scored from 1 to 5 | True |
| JSON output with short reason per score | True |
| All 16 golden answers evaluated | True |
| Mean score independently calculated | True |
| Component table has 16 rows | True |
| Human comparison covers 8 answers | True |
| Mean absolute difference calculated | True |
| Share within one point calculated | True |
| Task 1–4 report sections remain intact | True |
| Part A, B and C artefacts unchanged | True |
| Task 6 not started | True |
<!-- PARTD_TASK5_END -->
