# Evaluation

This suite answers the two questions that matter most for an AI product:
**"how do you know the answers are good?"** and **"how do you decide whether a
clip is good?"** — with measurable, repeatable scores rather than vibes.

## Approach: LLM-as-judge

Each metric is a single, deterministic (temperature 0) LLM call that scores a
sample 0.0-1.0 against an explicit rubric (see [judge.py](judge.py) and
[metrics.py](metrics.py)). We implement the metrics ourselves instead of pulling
in a framework so the scoring logic is explicit and dependency-free; **Ragas**
and **TruLens** are the natural productionization path once the methodology and
datasets are settled.

The evals run the **real** pipeline — the same `ask_question` and
`detect_moments` the app uses — so we measure the system, not a mock.

## Metrics

**RAG triad** (mirrors Ragas/TruLens), per question:
| Metric | Question it answers |
| --- | --- |
| `faithfulness` | Is the answer grounded in the retrieved context (no hallucination)? A correct "not found" is faithful. |
| `answer_relevance` | Does the answer actually address the question? |
| `context_relevance` | Was the retrieved context relevant to the question? |

**Clip rubric** (our domain methodology for "is this a good clip?"), per moment:
| Metric | Question it answers |
| --- | --- |
| `hook_strength` | Would the opening stop someone from scrolling? |
| `completeness` | Is it a self-contained thought, not a fragment? |
| `standalone` | Does it make sense without the rest of the video? |

The clip rubric is also the explicit, defensible answer to *"how do you decide
whether a clip is good?"* — a set of judged dimensions, not a single opaque score.

## Dataset

[datasets/sample_transcript.txt](datasets/sample_transcript.txt) is a product-sync
transcript with clear facts (for faithfulness/relevance) and quotable moments
(for the clip rubric). [datasets/rag_questions.json](datasets/rag_questions.json)
includes `local`, `global`, and deliberately `unanswerable` questions — the last
checks that the system refuses instead of hallucinating.

## Run

```bash
python -m evals.run
```

Requires `MISTRAL_API_KEY`. Prints per-item scores and per-metric averages.

## Limitations & next steps

- LLM-as-judge correlates with human judgement but is not ground truth;
  calibrate against a small human-labelled set.
- Single-call faithfulness is a proxy; claim-decomposition (Ragas-style) is more
  rigorous.
- Add regression tracking (store scores per commit) to catch quality drops in CI.
