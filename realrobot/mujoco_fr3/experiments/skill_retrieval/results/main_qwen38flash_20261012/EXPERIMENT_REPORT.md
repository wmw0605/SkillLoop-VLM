# Skill Retrieval Experiment Report

## Protocol

- Model: qwen3.8-flash
- Dataset: 60 fixed instructions: 18 single, 18 double, 12 compound, and 12 paraphrased tasks.
- Compared conditions: Top-k retrieval (k=4) and a full static prompt.
- Repetitions: one model call per task and condition (n=60 paired tasks per condition).
- Generation: temperature 0, maximum 900 new tokens, four concurrent API workers.
- Retriever: character n-gram TF-IDF with exact action/alias boosting and the Place-to-Pick prerequisite.
- Dataset SHA-256: 5da6a8e0cc0953a656371dd42dc0b3a326e27f3cc00c55301cb9732ffb46374d
- Raw records: planning_records.jsonl (120 unique jobs).

## Main results

| Method | Exact sequence | Mean sequence F1 | Valid plan | Mean context | Prompt tokens | Total tokens | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-k (k=4) | 100.00% | 100.00% | 100.00% | 3114.2 chars | 137144 | 198324 | 18.24 s |
| Static all | 96.67% | 98.89% | 100.00% | 6630.0 chars | 235821 | 312818 | 23.64 s |

Relative to the static prompt, Top-k retrieval reduced catalog context by **53.03%**, prompt tokens by **41.84%**, total tokens by **36.60%**, and observed mean latency by **22.82%**. Top-k generated the exact annotated action sequence on 60/60 tasks. Static prompting generated 58/60 exact sequences; the two mismatches (D01 and S17) omitted Place after Pick. All 120 plans passed schema and state validation.

## Retrieval ablation

| k | Mean skill recall | Complete recall | Mean skill context |
|---:|---:|---:|---:|
| 1 | 58.61% | 31.67% | 778.1 chars |
| 2 | 84.72% | 63.33% | 1536.6 chars |
| 3 | 97.50% | 90.00% | 2320.2 chars |
| 4 | 100.00% | 100.00% | 3114.2 chars |
| 6 | 100.00% | 100.00% | 4687.0 chars |

Top-4 was the smallest tested depth with 100% complete skill recall. Recovery-template retrieval achieved 100% Recall@1 on the 12 recorded failure descriptions.

## Interpretation limits

- Each planning condition was run once per task. The observed 3.33 percentage-point exact-sequence difference is descriptive and is not sufficient for a significance claim.
- The benchmark measures retrieval and plan generation. It does not establish MuJoCo task success; execution experiments must report physical state-change criteria separately.
- API latency was measured under four-way concurrency and includes provider-side queueing. Token counts and context length provide more stable efficiency evidence.
- The recorded run submitted Top-k jobs before static jobs, so provider load and condition order may confound the latency difference. Future repetitions use interleaved condition submission.
- The tasks and skill cards were authored for this project. A held-out paraphrase set or additional external annotators would strengthen generalization claims.
- The retriever is lexical TF-IDF with deterministic dependency expansion, not a dense embedding retriever.
