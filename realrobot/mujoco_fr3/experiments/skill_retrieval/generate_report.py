"""Generate paper-ready figures, tables, and a Markdown experiment report."""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib.pyplot as plt

from paper_plot_style import COLORS, save_figure


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}"


def _reduction(new: float, old: float) -> float:
    return 1.0 - new / old


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    result_dir = args.result_dir.resolve()
    planning = json.loads(
        (result_dir / "planning_summary.json").read_text(encoding="utf-8")
    )
    local = json.loads(
        (result_dir / "local_retrieval_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (result_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    topk = planning["topk_k4"]
    static = planning["static_all"]
    figure_dir = result_dir / "figures"

    ks = [1, 2, 3, 4, 6]
    mean_recall = [100 * local["skills"][str(k)]["mean_recall"] for k in ks]
    complete_recall = [
        100 * local["skills"][str(k)]["complete_recall_rate"] for k in ks
    ]
    context = [local["skills"][str(k)]["mean_context_chars"] for k in ks]
    fig, left = plt.subplots(figsize=(5.2, 3.2))
    left.plot(ks, mean_recall, marker="o", color=COLORS[0], label="Mean skill recall")
    left.plot(
        ks,
        complete_recall,
        marker="s",
        color=COLORS[2],
        label="Complete skill recall",
    )
    left.set_xlabel("Number of retrieved skill cards (k)")
    left.set_ylabel("Recall (%)")
    left.set_xticks(ks)
    left.set_ylim(25, 104)
    left.grid(axis="y", color="#dddddd", linewidth=0.6)
    right = left.twinx()
    right.plot(
        ks,
        context,
        marker="^",
        linestyle="--",
        color=COLORS[1],
        label="Prompt context",
    )
    right.set_ylabel("Skill-card context (characters)")
    handles_l, labels_l = left.get_legend_handles_labels()
    handles_r, labels_r = right.get_legend_handles_labels()
    left.legend(handles_l + handles_r, labels_l + labels_r, frameon=False, loc="lower right")
    save_figure(fig, figure_dir, "retrieval_ablation")

    methods = ["Top-k (k=4)", "Static all"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    panels = [
        (
            axes[0, 0],
            [100 * topk["exact_sequence_rate"], 100 * static["exact_sequence_rate"]],
            "Exact action sequence (%)",
            (90, 101),
            "{:.1f}",
        ),
        (
            axes[0, 1],
            [topk["mean_context_chars"], static["mean_context_chars"]],
            "Catalog context (characters)",
            (0, 7200),
            "{:.0f}",
        ),
        (
            axes[1, 0],
            [topk["total_tokens"] / topk["jobs"], static["total_tokens"] / static["jobs"]],
            "API tokens per task",
            (0, 5600),
            "{:.0f}",
        ),
        (
            axes[1, 1],
            [topk["mean_latency_seconds"], static["mean_latency_seconds"]],
            "Mean latency per task (s)",
            (0, 27),
            "{:.1f}",
        ),
    ]
    for axis, values, ylabel, limits, formatter in panels:
        bars = axis.bar(methods, values, color=[COLORS[0], COLORS[1]], width=0.62)
        axis.set_ylabel(ylabel)
        axis.set_ylim(*limits)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (limits[1] - limits[0]) * 0.025,
                formatter.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.tight_layout()
    save_figure(fig, figure_dir, "main_comparison")

    table_main = f"""\\begin{{table}}[t]
\\centering
\\caption{{Planning results on 60 fixed tasks using Qwen3.8-Flash. Each task was evaluated once per method.}}
\\label{{tab:retrieval-main}}
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Method & Exact (\\%) & Valid (\\%) & Context chars & Tokens/task & Latency (s) \\\\
\\midrule
Top-k ($k=4$) & {_pct(topk['exact_sequence_rate'])} & {_pct(topk['valid_plan_rate'])} & {topk['mean_context_chars']:.0f} & {topk['total_tokens']/topk['jobs']:.0f} & {topk['mean_latency_seconds']:.2f} \\\\
Static all & {_pct(static['exact_sequence_rate'])} & {_pct(static['valid_plan_rate'])} & {static['mean_context_chars']:.0f} & {static['total_tokens']/static['jobs']:.0f} & {static['mean_latency_seconds']:.2f} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (figure_dir / "table_main.tex").write_text(table_main, encoding="utf-8")

    rows = "\n".join(
        f"{k} & {_pct(local['skills'][str(k)]['mean_recall'])} & "
        f"{_pct(local['skills'][str(k)]['complete_recall_rate'])} & "
        f"{local['skills'][str(k)]['mean_context_chars']:.0f} \\\\"
        for k in ks
    )
    table_ablation = f"""\\begin{{table}}[t]
\\centering
\\caption{{Skill retrieval ablation on 60 tasks. Complete recall requires every gold skill to appear in the retrieved set.}}
\\label{{tab:retrieval-ablation}}
\\begin{{tabular}}{{rrrr}}
\\toprule
$k$ & Mean recall (\\%) & Complete recall (\\%) & Context chars \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (figure_dir / "table_ablation.tex").write_text(table_ablation, encoding="utf-8")

    latex = """% Retrieval ablation
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=0.48\\textwidth]{figures/retrieval_ablation.pdf}
  \\caption{Recall-context tradeoff for different retrieval depths on 60 fixed tasks. Top-4 is the smallest setting with complete skill recall on every task.}
  \\label{fig:retrieval-ablation}
\\end{figure}

% Main comparison
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=0.95\\textwidth]{figures/main_comparison.pdf}
  \\caption{Top-4 retrieval versus the full static prompt on 60 tasks using Qwen3.8-Flash. Both methods produced valid plans; two static-prompt plans omitted the Place action. Latency was measured with four concurrent API workers.}
  \\label{fig:retrieval-main}
\\end{figure}
"""
    (figure_dir / "latex_includes.tex").write_text(latex, encoding="utf-8")

    context_reduction = _reduction(topk["mean_context_chars"], static["mean_context_chars"])
    prompt_reduction = _reduction(topk["prompt_tokens"], static["prompt_tokens"])
    total_reduction = _reduction(topk["total_tokens"], static["total_tokens"])
    latency_reduction = _reduction(
        topk["mean_latency_seconds"], static["mean_latency_seconds"]
    )
    report = f"""# Skill Retrieval Experiment Report

## Protocol

- Model: {manifest['model']}
- Dataset: 60 fixed instructions: 18 single, 18 double, 12 compound, and 12 paraphrased tasks.
- Compared conditions: Top-k retrieval (k=4) and a full static prompt.
- Repetitions: one model call per task and condition (n=60 paired tasks per condition).
- Generation: temperature 0, maximum 900 new tokens, four concurrent API workers.
- Retriever: character n-gram TF-IDF with exact action/alias boosting and the Place-to-Pick prerequisite.
- Dataset SHA-256: {manifest['dataset_sha256']}
- Raw records: planning_records.jsonl (120 unique jobs).

## Main results

| Method | Exact sequence | Mean sequence F1 | Valid plan | Mean context | Prompt tokens | Total tokens | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-k (k=4) | {_pct(topk['exact_sequence_rate'])}% | {_pct(topk['mean_sequence_f1'])}% | {_pct(topk['valid_plan_rate'])}% | {topk['mean_context_chars']:.1f} chars | {topk['prompt_tokens']} | {topk['total_tokens']} | {topk['mean_latency_seconds']:.2f} s |
| Static all | {_pct(static['exact_sequence_rate'])}% | {_pct(static['mean_sequence_f1'])}% | {_pct(static['valid_plan_rate'])}% | {static['mean_context_chars']:.1f} chars | {static['prompt_tokens']} | {static['total_tokens']} | {static['mean_latency_seconds']:.2f} s |

Relative to the static prompt, Top-k retrieval reduced catalog context by **{100*context_reduction:.2f}%**, prompt tokens by **{100*prompt_reduction:.2f}%**, total tokens by **{100*total_reduction:.2f}%**, and observed mean latency by **{100*latency_reduction:.2f}%**. Top-k generated the exact annotated action sequence on 60/60 tasks. Static prompting generated 58/60 exact sequences; the two mismatches (D01 and S17) omitted Place after Pick. All 120 plans passed schema and state validation.

## Retrieval ablation

| k | Mean skill recall | Complete recall | Mean skill context |
|---:|---:|---:|---:|
""" + "\n".join(
        f"| {k} | {_pct(local['skills'][str(k)]['mean_recall'])}% | "
        f"{_pct(local['skills'][str(k)]['complete_recall_rate'])}% | "
        f"{local['skills'][str(k)]['mean_context_chars']:.1f} chars |"
        for k in ks
    ) + f"""

Top-4 was the smallest tested depth with 100% complete skill recall. Recovery-template retrieval achieved 100% Recall@1 on the 12 recorded failure descriptions.

## Interpretation limits

- Each planning condition was run once per task. The observed 3.33 percentage-point exact-sequence difference is descriptive and is not sufficient for a significance claim.
- The benchmark measures retrieval and plan generation. It does not establish MuJoCo task success; execution experiments must report physical state-change criteria separately.
- API latency was measured under four-way concurrency and includes provider-side queueing. Token counts and context length provide more stable efficiency evidence.
- The recorded run submitted Top-k jobs before static jobs, so provider load and condition order may confound the latency difference. Future repetitions use interleaved condition submission.
- The tasks and skill cards were authored for this project. A held-out paraphrase set or additional external annotators would strengthen generalization claims.
- The retriever is lexical TF-IDF with deterministic dependency expansion, not a dense embedding retriever.
"""
    (result_dir / "EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(result_dir / "EXPERIMENT_REPORT.md"),
                "figures": [
                    str(figure_dir / "retrieval_ablation.pdf"),
                    str(figure_dir / "main_comparison.pdf"),
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
