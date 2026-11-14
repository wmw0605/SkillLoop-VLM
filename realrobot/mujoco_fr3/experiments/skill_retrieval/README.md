# Skill Retrieval Experiments

本目录记录技能卡 Top-k 检索与全量静态提示的对比实验。

## 固定数据

- `tasks.json`：60 条固定任务及金标准动作序列。
- `build_dataset.py`：确定性生成数据集，并检查任务数量和 ID 唯一性。
- `run_benchmark.py`：运行本地检索消融和 DashScope 规划主实验，支持 JSONL 断点续跑。
- `generate_report.py`：从正式结果生成 Markdown 报告、PDF/PNG 图和 LaTeX 表格。

## 正式结果

正式结果位于 `results/main_qwen38flash_20261012/`：

- `run_manifest.json`：模型、数据哈希、运行参数和代码版本。
- `planning_records.jsonl`：120 条逐任务原始记录。
- `planning_summary.json` / `.csv`：主实验汇总。
- `local_retrieval_samples.json`：不同 k 值的逐任务检索结果。
- `local_retrieval_summary.json`：Recall@k 与上下文长度汇总。
- `EXPERIMENT_REPORT.md`：论文写作可用的结果与限制说明。
- `figures/`：矢量图、PNG 预览、LaTeX 表格和插图代码。
- `run.log`：完整控制台日志。

`results/pilot_20261012/` 和 `results/pilot_v2_20261012/` 是输出契约调试记录，不用于论文主结果。`results/local_20261012/` 是正式运行前的本地检索检查；正式目录中已经重新保存相同协议下的本地消融结果。

## 复现

```bash
python experiments/skill_retrieval/build_dataset.py

python experiments/skill_retrieval/run_benchmark.py \
  --suite all \
  --workers 4 \
  --output-dir experiments/skill_retrieval/results/<run_name>

python experiments/skill_retrieval/generate_report.py \
  --result-dir experiments/skill_retrieval/results/<run_name>
```

运行规划实验需要项目根目录的 `api.key` 或环境变量 `DASHSCOPE_API_KEY`。密钥不会写入任何实验记录。

## 报告规则

- 正式主实验使用 Qwen3.8-Flash，每个条件每条任务调用一次。
- Top-k 主条件使用 `k=4`，因为本地消融显示它是达到 100% 完整技能召回的最小 k。
- 静态条件加载六张技能卡和四张恢复模板。
- 延迟是在四路并发、Top-k 任务先提交的条件下测得，可能受服务端队列和运行顺序影响。
- 当前结果属于规划实验，不能替代 MuJoCo 物理执行成功率。
