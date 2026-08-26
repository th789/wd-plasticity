# Weight Decay Improves Language Model Plasticity

> Paper: [Weight Decay Improves Language Model Plasticity](https://arxiv.org/pdf/2602.11137), ICML 2026

This repo contains the code used for pretraining, finetuning, and evaluating the language models studied in this paper.

## Repo layout


| Stage                                  | Folder                              | Description                                                                                                                                                       |
| -------------------------------------- | ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pretraining                            | `evolm/pretrain`                    | LitGPT-based trainer used for pretraining and continued pretraining                                                                                               |
| Supervised finetuning                  | `evolm/finetune`                    | LLaMA-Factory-based trainer used for supervised finetuning                                                                                                        |
| Evaluation, chain-of-thought reasoning | `evolm/evaluation/cot-eval-harness` | Minimal harness for evaluating CoT-style reasoning outputs (math, code, etc.) via greedy/sampled generation plus reward-model or rule-based scoring              |
| Evaluation, standard benchmarks        | `evolm/evaluation/lm-evaluation-harness`  | EleutherAI's `lm-evaluation-harness`, used for standard zero-/few-shot benchmark evaluation (e.g. MMLU, GSM8K, ARC)                                        |
| Evaluation, safety                     | `safety-eval`                         | Evaluates model responses to (malicious) instructions using a harmfulness reward model judge                            |
| Linear probing                         | `linear-probing`                    | Trains linear probes on model hidden-state representations (e.g. for text classification tasks) to analyze learned representations across layers and checkpoints |
| Rank analyses                          | `rank-analyses`                     | Computes the pseudo-rank of attention weight matrices (via SVD) across layers/checkpoints |


> Note: The different modules may require different Python virtual environments — see each subfolder's own README for setup and usage instructions.
