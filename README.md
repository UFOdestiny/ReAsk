# PrefixQ: Reasoning Prefix Queries for Transferable Confidence Estimation without Target Labels

Code for **PrefixQ**, a confidence estimator that scores a reasoning model's answers, including for a newly deployed
model that has no labeled responses.

<p align="center"><img src="assets/framework.png" width="100%" alt="PrefixQ overview"></p>

PrefixQ queries the frozen model at cached prefixes of a completed reasoning trace with three kinds of short
questions:

- **Intermediate answers**: which answer would it give if its reasoning stopped here? Incorrect responses
  converge on their final answer *a* later.
- **Answer likelihood**: how probable is *a* after the prefix (teacher-forced, no decoding)?
- **Alternative answers**: which answer would it give if *a* were wrong? The alternative takes a larger share of
  probability when *a* is incorrect.

A stacked logistic-regression and gradient-boosting classifier combines these features with token-probability
features of the original generation. To score a new model, the classifier is fitted on labeled responses of
**other models on other datasets**, and every feature is replaced by its **rank** within the new model's unlabeled
responses, which removes model-specific scales. Every query continues the cached trace and decodes only a short
answer: generating a response and running all PrefixQ queries takes 1.07× the time of generation alone (median
over the main models on MATH500).

Variants: **PrefixQ-Lite** keeps a minimal set of queries (four checkpoints, the likelihood of *a*, and the
alternative at the end); **PrefixQ@8** adds the consensus of eight sampled traces.

## Results

Macro AUROC without any label from the target model or dataset (classifiers fitted on the other models'
responses to the other datasets, rank features):

| Settings | PrefixQ | Token probs. + early-exit signals | Token probs., all target labels |
| --- | :---: | :---: | :---: |
| 8 benchmarks × 4 models (30 settings) | **0.813** | 0.790 | 0.787 |
| Held-out models: Qwen3-32B, gpt-oss-120b, Falcon3-7B (23) | **0.815** | 0.796 | 0.783 |
| Unseen tasks: HotpotQA, MuSiQue, DROP (21) | **0.763** | 0.720 | 0.733 |

With target labels (in-domain, out of fold, 30 settings), PrefixQ reaches 0.836 macro AUROC and PrefixQ@8 0.891,
against 0.787 for token-probability features and 0.869 for self-consistency over eight samples.

## Installation

Python 3.10 or newer:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

The GPU stages also need `torch>=2.9`, `transformers>=4.57`, and `vllm>=0.11` in a CUDA environment. The
scoring stages run on CPU.

## Configuration

All paths come from `.env`. Copy the template and edit it; variables exported in the shell take precedence,
relative paths resolve against the repository root, and `PREFIXQ_ENV_FILE` (or the earlier `REASK_ENV_FILE`) selects another file.

```bash
cp .env.example .env
python -m prefixq.config        # print the resolved paths
```

| Variable | Default | Content |
| --- | --- | --- |
| `MODELS_ROOT` | `models` | One folder per model, named as in `prefixq/backbones.py` |
| `DATASETS_ROOT` | `data` | Benchmark mirrors written by `scripts/download_data.py` |
| `EXP_ROOT` | `outputs` | Generations, query caches, features, scores, and logs |
| `PYTHON` | `python` | Interpreter used by the Bash launchers |
| `HF_HOME` | unset | Hugging Face cache for the dataset download |

## Models and data

| Role | Models (folder under `MODELS_ROOT`) | Traces per question |
| --- | --- | :---: |
| Main models | `Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Ministral-8B-Instruct-2410`, `gpt-oss-20b` | 8 |
| Held-out models | `Qwen3-32B`, `gpt-oss-120b`, `Falcon3-7B-Instruct` | 1 |

| Role | Benchmarks |
| --- | --- |
| Design matrix | GSM8K, MATH500, Minerva-Math, OlympiadBench, AIME 2024–2026, GPQA-Diamond, MMLU-Pro (1,000 questions), TriviaQA (982 questions) |
| Unseen tasks | HotpotQA (bridge questions with 10 paragraphs), MuSiQue-Ans (20 paragraphs), DROP (numerical answers); 1,000 questions each |

Download the benchmarks from the Hugging Face Hub. GPQA is gated: accept its terms on the Hub and run
`huggingface-cli login` first.

```bash
python scripts/download_data.py                  # all benchmarks, or --only math500,gsm8k
```

## Quick start: one setting

A setting is one benchmark answered by one model; its cache tag is `{dataset}_{model}_k{K}`.

```bash
TAG=math500_qwen8b_k8
python -m prefixq.pipeline.generate --model qwen8b --dataset math500 --tag $TAG --k 8
for stage in endpoint intermediate_answers alternatives; do
  python -m prefixq.pipeline.$stage --gen-tag $TAG
done
python -m prefixq.features.build --tags $TAG
OMP_NUM_THREADS=1 python -m prefixq.score --tag $TAG                 # in-domain, out of fold
```

`EXP_ROOT/prefixq_scores/$TAG.npz` then holds the labels `y` and one score array per variant (`PrefixQ`,
`PrefixQ-Lite`, and `PrefixQ@8` when K > 1). Every module prints its options with `--help`.

## Scoring a new model without its labels

Label-free scoring fits the classifier on the main matrix, so first build and featurize the 8 × 4 main settings
(next section). Then generate and query the new model once per question, and score it:

```bash
TAG=math500_qwen32b_k1
python -m prefixq.pipeline.generate --model qwen32b --dataset math500 --tag $TAG --k 1
for stage in endpoint intermediate_answers alternatives; do
  python -m prefixq.pipeline.$stage --gen-tag $TAG
done
python -m prefixq.features.build --tags $TAG
OMP_NUM_THREADS=1 python -m prefixq.score --tag $TAG --label-free
```

The source settings are the main-matrix settings that share neither the target's model nor its dataset; the
target's labels are used only to report AUROC. A new model needs an entry in `prefixq/backbones.py` (chat format
and the marker that ends its reasoning).

## Reproducing the paper's PrefixQ scores

The job queue builds the settings of each matrix from the registries in `prefixq/benchmarks.py`:

| Matrix | Settings |
| --- | --- |
| `main` | 8 benchmarks × 4 main models, 8 traces per question |
| `heldout` | 8 benchmarks × 3 held-out models, one trace per question |
| `unseen_tasks` | 3 unseen tasks × 7 models, one trace per question |

Start one worker per GPU. Workers share the queue through lock directories under `EXP_ROOT/locks`, and every
stage skips outputs that already exist, so the queue can be restarted at any time:

```bash
bash scripts/run_queue.sh main,heldout,unseen_tasks 0,1,2,3
bash scripts/queue_status.sh                               # progress and failed jobs
python -m prefixq.pipeline.queue main --list                 # the jobs and their state
bash scripts/run_stage.sh alternatives 0 math500_qwen8b_k8    # one stage outside the queue
```

Then build the features and score every setting: in-domain for the main matrix, label-free for all settings.
Run scikit-learn single-threaded per process, since OpenMP oversubscription slows the boosted trees considerably:

```bash
python -m prefixq.features.build
export OMP_NUM_THREADS=1
for tag in $(python -c "from prefixq.benchmarks import *; print(*[tag_of(d, m) for d in DATASET_KEYS for m in MODEL_KEYS])"); do
  python -m prefixq.score --tag $tag
  python -m prefixq.score --tag $tag --label-free
done
for tag in $(python -c "from prefixq.benchmarks import *; print(*[tag_of(d, m, 1) for d in DATASET_KEYS + UNSEEN_TASK_KEYS for m in HELDOUT_MODEL_KEYS] + [tag_of(d, m, 1) for d in UNSEEN_TASK_KEYS for m in MODEL_KEYS])"); do
  python -m prefixq.score --tag $tag --label-free
done
```

Base-learner predictions are cached under `EXP_ROOT/base_cache` by content hash, so later runs are faster. The
GPU stages of the paper ran on NVIDIA H200 GPUs.

## Repository structure

```
prefixq/
  config.py        paths from .env
  benchmarks.py    benchmarks, models, and the matrices of the paper
  backbones.py     chat formats of the models
  datasets.py      benchmark loaders
  prompts.py       generation prompts
  answers.py       answer extraction, equivalence, and verification
  pipeline/        GPU stages (vLLM): generate, endpoint, intermediate_answers, alternatives, and the job queue
  features/        feature blocks: token probabilities, intermediate answers, alternative answers
  views.py         feature sets of PrefixQ, PrefixQ-Lite, and PrefixQ@8
  classifier.py    stacked classifier and the out-of-fold protocol
  transfer.py      source settings and rank features for label-free transfer
  score.py         in-domain and label-free scoring
scripts/           dataset download and GPU launchers
assets/            figures for this README
```


## License

Code: [MIT](LICENSE). Models and datasets keep their own licenses and access terms.
