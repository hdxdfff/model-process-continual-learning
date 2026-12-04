# Reproduction

Run the commands below from a clone of this repository. The shipped workload is synthetic.

## CPU benchmark and runtime

Install the package and run the deterministic workload check and transactional runtime tests.

```sh
python -m pip install -e .
python scripts/run_cpu_smoke.py
python -m unittest discover -s tests -p 'test_model_process_runtime.py' -v
```

The tests for the broader research code use the neural dependencies. For a CPU-only installation, install the appropriate CPU build of PyTorch for your platform before installing the optional extra.

```sh
python -m pip install -e '.[neural]'
python -m unittest discover -s tests -v
```

Start the tiny Transformer demo with a fresh store. It creates its weights locally and checks recovery in another Python interpreter.

```sh
python scripts/run_model_process_smoke.py --store work/tiny-transformer
```

## Two-project document workflow

The CPU rule strategy generates actual DOCX files in the synthetic environment. Supply a new output directory on each run.

```sh
python -m scripts.run_autonomy_dual_project program \
  --seeds examples/dual-project-seeds.txt \
  --output work/dual-project
```

Inspect the resulting history and report objects under `work/dual-project`. The physical model and v2 experiment runners also support separately registered cohorts, with their seed, model, and resource arguments described by the individual CLIs.

## Paid-rule evidence replay

Download `paid-rule-study-evidence.tar.gz` from the [v0.1.0 release](https://github.com/hdxdfff/model-process-continual-learning/releases/tag/v0.1.0). It contains the synthetic workload, original registered method, sealed predictions and ledgers, and content-addressed private state for all 24 branches.

```sh
python -m pip install -e '.[neural]'
python scripts/reproduce_paid_rule_results.py paid-rule-study-evidence.tar.gz
```

The replay verifies file hashes, recalculates scores and paired comparisons, and validates the learning commits and acquisition schedule from the sealed evidence. It runs on CPU and uses local fixture state.

The live runner is `scripts/run_model_process_rule_study.py`. It expects a registered dataset, a fresh output directory, and a worker built from `scripts/autonomy_holdout_boundary.c`. The live isolated worker uses Linux user and network namespaces and Landlock. Torch, transformers, and their libraries must be available to the worker through the runner's `--site` and `--library` arguments. The frozen method included in the archive is the exact digest input for this study.
