# Model Process

Model Process is a research runtime for model instances that keep their identity, private learning state, and version history across tasks and restarts. It also includes MPBench, a benchmark for measuring continual adaptation with controlled feedback and comparable memory baselines.

The runtime supports verified updates, checkpoints, forks, rollback, hibernation, and recovery. It persists private adapters, optimizer state, and random number generator state on top of an identified base model. A separate stream ledger records the first answer, resource costs, and when feedback becomes available.

## Quick start

Use Python 3.12 for the documented experiments.

```sh
git clone https://github.com/hdxdfff/model-process-continual-learning.git
cd model-process-continual-learning
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/run_cpu_smoke.py
python -m unittest discover -s tests -p 'test_model_process_runtime.py' -v
```

The benchmark smoke test generates a deterministic 60-task stream. The runtime tests exercise update admission, durable state, forks, rollback, and restart using a small in-process backend.

The [reproduction guide](docs/REPRODUCE.md) covers the tiny Transformer recovery demo, the two-project document workflow, and independent replay of the published paid-feedback study.

## Research results

| Study | Observed result |
| --- | --- |
| Real GPU fault recovery | A Qwen3.5-2B engineering trial injected failures at three transaction boundaries. The recovered and uninterrupted runs agreed on 100 first answers, 20 learning updates, and their private states. |
| Closed-book neural adaptation | With retrieval disabled and public mappings supplied, a targeted Qwen3.5-2B table audit improved from 162/384 to 194/384. |
| Paid rule learning | Across three new 100-cycle histories, active rule learning achieved 1,046/1,500 correct symbol first answers versus 941/1,500 for active step retrieval. Both reached 141/144 on cross-family numeric transfer. |
| Long-horizon document duties | In an independent 128-step trial, the model strategy completed 200/256 obligations on time versus 232/256 for the strongest deadline-rule baseline. The joint autonomy criteria remain open. |

See the [research report](docs/RESEARCH.md) for the comparisons, failure cases, and statistical scope. The [three-history study](research/paid-rule-study/) includes machine-readable results and a manifest for its evidence archive.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/model_process](src/model_process/) | Transactional runtime, private model state, isolated workers, and residency management |
| [src/mpbench](src/mpbench/) | Workload generation, validation, metrics, and the paid-feedback ledger |
| [scripts](scripts/) | Experiment runners, baselines, and verification tools |
| [tests](tests/) | Runtime, workload, recovery, and evaluation tests |
| [docs](docs/) | Architecture, reported results, and reproduction instructions |

The project is available under the [MIT License](LICENSE). Imported model dependencies and downloaded backbones retain their respective licenses.
