# Architecture

A model process owns a stable process ID, a base-model reference, private backend state, and a causal version history. The base reference identifies the model, revision, and content fingerprint. The runtime compares it when recovering a process.

## State and transactions

[ModelProcess](../src/model_process/runtime.py) can spawn or resume an instance, record verified experiences, learn or consolidate, checkpoint, fork, roll back, and hibernate. A backend defines inference, snapshot and restore, and optional learning methods. The neural backend implements separate fast and slow LoRA adapters.

[ProcessStore](../src/model_process/store.py) stores immutable objects by SHA-256 and publishes heads through SQLite transactions. Generation checks fence stale sessions. Before attempting an update, the runtime captures the private state and evaluates the candidate against the configured checks. A rejected update restores the previous snapshot. A fork gives the new instance its own process ID and heads, with shared ancestry.

The [stream ledger](../src/mpbench/stream_ledger.py) records first submissions, budgets, feedback purchases, releases, and measured work. Feedback becomes eligible for learning after the recorded release time. Recovery can reconcile an already committed update with an unsettled ledger entry.

## Execution and workload

The [isolated backend](../src/model_process/isolated_backend.py) exchanges bounded local RPC messages with a worker. The [residency manager](../src/model_process/residency.py) coordinates a local execution slot. Some Linux experiments add kernel-enforced filesystem and network restrictions around the worker.

MPBench includes deterministic task streams and blinded evaluators. Experiments distinguish closed-book adaptation from performance that uses an external archive. The document-duty environment adds two projects, changing authority rules, delayed acknowledgements, and an independent receiver that validates the generated DOCX and its version history.

The [research report](RESEARCH.md) describes the engineering tests and the remaining scientific acceptance criteria.
