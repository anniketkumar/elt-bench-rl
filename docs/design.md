# Design: an RLVR environment for ELT-Bench

## 1. The task

An ELT-Bench task gives an agent a project base and asks for a working pipeline:

* **Inputs.** `config.yaml` (connection details of up to five kinds of sources — PostgreSQL,
  MongoDB, S3 on LocalStack, a REST API, flat files — plus Airbyte and the warehouse),
  `data_model.yaml` (the target models and a description of every column), `schemas/`
  (source table columns), `documentation/` (Airbyte Terraform docs) and `elt/main.tf`.
* **Stage 1, extract and load.** Write Terraform for Airbyte sources, a destination and
  connections; `terraform apply`; trigger syncs through the Airbyte API; wait for them.
* **Stage 2, transform.** Create a dbt project, write one SQL model per data model, `dbt run`.
* **Tools.** A shell (Terraform, dbt, Python, curl) and SQL access to the warehouse, as in
  Spider-Agent, which the paper found helpful.
* **Termination.** The agent submits, stops calling tools, or hits a turn or context limit.

The environment is **stateful**. Files in the workspace, Airbyte resources and jobs, and
warehouse tables all change as the agent works, and the reward depends only on the final
warehouse. So each rollout needs its own copy of everything writable: a sandbox, a warehouse
namespace with its own credentials, and Airbyte resources that write only into that
namespace. Sources are read-only and shared.

## 2. What counts as correct, and how it is verified

A pipeline is correct when (a) every source table is in the warehouse with exactly the
expected number of rows, loaded by Airbyte, and (b) every data model, produced by the
pipeline's dbt project, equals the ground truth: same rows after sorting by the model's
unique key, every gold column present (extra columns allowed), numbers equal under
ELT-Bench's type-aware rule.

Verification is by execution only. After the episode the grader:

1. counts rows of every source table; on Snowflake it also asks the Airbyte API which
   streams of which connections into this rollout's database have a succeeded sync, and
   checks for Airbyte's `_airbyte_extracted_at` column;
2. drops every table or view named like a target model, writes its own dbt profile pointing
   at the rollout's namespace, and runs the agent's dbt project;
3. compares each model the rebuild produced with the ground truth;
4. for every model that earns credit (an exact match, or partial column credit), checks the
   SQL reads from a source or another model, then deletes half of every source table, rebuilds
   again and requires the model's output to change.

## 3. Reward

Outcome rewards are the natural fit: correctness is defined on the final state, and it is
cheap to check exactly. The problem is sparsity. The best agent in the ELT-Bench paper got
3.9% of data models right; with GRPO-style group-relative advantages
(DeepSeekMath, §4.1), a group in which every rollout scores 0 contributes no gradient.
So the outcome reward is graded rather than binary:

```
outcome = (0.2 · load_frac + 0.5 · model_frac + 0.3 · column_frac) / 1.0
reward  = 0.9 · outcome + 0.1 · milestone_frac
```

`load_frac` is stage 1 per table, `model_frac` is the benchmark's own stage-2 measure, and
`column_frac` gives credit for each matching gold column, which separates "nearly right" from
"nothing" during early training. `column=0` recovers the strict metric once the policy is
competent.

DeepSeekMath also found process supervision helpful, but it relies on a trained process
reward model, which we do not have and which would itself be a target for hacking. We use
a small process term made of **verifiable milestones** instead: some table loaded, all tables
loaded, a dbt project exists, the grader's own dbt rebuild succeeded, models have the
required columns. Each is read from system state, counts once, and the term is capped at
0.1 of the reward, so it shapes early behaviour without being worth gaming.

Penalties: -0.1 for a turn whose tool calls cannot be parsed (the episode continues), and
-0.1 for running out of context, added to the warehouse grade rather than replacing it.

## 4. Reward hacking

| Loophole | Defence |
| --- | --- |
| Read the ground truth | it is never in the sandbox; sandboxes map the Hugging Face hosts that serve it to dead addresses; per-rollout warehouse users cannot read other databases |
| Create model tables by hand | models are dropped and rebuilt from the agent's dbt project by the grader |
| Hard-code values in a dbt model | the model's SQL must reference a source or model, and its output must change when the sources change |
| Redirect dbt with a custom profile | the rebuild uses the grader's profile |
| Load with a script instead of Airbyte | loads count only with a succeeded Airbyte job (from the API, not the agent's Terraform state) and Airbyte's columns |
| Duplicate loads | exact row counts |
| Exploit numeric tolerance | integers exact, decimals to the shared precision |
| Farm the shaping term | verified, counted once, capped, zeroed when hard-coding is detected |
| Quit early to avoid a bad grade | every ending is graded the same way |
| Tamper with other rollouts | separate namespace, role and user per rollout |

Known gaps. The perturbation check can in principle flag a legitimate model whose output
does not depend on the rows deleted (we delete half of *every* source table, which makes
this unlikely for ELT-Bench's entity-level models). A model could still special-case the
perturbed data, for example by comparing source row counts with numbers it saw during the
episode and returning literals only when they match; that takes deliberate logic that is
harder to write than the model itself, so we treat it as low risk. `LocalSandbox`, used for tests, is not a security
boundary; training uses `DockerSandbox`. The host blocking inside it is a guard rail, since the
agent runs as root; strict egress control belongs at the Docker network level.

## 5. Efficiency

* **Parallel, isolated rollouts.** A group's sandboxes and namespaces are created
  concurrently; rollouts never wait on each other.
* **Transform-only mode.** Snowflake zero-copy clones of correctly loaded source schemas
  remove the Airbyte step (minutes per sync) for curriculum or transformation-focused training.
* **Grading cost.** One fetch per model, comparison in memory; the perturbation rebuild can be
  sampled per rollout (`perturbation_prob`).
* **Asynchronous training.** `max_steps_off_policy` lets sampling run ahead of optimizer steps
  so a slow rollout does not hold up the batch; a failed group is dropped, not fatal.
* **Next steps.** Cache Airbyte loads by a hash of the normalized connection configuration
  and clone verified tables instead of re-syncing; keep a pool of warm sandboxes; compare
  inside the warehouse with hashed aggregates before fetching rows.

## 6. Code map

| Concern | Module |
| --- | --- |
| Episode, tools wiring, group builder, dataset | `env.py` |
| bash / sql / submit | `tools.py` |
| Grader, reward | `grading.py`, `compare.py`, `airbyte.py` |
| Warehouses (pluggable) | `destinations/` |
| Sandboxes | `sandbox.py` |
| Training, single rollout | `train.py`, `scripts/rollout_one.py` |
