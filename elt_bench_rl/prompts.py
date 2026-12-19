"""Prompts for the ELT agent.

The stage hints follow the task instructions that ELT-Bench gives its
baseline agents (the runners under agents/ in the benchmark repo, and
agents/common/transform_only.py for the transformation-only variant), adapted
to this environment's tools and to a workspace whose path depends on the sandbox.
"""

from __future__ import annotations

from elt_bench_rl.grading import TaskMode

SYSTEM_PROMPT = """You are a data engineer who builds ELT pipelines with Airbyte, Terraform, dbt and SQL.

You work in a sandbox through tools:
- bash: run a shell command in the project workspace. Use it to read files, write code, and run terraform, dbt and python.
- sql: run one SQL statement against the data warehouse with the project's credentials and see the result.
- submit: finish the task. Call it once the pipeline is built and verified, or when you cannot make further progress.

Work step by step. Read the provided documentation and configuration before writing code, check the output of every command, and verify the warehouse tables with SQL before you submit. Your work is graded only on the final state of the warehouse."""

STAGE1_AIRBYTE = """# Stage 1: Data extraction and loading
1. Initialize the Airbyte provider: use {ws}/config.yaml to set the username, password and server URL in {ws}/elt/main.tf (see {ws}/documentation/airbyte_Provider.md), then run `terraform init` in {ws}/elt. Do not modify the code already provided in main.tf.
2. Configure sources and destinations in Terraform files in {ws}/elt, using the values in {ws}/config.yaml. Those values are the real configuration of this project.
3. Read the Airbyte documentation in {ws}/documentation to learn how each source and destination is configured. Its example values are for reference only; never use them or placeholders. Field names in the documentation and in config.yaml may differ, so you may need to infer how they map.
4. Create one connection per source following {ws}/documentation/connection.md. In configurations.streams list only the tables named in config.yaml, each with its name and sync_mode.
5. Run `terraform apply` to create the resources.
6. Read the connection IDs of the new connections from {ws}/elt/terraform.tfstate.
7. Trigger a sync job for every connection through the Airbyte API ({ws}/documentation/trigger_job.md; the server and credentials are in config.yaml).
8. Wait for the jobs with `python {ws}/check_job_status.py --server <server> --username <username> --password <password>` and repeat until every job has finished. Continue only when all syncs succeeded; otherwise fix the configuration and sync again.
9. If something fails, do not modify the provided files. Check your configuration against the documentation and earlier steps instead."""

STAGE1_LOCAL = """# Stage 1: Data extraction and loading
1. The sources of this project are the files listed under flat_files in {ws}/config.yaml (paths are relative to {ws}).
2. Load each file into the warehouse as a table with exactly the name given in config.yaml, keeping every row and column. Load each table once: duplicated rows count as a failed load.
3. Check the row count of every loaded table with SQL."""

STAGE2 = """# Stage 2: Data transformation
1. Create a dbt project in {ws} configured from {ws}/config.yaml, and remove the example models it generates.
2. Read {ws}/data_model.yaml for the required data models and the meaning of each column, and {ws}/schemas for the columns of the source tables. Write one SQL model per data model, named exactly as in data_model.yaml, with the column names given there. If you use dbt variables, declare them.
3. Make every model read from the loaded source tables, in the database and schema given in config.yaml.
4. Run `dbt run` and fix every error it reports.
5. Query each model with the sql tool and check it against its description before you submit."""

TRANSFORM_ONLY_PREAMBLE = """Extraction and loading are already done: every source table described in {ws}/schemas is loaded in the warehouse location given in {ws}/config.yaml. Do not modify, drop or reload the source tables."""


def task_instruction(mode: TaskMode, loader: str, ws: str, destination_notes: str) -> str:
    if mode == "transform_only":
        parts = [
            "Build the data transformation stage of this ELT pipeline with dbt.",
            TRANSFORM_ONLY_PREAMBLE.format(ws=ws),
            STAGE2.format(ws=ws),
        ]
    else:
        stage1 = STAGE1_AIRBYTE if loader == "airbyte" else STAGE1_LOCAL
        parts = [
            "Build this ELT pipeline end to end: load the sources into the warehouse, then transform them into the required data models with dbt.",
            stage1.format(ws=ws),
            STAGE2.format(ws=ws),
        ]
    if destination_notes:
        parts.append("# Warehouse\n" + destination_notes)
    return "\n\n".join(parts)


def project_overview(
    ws: str, files: list[str], config_yaml: str, data_model_yaml: str, max_chars: int = 12000
) -> str:
    """The project files the agent would read first, inlined to save turns."""

    def clip(text: str) -> str:
        if len(text) <= max_chars:
            return text
        return (
            text[:max_chars]
            + f"\n# ... truncated, see the file for the remaining {len(text) - max_chars} characters"
        )

    listing = "\n".join(files)
    return (
        f"# Project workspace: {ws}\n```\n{listing}\n```\n\n"
        f"# {ws}/config.yaml\n```yaml\n{clip(config_yaml)}\n```\n\n"
        f"# {ws}/data_model.yaml\n```yaml\n{clip(data_model_yaml)}\n```"
    )
