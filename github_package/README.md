# Running the four-outcome GP-Cox model

Use Python 3.11 and run the commands from this directory. Create and activate a virtual environment, then install the requirements.

```sh
python -m venv .venv
# Activate .venv before installing dependencies.
python -m pip install -r requirements.txt
```

The runtime executes notebook cells with the invoking Python interpreter. Prepare the eight harmonised eICU and MIMIC-IV workbooks described in the [data requirements](data/README.md). The [cohort SQL](data_extraction/) identifies eligible stays.

## Train and evaluate

```sh
python run_pipeline.py preflight --data-dir data
python run_pipeline.py all --data-dir data --output-dir outputs/primary
```

The `all` command trains G, continues its checkpoints to 2G without exchange, and runs Boundary, Live-online and End-only. Train and exchange stages can also run individually.

```sh
python run_pipeline.py train --budget G --data-dir data --output-dir outputs/primary
python run_pipeline.py train --budget resume2G --data-dir data --output-dir outputs/primary
python run_pipeline.py exchange --strategy boundary --data-dir data --output-dir outputs/primary
python run_pipeline.py exchange --strategy live_online --data-dir data --output-dir outputs/primary
python run_pipeline.py exchange --strategy end_only --data-dir data --output-dir outputs/primary
```

G uses 12 Phase A and 20 Phase C generations. `resume2G` restores G, continues Phase A by 12 generations and uses 40 Phase C generations. Direct `--budget 2G` trains from scratch. Run G in the same output directory before continuation. Exchange-only runs can use `--upstream-dir` to read compatible upstream artifacts from another directory.

Use `--seed` for training and `--policy-seed` for End-only cross-validation. Use a separate output directory for each seed or budget. Outputs are generated locally. For a short environment check, run `train --budget G --endpoint death_hospice --smoke` with the same data arguments and a separate output directory.

## Main code

| Component | Entry point |
| --- | --- |
| Training, continuation and exchange commands | [run_pipeline.py](run_pipeline.py) |
| Phase A expressions, Phase B time interactions and Phase C rules | [single_target_checkpoint.ipynb](runtime/single_target_checkpoint.ipynb) |
| Boundary and Live-online | [Checkpoint exchange runner](runtime/checkpoint_fair_multitarget_experiments/run_g_to_2g_exchange.py) |
| End-only ranking and transfer decisions | [relation_weight_exchange.py](runtime/end_only_backend/relation_weight_exchange.py) |
| Recipient Cox evaluation for End-only | [frozen_endpoint_evaluator.py](runtime/end_only_backend/frozen_endpoint_evaluator.py) |

End-only ranks eligible donor structures by fixed relation weight. Phase A expressions and Phase C rules have separate shortlist quotas. The default Phase C quota evaluates up to one rule per recipient and is shared by single indicators and two-condition AND rules. Each shortlisted Phase C rule must strictly improve C-index in every recipient validation fold. Set `--phase-c-top-k 0` to disable Phase C trials. The fixed settings are in [end_only_defaults.json](config/end_only_defaults.json).

## DeepSurv and random survival forest

```sh
python -m pip install -r requirements-baselines.txt
python run_pipeline.py baselines --data-dir data --output-dir outputs/baselines
```
