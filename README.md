# Relation-aware GP–Cox core algorithms and cohort queries

This release documents the core algorithm decisions in the four-outcome
cervical spinal cord injury study. The Python functions are compact extracts
and adaptations of the study code. They accept prepared objects such as
in-memory candidate structures, an existing GP toolbox or concordance values
from already computed eICU folds. Batch training, checkpoint orchestration,
external validation, statistical reporting and figure generation are outside
the release.

## Python files

| File | What it shows |
| --- | --- |
| `gp_cox.py` | Phase A tree representation, genetic operators and penalised concordance fitness. Phase B time bases and likelihood-based selection. Phase C indicator/AND design, genetic operators, rule fitness and local rule-count selection. |
| `early_transfer.py` | Terminal mapping by feature name, one-time Boundary placement at G, temporary parent slots for migrants, and Live-online donor crossover during continuation. It also gives the relation-weighted Phase C donor score for already aggregated rule candidates. |
| `end_only.py` | Relation-weight screening and deduplication, per-recipient Phase A and Phase C shortlists, four-fold acceptance criteria and the global cap. These decisions correspond to equations (13)–(17) in the manuscript. |

The Phase A toolbox uses NumPy and DEAP. The Phase B basis and Phase C design
functions use NumPy. The End-only decision functions use Python's standard
library.

## Configuration and decision inputs

`settings.json` contains the study settings used by the extracts. Both relation
matrices are shared by Boundary, Live-online and End-only. Rows represent
recipients and columns represent donors. `endpoint_order` gives the ordering
for both axes.

- **Boundary.** Supply an existing population and the mapped donor records for
  the recipient. The procedure considers donors from the matching checkpoint
  call. Recipient placements are sampled at evenly spaced points across the
  fitness-ranked population. Each donor is tested in available tree slots and
  is subject to the placement-gain threshold and migration cap.
- **Live-online.** Supply mapped donor records for the recipient and the
  offspring of a resumed generation. The procedure attempts donor crossover
  with a configured probability and retains a change only when it is effective
  and respects the tree-height limit.
- **End-only.** Supply the frozen upstream structures and the recipient's
  eligible inputs. After shortlisting, use the paired reference and augmented
  C-indices in eICU fold order as `FoldEvidence`. The score tuples represent
  evaluations of one candidate at a time. The returned pairs identify
  structures to retain and their mean concordance gains.

## Cohort SQL

`cohort_sql/` contains the existing cohort-identification SQL for eICU and
MIMIC-IV, together with the eICU cohort definition. The queries describe
screening and ICU-stay linkage. The bundle contains source text and configuration
only, with no query outputs or patient-level files.
