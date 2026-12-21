# Relation-aware GP–Cox core algorithms and cohort queries

This release documents the core algorithm decisions in the four-outcome
cervical spinal cord injury study. The Python functions are compact extracts
and adaptations of the study code. They accept prepared objects such as
in-memory constructed features, an existing GP toolbox or concordance values
from already computed eICU folds. Batch training, checkpoint orchestration,
external validation, statistical reporting and figure generation are outside
the release.

## Python files

| File | What it shows |
| --- | --- |
| `gp_cox.py` | Phase A tree representation, genetic operators and penalised concordance fitness. Phase B time bases and likelihood-based selection. Phase C indicator/AND design, genetic operators, rule fitness and local rule-count selection. |
| `early_transfer.py` | Matrix screening and ranking, feature mapping, Boundary migration and parent selection, Live-online crossover, Phase C rule scoring and Boundary population seeding. |
| `end_only.py` | Relation-weight screening and deduplication, per-recipient Phase A and Phase C shortlists, four-fold acceptance criteria and the global cap. These decisions correspond to equations (13)–(17) in the manuscript. |

The Phase A toolbox uses NumPy and DEAP. The Phase B basis and Phase C design
functions use NumPy. The End-only decision functions use Python's standard
library.

## Shared matrices

Load `settings.json` as `config`. The one-decimal entries in `config["matrices"]`
are the weights used in computation. Phase A uses `phase_A` for GP expressions
and Phase C uses `phase_C` for rules. Index each matrix by recipient row and
donor column, excluding the recipient itself. Use `endpoint_order` for both
axes. In Figure 3, favourable disposition (`home`) precedes ICU exit
(`icu_los_gt7d`). In the configuration their order is reversed.

| Strategy | Phase A minimum | Phase C minimum | Candidate limits for each recipient |
| --- | --- | --- | --- |
| End-only | 0.5 raw | 0.5 raw | 2 expressions and 1 rule |
| Boundary | 0.3 raw | 0.2 after exponentiation | 16 trees across checkpoint calls and 16 rules |
| Live-online | 0.5 raw | 0.6 after exponentiation | 2 trees per recipient call and 24 rules |

Thresholds include equality. For example, ICU exit as donor and death or
hospice as recipient give weights of 0.8 in Phase A and 0.4 in Phase C.
End-only can test an expression from that donor. Its rules fall below 0.5.

## Decision inputs

### Early transfer

For `phase_a_candidates(recipient, donor_pools, features_by_call, strategy, config)`,
use `"boundary"` or `"live_online"` as the strategy. The donor pools map task names
to ordered checkpoint records. Each record has an `expression`, ordered
`source_feature_names` and `checkpoint_call_index`. Provide selection flags,
fitness percentile, rank and normalised expression for tie breaking.
`features_by_call` maps the four fold calls and the full fit to ordered
recipient feature names. Filter on the raw weight, then raise the weight
to the strategy's Phase A power for ranking.

- Boundary matches checkpoint calls, reserves space for each represented
  call and fills remaining slots by priority. Pass the current call's list
  to `boundary_migration` at G. Test placements across the fitness ranking
  and reserve parent slots for successful migrant lineages.
- Live-online maps donors from all calls to the current recipient inputs.
  Pass only the current call's list to `live_online_crossover`. Donor trees
  in this list are sampled uniformly during continuation from G to 2G.

`phase_c_shortlist(recipient, rules, strategy, config)` takes an aggregated
pool with one record per distinct AND pair. Each record has `interaction_pair`,
`expr` and `source_endpoints`. The maximum and mean use the powered weights of
all external sources. Apply the threshold to the maximum only. Count recurrence
across the original pool, including the recipient if the rule occurred there.
Quality averages the available min–max scaled values of `max_source_fitness`,
`max_source_loglik_improvement` and `total_source_support_events`. A constant
metric contributes zero.

Check input availability and support in recipient training data after the
shortlist. For Boundary, `boundary_phase_c_seeds` matches supported rules to
distinct locally feasible AND pairs and reserves up to 20% of the initial
population. Live-online has no such reserved slots. Phase C uses 20 generations
at G and 40 for the 2G budget. The caller handles population completion,
support checks and fitting.

### End-only

Pass the frozen 2G features in pool order, eligible recipient inputs,
existing feature keys, `config["matrices"]` and `config["end_only"]` to
`shortlist`. It keeps the first eligible copy of a feature and preserves
pool order for equal weights within each phase. Provide `FoldEvidence` for
one addition at a time with reference and augmented C-indices in matching
eICU fold order. A Phase A expression must improve at least two folds and
lose at most 0.03 on any fold. A Phase C rule must improve all four folds.
`retain_transfers` ranks eligible pairs by mean gain across all recipients
and keeps at most four.

Run `python -m unittest test_transfer` for synthetic checks of these decisions.

## Cohort SQL

`cohort_sql/` contains the existing cohort-identification SQL for eICU and
MIMIC-IV, together with the eICU cohort definition. The queries describe
screening and ICU-stay linkage. The bundle contains source text and configuration
only, with no query outputs or patient-level files.
