"""Relation-weight shortlisting and recipient gates from equations (13)--(17)."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Structure:
    donor: str
    kind: str
    expression: str
    variables: tuple[str, ...]
    main_effects: tuple[str, ...] = ()
    interaction_pair: tuple[str, ...] = ()
    interaction: str = ""

    @property
    def key(self):
        return self.kind, self.expression

    @property
    def phase(self):
        return "A" if self.kind == "phaseA_gp" else "C"


@dataclass(frozen=True)
class Candidate:
    recipient: str
    structure: Structure
    relation_weight: float


@dataclass(frozen=True)
class FoldEvidence:
    candidate: Candidate
    reference: tuple[float, ...]
    augmented: tuple[float, ...]
    fit_succeeded: bool


def _valid_structure(structure):
    if not structure.expression:
        return False
    if structure.kind == "phaseA_gp":
        return True
    if structure.kind == "phaseC_main_effect":
        return (len(structure.variables) == 1
                and set(structure.variables) == set(structure.main_effects)
                and not structure.interaction)
    if structure.kind == "phaseC_and_rule":
        return (len(structure.variables) == len(set(structure.variables)) ==
                len(structure.interaction_pair) == 2
                and set(structure.variables) == set(structure.interaction_pair) ==
                set(structure.main_effects)
                and bool(structure.interaction))
    return False


def shortlist(recipient, donor_structures, recipient_inputs, retained_keys, matrices, settings):
    """Build the relation-weight shortlist for one recipient from frozen 2G structures.

    Supply donors in knowledge-pool order, including their within-donor order.
    The screening keeps the first occurrence of each distinct structure.
    """
    index = {name: i for i, name in enumerate(matrices["endpoint_order"])}
    recipient_index = index[recipient]
    inputs = set(recipient_inputs)
    seen = set(retained_keys)
    eligible = {"A": [], "C": []}
    for structure in donor_structures:
        if structure.donor == recipient or not _valid_structure(structure):
            continue
        weights = matrices["phase_A" if structure.phase == "A" else "phase_C"]
        weight = weights[recipient_index][index[structure.donor]]
        if weight < settings["minimum_relation_weight"]:
            continue
        if not set(structure.variables) <= inputs or structure.key in seen:
            continue
        seen.add(structure.key)
        eligible[structure.phase].append(Candidate(recipient, structure, weight))
    chosen = []
    for phase, limit in (("A", settings["phase_a_shortlist"]), ("C", settings["phase_c_shortlist"])):
        chosen.extend(sorted(eligible[phase], key=lambda row: row.relation_weight, reverse=True)[:limit])
    return sorted(chosen, key=lambda row: row.relation_weight, reverse=True)


def retain_transfers(evidence, settings):
    """Apply Phase A/C acceptance gates and the global cap to prepared fold scores.

    Supply evidence in recipient and shortlist order. Both score tuples must
    refer to the same ordered eICU folds. The model fitting stays with the caller.
    """
    accepted = []
    for item in evidence:
        if not item.fit_succeeded:
            continue
        if len(item.reference) != settings["folds"] or len(item.augmented) != settings["folds"]:
            raise ValueError("Each successful comparison must have scores for all paired folds.")
        if not all(map(isfinite, (*item.reference, *item.augmented))):
            raise ValueError("Successful fold scores must be finite.")
        gains = tuple(a - b for a, b in zip(item.augmented, item.reference))
        if item.candidate.structure.phase == "A":
            passes = (
                sum(gain > 0 for gain in gains) >= settings["phase_a_improving_folds_min"]
                and min(gains) >= settings["phase_a_worst_fold_gain_min"]
            )
        else:
            passes = all(gain > 0 for gain in gains)
        if passes:
            accepted.append((item.candidate, mean(item.augmented) - mean(item.reference)))
    return sorted(accepted, key=lambda item: item[1], reverse=True)[:settings["global_transfer_cap"]]
