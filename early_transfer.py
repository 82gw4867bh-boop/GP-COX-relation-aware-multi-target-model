"""Boundary migration and Live-online subtree crossover on in-memory trees."""

import math
import random
import re


def remap_expression(expression, donor_features, recipient_features):
    """Map ordered GP terminals by feature name before testing a transfer."""
    target = {name: i for i, name in enumerate(recipient_features)}

    def replace(match):
        name = donor_features[int(match[1])]
        return f"x{target[name]}"

    try:
        return re.sub(r"\bx(\d+)\b", replace, expression)
    except (IndexError, KeyError):
        return None


def boundary_migration(population, donor_records, checkpoint_call, toolbox,
                       parse_tree, max_height, elite_count, settings):
    """Test mapped donor placements at G and return the resumed population.

    Inputs are already constructed for the recipient and checkpoint call.
    The toolbox supplies the recipient's Phase A fitness function.
    """
    from deap import gp

    ranked = sorted(population, key=lambda item: item.fitness.values[0], reverse=True)
    if not ranked:
        return []
    records = sorted(
        (row for row in donor_records if row["checkpoint_call_index"] == checkpoint_call),
        key=lambda row: (
            bool(row.get("selected_in_final_model")),
            bool(row.get("selected_by_fold")),
            float(row.get("source_fitness_percentile") or 0),
            float(row.get("transfer_weight") or 0),
            row.get("source") == "checkpoint_hof",
        ),
        reverse=True,
    )[:settings["donors_per_call"]]
    pool_size = min(settings["recipient_pool_size"], len(ranked))
    ranks = [0] if pool_size == 1 else [
        round(i * (len(ranked) - 1) / (pool_size - 1)) for i in range(pool_size)
    ]
    placements = []
    seen = set()
    for row in records:
        expression = row["mapped_expression"]
        try:
            donor = parse_tree(expression)
            if donor.height > max_height:
                continue
            best = None
            for rank in ranks:
                original = ranked[rank]
                for slot, tree in enumerate(original):
                    if str(tree) == expression:
                        continue
                    trial = toolbox.clone(original)
                    trial[slot] = gp.PrimitiveTree(donor)
                    trial.fitness.values = toolbox.evaluate(trial)
                    score = float(trial.fitness.values[0])
                    if not math.isfinite(score):
                        continue
                    key = (score - float(original.fitness.values[0]), score, -rank)
                    if best is None or key > best[0]:
                        best = key, trial
        except (TypeError, ValueError, IndexError):
            continue
        if best is None:
            continue
        key, trial = best
        structure = tuple(map(str, trial))
        if structure in seen:
            continue
        seen.add(structure)
        if key[0] >= settings["placement_gain_min"]:
            trial.boundary_lineage_ids = (str(row["candidate_id"]),)
            placements.append((key[:2], float(row.get("source_fitness_percentile") or 0), trial))
    placements.sort(key=lambda item: (item[0], item[1]), reverse=True)
    admitted = [item[2] for item in placements[:settings["max_migrants"]]]
    elite_count = min(elite_count, len(ranked) - len(admitted))
    return ranked[:elite_count] + admitted + ranked[elite_count:len(ranked) - len(admitted)]


def boundary_parent_selection(population, selected, resumed_generation, settings):
    """Reserve a limited number of early parent slots for migrant lineages."""
    parents = list(selected)
    if resumed_generation < settings["migration_grace_generations"]:
        migrants = sorted(
            (ind for ind in population if getattr(ind, "boundary_lineage_ids", ())),
            key=lambda ind: ind.fitness.values[0],
            reverse=True,
        )
        for offset, migrant in enumerate(migrants[:min(len(parents), settings["migrant_parent_slots"])], 1):
            parents[-offset] = migrant
    return parents


def inherit_boundary_lineage(children, *parents):
    """Keep the migration lineage available after crossover or mutation."""
    lineage = tuple(sorted({label for parent in parents
                            for label in getattr(parent, "boundary_lineage_ids", ())}))
    if lineage:
        for child in children:
            child.boundary_lineage_ids = lineage
    return children


def live_online_crossover(offspring, donor_records, toolbox, parse_tree, max_height, settings):
    """Offer a mapped checkpoint donor to each offspring in a resumed generation."""
    from deap import gp

    for child in offspring:
        if not donor_records or random.random() >= settings["crossover_probability"]:
            continue
        row = random.choice(donor_records)
        original = toolbox.clone(child)
        try:
            slot = random.randrange(len(child))
            donor = parse_tree(row["mapped_expression"])
            if donor.height > max_height:
                continue
            prior = str(child[slot])
            for _ in range(settings["crossover_attempts"]):
                child[:] = toolbox.clone(original)
                gp.cxOnePoint(child[slot], gp.PrimitiveTree(donor))
                if str(child[slot]) != prior and all(tree.height <= max_height for tree in child):
                    if child.fitness.valid:
                        del child.fitness.values
                    break
            else:
                child[:] = original
        except (TypeError, ValueError, IndexError):
            child[:] = original
    return offspring


def phase_c_donor_score(powered_relations, source_count, quality, coefficients):
    """Calculate the shared early-transfer AND-rule ranking score.

    The caller supplies aggregated usable sources and their normalised quality.
    """
    strongest, average, recurrence, evidence = coefficients
    return (
        strongest * max(powered_relations)
        + average * sum(powered_relations) / len(powered_relations)
        + recurrence * min(1.0, source_count / 3.0)
        + evidence * quality
    )
