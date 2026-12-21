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


def _relation_row(config, recipient, phase):
    matrices = config["matrices"]
    names = matrices["endpoint_order"]
    values = matrices["phase_" + phase][names.index(recipient)]
    return {name: w for name, w in zip(names, values) if name != recipient}


def phase_a_candidates(recipient, donor_pools, features_by_call, strategy, config):
    """Map prepared checkpoint pools to one recipient. Return records by recipient call.

    Boundary uses a matching donor call and one shared budget. Live-online
    rebuilds its short pool for each recipient call using all donor calls.
    """
    if strategy not in ("boundary", "live_online"):
        raise ValueError("Expected boundary or live_online.")
    boundary = strategy == "boundary"
    settings = config[strategy]
    limit = settings["phase_a_candidates_per_recipient"]
    pools = {call: [] for call in sorted(features_by_call)}
    for source, raw in _relation_row(config, recipient, "A").items():
        if raw < settings["phase_a_minimum_raw_weight"] or raw <= 0:
            continue
        weight = raw ** settings["phase_a_weight_power"]
        for row in donor_pools.get(source, ())[:settings["phase_a_candidates_per_donor"]]:
            calls = (row["checkpoint_call_index"],) if boundary else pools
            for call in calls:
                if call not in pools:
                    continue
                mapped = remap_expression(row["expression"], row["source_feature_names"],
                                          features_by_call[call])
                if not mapped:
                    continue
                pools[call].append(dict(row, source_endpoint=source, target_endpoint=recipient,
                                        recipient_checkpoint_call=call, mapped_expression=mapped,
                                        transfer_weight=weight))

    def priority(row):
        selected = (not row.get("selected_in_final_model"), not row.get("selected_by_fold"))
        rank = row.get("rank") or math.inf
        if boundary:
            return (-row["transfer_weight"], row["checkpoint_call_index"], *selected,
                    -(row.get("source_fitness_percentile") or 0), rank)
        return (-row["transfer_weight"], *selected, rank, row.get("normalized_expression", ""))

    key = "mapped_expression" if boundary else "expression"
    for call, rows in pools.items():
        unique = {}
        for row in sorted(rows, key=priority):
            unique.setdefault(re.sub(r"\s+", "", row[key]), row)
        pools[call] = list(unique.values())
    if not boundary:
        return {call: rows[:limit] for call, rows in pools.items()}

    # Assign each represented call a quota, then fill unused slots by global priority.
    quota = max(1, limit // max(1, sum(bool(rows) for rows in pools.values())))
    selected = {call: rows[:quota] for call, rows in pools.items()}
    slots = limit - sum(map(len, selected.values()))
    rest = [row for rows in pools.values() for row in rows[quota:]]
    for row in sorted(rest, key=priority)[:max(0, slots)]:
        selected[row["recipient_checkpoint_call"]].append(row)
    return selected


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
    """Draw uniformly from the current recipient call's mapped donor pool."""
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


def phase_c_shortlist(recipient, rules, strategy, config):
    """Rank an aggregated AND-rule pool before the recipient support check.

    Recurrence and quality refer to the full pool. Only external sources
    enter the maximum and mean relation weights for this recipient.
    """
    if strategy not in ("boundary", "live_online"):
        raise ValueError("Expected boundary or live_online.")
    settings = config[strategy]
    weights = {s: w ** settings["phase_c_weight_power"]
               for s, w in _relation_row(config, recipient, "C").items()}
    fields = ("max_source_fitness", "max_source_loglik_improvement",
              "total_source_support_events")
    bounds = {}
    for key in fields:
        values = [r[key] for r in rules if r.get(key) is not None and math.isfinite(r[key])]
        if values:
            bounds[key] = min(values), max(values)

    ranked = []
    for rule in rules:
        if rule.get("semantic_valid") is False:
            continue
        sources = [s for s in rule["source_endpoints"] if s in weights]
        powered = [weights[s] for s in sources]
        if not powered or max(powered) < settings["phase_c_minimum_powered_weight"]:
            continue
        terms = []
        for key, (lo, hi) in bounds.items():
            value = rule.get(key)
            if value is not None and math.isfinite(value):
                terms.append((value - lo) / (hi - lo) if hi > lo else 0.0)
        quality = sum(terms) / len(terms) if terms else 0.0
        count = rule.get("source_count") or len(set(rule["source_endpoints"]))
        score = phase_c_donor_score(powered, count, quality,
                                    config["phase_c_donor_score_coefficients"])
        ranked.append(dict(rule, source_endpoints=sources, source_count=count,
                           target_endpoint=recipient, transfer_weight=max(powered),
                           mean_transfer_weight=sum(powered) / len(powered), relation_score=score))

    def priority(row):
        metrics = [-row[k] if row.get(k) is not None and math.isfinite(row[k]) else math.inf
                   for k in fields]
        return (-row["relation_score"], -row["source_count"], *metrics, row["expr"])

    return sorted(ranked, key=priority)[:settings["phase_c_candidates_per_recipient"]]


def boundary_phase_c_seeds(feasible, supported_rules, config):
    """Select feasible recipient AND pairs for the initial Boundary population."""
    scores = {tuple(sorted(r["interaction_pair"])): r["relation_score"] for r in supported_rules}
    matched = []
    for candidate in feasible:
        pair = tuple(sorted(candidate.get("interaction_pair") or ()))
        if pair in scores:
            matched.append(dict(candidate, relation_score=scores[pair]))
    limit = round(config["phase_C"]["population"] * config["boundary"]["phase_c_seed_fraction"])
    return sorted(matched, key=lambda r: r["relation_score"], reverse=True)[:limit]
