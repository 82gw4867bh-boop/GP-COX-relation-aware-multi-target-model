"""Core structure-search decisions for the staged single-task GP--Cox model."""

import math
import operator
import random
import re
from collections import Counter
from functools import partial
from statistics import mean


def phase_a_toolbox(n_features, settings, branch):
    """Register the Phase A tree representation and evolutionary operators."""
    import numpy as np
    from deap import base, creator, gp, tools

    profile = settings["branches"][branch]
    height = profile["max_tree_height"]
    pset = gp.PrimitiveSetTyped("MAIN_X", [np.ndarray] * n_features, np.ndarray)

    def safe_div(a, b):
        return a / (b + 1e-9)

    def safe_log(x):
        return np.log(np.abs(x) + 1e-9)

    def safe_sqrt(x):
        return np.sqrt(np.abs(x) + 1e-9)

    def clip(x):
        return np.clip(x, -10, 10)

    for fn in (operator.add, operator.sub, operator.mul, safe_div):
        pset.addPrimitive(fn, [np.ndarray, np.ndarray], np.ndarray)
    for fn in (safe_log, safe_sqrt, clip):
        pset.addPrimitive(fn, [np.ndarray], np.ndarray)
    def constant(lo, hi):
        return np.array(random.uniform(lo, hi), dtype=float)

    pset.addEphemeralConstant("rand_x", partial(constant, *settings["constant_range"]), np.ndarray)
    pset.renameArguments(**{f"ARG{i}": f"x{i}" for i in range(n_features)})

    if not hasattr(creator, "ESWAPhaseAFitness"):
        creator.create("ESWAPhaseAFitness", base.Fitness, weights=(1.0,))
        creator.create("ESWAPhaseAIndividual", list, fitness=creator.ESWAPhaseAFitness)
    toolbox = base.Toolbox()
    toolbox.register("expression", gp.genHalfAndHalf, pset=pset, min_=1, max_=height)
    toolbox.register("tree", tools.initIterate, gp.PrimitiveTree, toolbox.expression)
    toolbox.register("individual", tools.initRepeat, creator.ESWAPhaseAIndividual,
                     toolbox.tree, profile["trees_per_individual"])
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)
    toolbox.register("select", tools.selTournament, tournsize=settings["tournament_size"])

    def mate(first, second):
        for slot in range(len(first)):
            if random.random() < settings["per_tree_crossover_probability"]:
                gp.cxOnePoint(first[slot], second[slot])
            if first[slot].height > height:
                first[slot] = toolbox.tree()
            if second[slot].height > height:
                second[slot] = toolbox.tree()
        return first, second

    def mutate(individual):
        if individual:
            slot = random.randrange(len(individual))
            gp.mutUniform(individual[slot], expr=toolbox.expression, pset=pset)
            if individual[slot].height > height:
                individual[slot] = toolbox.tree()
        return (individual,)

    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate)
    return toolbox, pset


def phase_a_fitness(individual, fold_c_indices, profile):
    """Score a tree group from the internal fold concordances of its Cox fit."""
    if not fold_c_indices or not all(math.isfinite(c) for c in fold_c_indices):
        return (0.0,)
    duplicate_count = 0
    for tree in individual:
        names = [getattr(node, "name", str(node)) for node in tree]
        counts = Counter(name for name in names if re.fullmatch(r"x\d+", name))
        duplicate_count += sum(count - 1 for count in counts.values())
    nodes = sum(len(tree) for tree in individual)
    return (
        mean(fold_c_indices)
        - profile["tree_size_penalty"] * nodes
        - profile["duplicate_terminal_penalty"] * duplicate_count,
    )


def select_phase_b_bases(candidates, settings):
    """Pick a time basis per feature from converged Cox partial likelihoods.

    Each record has feature, converged, train_loglik_improvement and priority.
    Lower priority values win when gains are within the likelihood tolerance.
    """
    grouped = {}
    for candidate in candidates:
        if candidate["converged"] and math.isfinite(candidate["train_loglik_improvement"]):
            grouped.setdefault(candidate["feature"], []).append(candidate)
    result = []
    for feature_candidates in grouped.values():
        ranked = sorted(feature_candidates, key=lambda row: (
            -row["train_loglik_improvement"], row["priority"]
        ))
        best = ranked[0]["train_loglik_improvement"]
        near = [row for row in ranked
                if abs(row["train_loglik_improvement"] - best) < settings["likelihood_tie_tolerance"]]
        if near:
            ranked = sorted(near, key=lambda row: (row["priority"], -row["train_loglik_improvement"]))
        result.extend(ranked[:settings["max_bases_per_feature"]])
    return result


def phase_c_rule_fitness(baseline_loglik, candidate_loglik, complexity, settings):
    """Rank supported indicators and AND rules by penalised likelihood gain."""
    if not all(math.isfinite(x) for x in (baseline_loglik, candidate_loglik)):
        return -math.inf
    return candidate_loglik - baseline_loglik - settings["complexity_penalty"] * complexity


def phase_c_design(encoded_columns, terms):
    """Build an indicator or the main effects and their logical AND interaction."""
    import numpy as np

    columns = {name: np.asarray(encoded_columns[name], dtype=float) for name in terms}
    if len(terms) == 2 and terms[0] != terms[1]:
        columns[tuple(terms)] = np.logical_and(
            columns[terms[0]] > 0, columns[terms[1]] > 0
        ).astype(float)
    elif len(terms) != 1:
        raise ValueError("An indicator uses one term and an AND rule uses two distinct terms.")
    return columns


def phase_c_crossover(first, second, make_and, random_legal_candidate, check_support):
    """Recombine discrete rules, reverting each invalid child to its own parent.

    The callbacks implement legal term pairing, sampling and recipient support.
    """
    left = first["main_effects"]
    right = second["main_effects"]
    if first["operator"] == second["operator"] == "AND":
        trials = make_and(left[0], right[1]), make_and(right[0], left[1])
    elif first["operator"] == "main" and second["operator"] == "AND":
        trials = make_and(left[0], random.choice(right)), second
    elif first["operator"] == "AND" and second["operator"] == "main":
        trials = first, make_and(right[0], random.choice(left))
    else:
        trials = random_legal_candidate() or first, second
    children = []
    for trial, parent in zip(trials, (first, second)):
        kept = check_support(trial) if trial is not None else None
        children.append(parent if kept is None else kept)
    return tuple(children)


def phase_c_mutation(candidate, terminals, make_main, make_and,
                     random_legal_candidate, check_support):
    """Try the Phase C terminal, indicator/AND and random replacement mutations."""
    terms = candidate["main_effects"]
    is_and = candidate["operator"] == "AND"
    for _ in range(40):
        move = random.choice(("replace_terminal", "main_to_and", "and_to_main",
                              "main_to_main", "random"))
        trial = None
        if move == "random":
            trial = random_legal_candidate()
        elif move == "and_to_main" and is_and:
            trial = make_main(random.choice(terms))
        elif move == "main_to_main" and not is_and:
            pool = [name for name in terminals if name not in terms]
            if pool:
                trial = make_main(random.choice(pool))
        elif (move == "replace_terminal" and is_and) or (move == "main_to_and" and not is_and):
            retained = random.choice(terms) if is_and else terms[0]
            partners = [name for name in terminals if name not in terms]
            random.shuffle(partners)
            for partner in partners[:20]:
                trial = make_and(retained, partner)
                kept = check_support(trial) if trial is not None else None
                if kept is not None:
                    return kept
            trial = None
        kept = check_support(trial) if trial is not None else None
        if kept is not None:
            return kept
    return dict(candidate)


def select_local_rule_count(scores_by_count, settings, protocol):
    """Apply one task's rule-count gate to prepared out-of-fold C-indices.

    Each count must use the same folds as count zero. The original no-transfer
    gate and the Stage 3 continuation gate have separate thresholds.
    """
    criterion = settings["local_count_criteria"][protocol]
    baseline = tuple(scores_by_count[0])
    if not baseline or not all(map(math.isfinite, baseline)):
        raise ValueError("Count zero must supply finite fold scores.")
    eligible = {}
    for count in settings["counts"]:
        if count == 0 or count not in scores_by_count:
            continue
        scores = tuple(scores_by_count[count])
        if len(scores) != len(baseline) or not all(map(math.isfinite, scores)):
            continue
        if mean(scores) - mean(baseline) > criterion["mean_gain_threshold"] and (
            sum(score > original for score, original in zip(scores, baseline))
            >= criterion["improving_folds_min"]
        ):
            eligible[count] = mean(scores)
    if not eligible:
        return 0
    best = max(eligible.values())
    return min(count for count, score in eligible.items()
               if best - score < settings["count_tie_tolerance"])


def phaseb_make_time_stats(T_train, settings):
    """Evaluate the training time statistics or a single Phase B basis."""
    import numpy as np

    t = np.asarray(T_train, dtype=float)
    t = np.clip(t[np.isfinite(t)], settings["minimum_time"], None)
    if len(t) == 0:
        t = np.asarray([settings["minimum_time"]], dtype=float)
    logt = np.log1p(t)
    mean_logt = float(np.mean(logt))
    sd_logt = float(np.std(logt, ddof=0))
    if not np.isfinite(sd_logt) or sd_logt < settings["scale_epsilon"]:
        sd_logt = 1.0
    q = float(np.nanquantile(t, float(settings["upper_time_quantile"])))
    if not np.isfinite(q) or q <= 0:
        q = float(np.nanmax(t)) if len(t) else settings["minimum_time"]
    tw = np.minimum(t, q)
    mean_tw = float(np.mean(tw))
    sd_tw = float(np.std(tw, ddof=0))
    if not np.isfinite(sd_tw) or sd_tw < settings["scale_epsilon"]:
        sd_tw = 1.0
    return {"mean_logt": mean_logt, "sd_logt": sd_logt, "t_winsor_q": q, "mean_t_winsor": mean_tw, "sd_t_winsor": sd_tw}


def phaseb_eval_time_basis(t, basis, time_stats, settings):
    """Evaluate the training time statistics or a single Phase B basis."""
    import numpy as np

    t = np.asarray(t, dtype=float)
    t = np.clip(t, settings["minimum_time"], None)
    logt = np.log1p(t)
    zlogt = (logt - float(time_stats["mean_logt"])) / float(time_stats["sd_logt"])
    tw = np.minimum(t, float(time_stats["t_winsor_q"]))
    t_scaled = (tw - float(time_stats["mean_t_winsor"])) / float(time_stats["sd_t_winsor"])
    if basis == "zlog":
        return zlogt
    if basis == "zlog2":
        return zlogt ** 2
    if basis == "zlog3":
        return zlogt ** 3
    if basis == "early3":
        return (t <= 3.0).astype(float)
    if basis == "early7":
        return (t <= 7.0).astype(float)
    if basis == "late7":
        return (t > 7.0).astype(float)
    if basis == "hinge_after3":
        z3 = (np.log1p(3.0) - float(time_stats["mean_logt"])) / float(time_stats["sd_logt"])
        return np.maximum(0.0, zlogt - z3)
    if basis == "hinge_after7":
        z7 = (np.log1p(7.0) - float(time_stats["mean_logt"])) / float(time_stats["sd_logt"])
        return np.maximum(0.0, zlogt - z7)
    if basis == "exp_decay3":
        return np.exp(-t / 3.0)
    if basis == "exp_decay7":
        return np.exp(-t / 7.0)
    if basis == "inv_decay3":
        return 1.0 / (1.0 + t / 3.0)
    if basis == "inv_decay7":
        return 1.0 / (1.0 + t / 7.0)
    if basis == "t_scaled":
        return t_scaled
    if basis == "t_scaled2":
        return t_scaled ** 2
    if basis == "t_scaled3":
        return t_scaled ** 3
    raise ValueError(f"Unknown Phase-B time basis: {basis}")
