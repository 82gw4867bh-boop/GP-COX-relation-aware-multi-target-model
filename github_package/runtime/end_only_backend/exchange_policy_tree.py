from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

import frozen_endpoint_evaluator as frozen_eval


ID_COLUMNS = {"subject_id", "hadm_id", "stay_id"}
TIME_COLUMN = "time"
EVENT_COLUMN = "event"
FORBIDDEN_FILE_MARKERS = ("mimic", "external")
PRIMITIVE_NAMES = {"add", "sub", "mul", "safe_div", "safe_log", "safe_sqrt", "clip"}


@dataclass
class Candidate:
    candidate_id: str
    source_endpoint: str
    target_endpoint: str
    candidate_type: str
    expression_or_rule: str
    used_variables: list[str]
    relation_weight: float
    input_scope: str
    raw: dict[str, Any]


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_config(path: Path) -> dict[str, Any]:
    cfg = read_json(path, {})
    for name in ("phaseA_top_k", "phaseC_top_k", "positive_folds_min", "max_total_accepted_transfers"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    root = Path(cfg.get("branch_root", path.resolve().parent)).resolve()
    output_root_value = cfg.get("run_output_root", cfg.get("output_root", "."))
    output_root = Path(output_root_value)
    if not output_root.is_absolute():
        output_root = (root / output_root).resolve()
    cfg["_branch_root"] = str(root)
    cfg["_output_root"] = str(output_root)
    cfg["_knowledge_root"] = str((root / cfg["knowledge_root"]).resolve())
    cfg["_eligible_predictor_manifest"] = str((root / "eligible_predictor_manifest.json").resolve())
    for endpoint in cfg["endpoints"]:
        endpoint["train_file_resolved"] = str((root / endpoint["train_file"]).resolve())
        endpoint["mimic_file_resolved"] = endpoint["train_file_resolved"].replace("_eicu.xlsx", "_mimic.xlsx")
    return cfg


def endpoint_names(cfg: dict[str, Any]) -> list[str]:
    return [e["name"] for e in cfg["endpoints"]]


def relation_lookup(cfg: dict[str, Any], source: str, target: str) -> float:
    names = endpoint_names(cfg)
    return float(cfg["relation_matrix"][names.index(target)][names.index(source)])


def extract_variables(expr: str, eligible: set[str]) -> list[str]:
    text = str(expr or "")
    found: list[str] = []
    for name in sorted(eligible, key=len, reverse=True):
        pattern = re.compile(r"(?<![A-Za-z0-9_.])" + re.escape(name) + r"(?![A-Za-z0-9_.])")
        if pattern.search(text):
            found.append(name)
    return sorted(set(found))


def split_args(text: str) -> list[str]:
    out: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    out.append(text[start:].strip())
    return out


def eval_gp_expr(expr: str, df: pd.DataFrame) -> pd.Series:
    text = str(expr).strip()
    if text in df.columns:
        return pd.to_numeric(df[text], errors="coerce").fillna(0.0)
    try:
        return pd.Series(float(text), index=df.index)
    except Exception:
        pass
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", text)
    if not match:
        raise ValueError(f"unsupported GP expression: {expr}")
    name, arg_text = match.group(1), match.group(2)
    args = [eval_gp_expr(x, df) for x in split_args(arg_text)]
    if name == "add":
        return args[0] + args[1]
    if name == "sub":
        return args[0] - args[1]
    if name == "mul":
        return args[0] * args[1]
    if name == "safe_div":
        denom = args[1].replace(0, np.nan)
        return (args[0] / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if name == "safe_log":
        return np.log1p(np.abs(args[0]))
    if name == "safe_sqrt":
        return np.sqrt(np.abs(args[0]))
    if name == "clip":
        return args[0].clip(-10.0, 10.0)
    raise ValueError(f"unsupported GP primitive: {name}")


def eval_phasec_rule(expr: str, used_variables: list[str], df: pd.DataFrame) -> pd.Series:
    text = str(expr or "")
    if text.startswith("AND("):
        cols = split_args(text[4:-1])
        vals = [(pd.to_numeric(df[c], errors="coerce").fillna(0) > 0).astype(int) for c in cols]
        out = vals[0]
        for val in vals[1:]:
            out = out & val
        return out.astype(float)
    if used_variables:
        return pd.to_numeric(df[used_variables[0]], errors="coerce").fillna(0.0)
    raise ValueError(f"unsupported PhaseC rule: {expr}")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        if isinstance(value, str) and value.strip().startswith("{"):
            return default
        x = float(value)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def load_eligible_manifest(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = read_json(Path(cfg["_eligible_predictor_manifest"]), [])
    manifest: dict[str, dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("variable_name"):
            manifest[str(row["variable_name"])] = row
    return manifest


def allowed_manifest_variables(manifest: dict[str, dict[str, Any]]) -> set[str]:
    required = ["available_eicu", "available_mimic", "early_icu_available", "harmonized", "leakage_free"]
    return {
        name
        for name, row in manifest.items()
        if all(bool(row.get(key, False)) for key in required)
    }


def load_knowledge(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    root = Path(cfg["_knowledge_root"])
    cache = read_json(root / "single_endpoint_knowledge_cache.json", {})
    audit = {
        "source_notebook": cache.get("generated_by"),
        "source_parameter_profile": cache.get("profile_name"),
        "source_endpoint_count": len(cfg["endpoints"]),
        "knowledge_root": str(root),
        "external_used_for_selection": bool(cache.get("external_used_for_selection", False)),
    }
    if audit["source_notebook"] != cfg["source_notebook"]:
        raise RuntimeError(f"Unexpected source notebook: {audit['source_notebook']}")
    if audit["source_parameter_profile"] != cfg["source_parameter_profile"]:
        raise RuntimeError(f"Unexpected source profile: {audit['source_parameter_profile']}")

    knowledge: dict[str, dict[str, Any]] = {}
    for ep in cfg["endpoints"]:
        ep_dir = root / ep["folder"]
        payload = read_json(ep_dir / "single_endpoint_knowledge.json", {})
        if payload.get("generated_by") != cfg["source_notebook"]:
            raise RuntimeError(f"{ep['name']} generated_by mismatch")
        if payload.get("profile_name") != cfg["source_parameter_profile"]:
            raise RuntimeError(f"{ep['name']} profile mismatch")
        knowledge[ep["name"]] = payload

    out = Path(cfg["_output_root"]) / "knowledge_library"
    out.mkdir(exist_ok=True)
    write_json(out / "knowledge_source_audit.json", audit)
    write_json(out / "loaded_endpoint_manifest.json", {
        "endpoints": endpoint_names(cfg),
        "folders": {e["name"]: e["folder"] for e in cfg["endpoints"]},
    })
    return knowledge


def phasea_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    phasea = payload.get("phaseA", {})
    return list(phasea.get("final_gp_expressions") or phasea.get("phaseA_top_tree_candidates") or [])


def phasec_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    phasec = payload.get("phaseC", {})
    rows = list(phasec.get("phaseC_selected_candidates") or phasec.get("phasec_final_selected_candidates") or [])
    return [r for r in rows if str(r.get("type", "")).lower() in {"and_rule", "main"}]


def phasec_candidate_type(record: dict[str, Any]) -> str:
    if str(record.get("type", "")).lower() == "and_rule":
        return "phaseC_and_rule"
    return "phaseC_main_effect"


def candidate_input_scope(used: list[str], target_gp_vars: set[str], eligible: set[str], manifest: dict[str, dict[str, Any]]) -> tuple[str, str]:
    missing = [x for x in used if x not in manifest]
    if missing:
        return "rejected", "not_in_eligible_predictor_manifest:" + ",".join(missing)
    failed = [
        x
        for x in used
        if x not in eligible
        or not bool(manifest[x].get("early_icu_available", False))
        or not bool(manifest[x].get("harmonized", False))
        or not bool(manifest[x].get("leakage_free", False))
    ]
    if failed:
        return "rejected", "manifest_safety_gate_failed:" + ",".join(failed)
    unavailable = [x for x in used if not bool(manifest[x].get("available_eicu", False)) or not bool(manifest[x].get("available_mimic", False))]
    if unavailable:
        return "rejected", "manifest_availability_gate_failed:" + ",".join(unavailable)
    missing = [x for x in used if x not in eligible]
    if missing:
        return "rejected", "unavailable_or_nonharmonized:" + ",".join(missing)
    if all(x in target_gp_vars for x in used):
        return "strict_target_gp_input", ""
    return "eligible_predictor_pool", ""


def build_candidates(cfg: dict[str, Any], knowledge: dict[str, dict[str, Any]]) -> list[Candidate]:
    manifest = load_eligible_manifest(cfg)
    manifest_allowed = allowed_manifest_variables(manifest)
    data_pools = {}
    for ep in cfg["endpoints"]:
        columns = set(map(str, pd.read_excel(ep["train_file_resolved"], nrows=0).columns))
        data_pools[ep["name"]] = manifest_allowed & columns
    target_gp = {
        name: set(map(str, payload.get("gp_input_vars") or payload.get("phaseA_gp_input_vars") or []))
        for name, payload in knowledge.items()
    }
    candidates: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    seen_by_target: dict[str, set[str]] = {}
    for target, payload in knowledge.items():
        existing = {
            "phaseA_gp:" + str(row.get("expression", ""))
            for row in phasea_records(payload)
            if row.get("expression")
        }
        existing.update(
            phasec_candidate_type(row)
            + ":"
            + str(row.get("expr") or row.get("name") or "")
            for row in phasec_records(payload)
        )
        seen_by_target[target] = existing

    for source, payload in knowledge.items():
        source_pool = data_pools[source]
        for target in knowledge:
            if target == source:
                continue
            relation = relation_lookup(cfg, source, target)
            if relation < float(cfg["min_relation_weight"]):
                continue
            for i, rec in enumerate(phasea_records(payload)):
                expr = str(rec.get("expression", ""))
                used = extract_variables(expr, data_pools[target] | source_pool)
                scope, reason = candidate_input_scope(used, target_gp[target], data_pools[target], manifest)
                if reason:
                    rejected.append({"source_endpoint": source, "target_endpoint": target, "candidate_type": "phaseA_gp", "expression_or_rule": expr, "reason": reason})
                    continue
                key = "phaseA_gp:" + expr
                if key in seen_by_target[target]:
                    rejected.append({"source_endpoint": source, "target_endpoint": target, "candidate_type": "phaseA_gp", "expression_or_rule": expr, "reason": "duplicate_of_target_2G_structure"})
                    continue
                seen_by_target[target].add(key)
                candidates.append(Candidate(
                    candidate_id=f"{source}__to__{target}__phaseA__{i}",
                    source_endpoint=source,
                    target_endpoint=target,
                    candidate_type="phaseA_gp",
                    expression_or_rule=expr,
                    used_variables=used,
                    relation_weight=relation,
                    input_scope=scope,
                    raw=rec,
                ))
            if cfg["phaseC_top_k"] == 0:
                continue
            for i, rec in enumerate(phasec_records(payload)):
                expr = str(rec.get("expr") or rec.get("name") or "")
                used = [str(x) for x in (rec.get("leaf_terms") or rec.get("main_effects") or [])]
                candidate_type = phasec_candidate_type(rec)
                main_effects = set(rec.get("main_effects") or [])
                if candidate_type == "phaseC_and_rule":
                    pair = rec.get("interaction_pair") or []
                    valid_rule = (
                        isinstance(pair, list)
                        and len(used) == len(set(used)) == len(pair) == 2
                        and set(used) == set(pair) == main_effects
                        and bool(rec.get("interaction"))
                    )
                else:
                    valid_rule = len(used) == 1 and set(used) == main_effects and not rec.get("interaction")
                if not valid_rule:
                    rejected.append({"source_endpoint": source, "target_endpoint": target, "candidate_type": candidate_type, "expression_or_rule": expr, "reason": "invalid_phaseC_rule_structure"})
                    continue
                scope, reason = candidate_input_scope(used, target_gp[target], data_pools[target], manifest)
                if reason:
                    rejected.append({"source_endpoint": source, "target_endpoint": target, "candidate_type": candidate_type, "expression_or_rule": expr, "reason": reason})
                    continue
                key = candidate_type + ":" + expr
                if key in seen_by_target[target]:
                    rejected.append({"source_endpoint": source, "target_endpoint": target, "candidate_type": candidate_type, "expression_or_rule": expr, "reason": "duplicate_of_target_2G_structure"})
                    continue
                seen_by_target[target].add(key)
                candidates.append(Candidate(
                    candidate_id=f"{source}__to__{target}__{candidate_type}__{i}",
                    source_endpoint=source,
                    target_endpoint=target,
                    candidate_type=candidate_type,
                    expression_or_rule=expr,
                    used_variables=used,
                    relation_weight=relation,
                    input_scope=scope,
                    raw=rec,
                ))

    out = Path(cfg["_output_root"]) / "candidate_pool"
    out.mkdir(exist_ok=True)
    write_json(out / "candidate_pool.json", [asdict(c) for c in candidates])
    stats = {
        "total_candidates": len(candidates),
        "number_of_phaseA_candidates": sum(c.candidate_type == "phaseA_gp" for c in candidates),
        "number_of_phaseC_and_rule_candidates": sum(c.candidate_type == "phaseC_and_rule" for c in candidates),
        "number_of_phaseC_main_effect_candidates": sum(c.candidate_type == "phaseC_main_effect" for c in candidates),
        "number_of_strict_target_gp_input_candidates": sum(c.input_scope == "strict_target_gp_input" for c in candidates),
        "number_of_eligible_predictor_pool_candidates": sum(c.input_scope == "eligible_predictor_pool" for c in candidates),
        "phaseA_candidates": sum(c.candidate_type == "phaseA_gp" for c in candidates),
        "phaseC_and_rule_candidates": sum(c.candidate_type == "phaseC_and_rule" for c in candidates),
        "phaseC_main_effect_candidates": sum(c.candidate_type == "phaseC_main_effect" for c in candidates),
        "strict_target_gp_input_candidates": sum(c.input_scope == "strict_target_gp_input" for c in candidates),
        "eligible_predictor_pool_candidates": sum(c.input_scope == "eligible_predictor_pool" for c in candidates),
        "rejection_reasons": rejected,
    }
    write_json(out / "candidate_statistics.json", stats)
    return candidates


def make_feature(df: pd.DataFrame, cand: Candidate) -> pd.Series:
    if cand.candidate_type == "phaseA_gp":
        return eval_gp_expr(cand.expression_or_rule, df)
    return eval_phasec_rule(cand.expression_or_rule, cand.used_variables, df)


def add_baseline_features(df: pd.DataFrame, payload: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    work = df.copy()
    features = [str(x) for x in (payload.get("gp_input_vars") or payload.get("phaseA_gp_input_vars") or []) if str(x) in work.columns]
    for i, rec in enumerate(phasea_records(payload)):
        expr = str(rec.get("expression", ""))
        col = f"BASE_PHASEA_{i}"
        try:
            work[col] = eval_gp_expr(expr, work)
            features.append(col)
        except Exception:
            continue
    for i, rec in enumerate(phasec_records(payload)):
        expr = str(rec.get("expr") or rec.get("name") or "")
        used = [str(x) for x in (rec.get("leaf_terms") or rec.get("main_effects") or [])]
        if all(x in work.columns for x in used):
            col = f"BASE_PHASEC_{i}"
            try:
                work[col] = eval_phasec_rule(expr, used, work)
                features.append(col)
            except Exception:
                continue
    return work, list(dict.fromkeys(features))


def clean_model_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    cols = [TIME_COLUMN, EVENT_COLUMN] + [c for c in features if c in df.columns]
    out = df[cols].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in cols:
        if col not in {TIME_COLUMN, EVENT_COLUMN}:
            med = out[col].median()
            out[col] = out[col].fillna(0.0 if pd.isna(med) else med)
    out = out.dropna(subset=[TIME_COLUMN, EVENT_COLUMN])
    keep_features = []
    for col in features:
        if col in out.columns and out[col].nunique(dropna=True) > 1:
            keep_features.append(col)
    return out[[TIME_COLUMN, EVENT_COLUMN] + keep_features]


def cox_cv_cindex(df: pd.DataFrame, features: list[str], folds: int, seed: int) -> tuple[float, list[float], str, int]:
    frame = clean_model_frame(df, features)
    if len(frame) < 40 or frame[EVENT_COLUMN].nunique() < 2:
        return 0.5, [0.5] * folds, "insufficient_data", folds
    y = frame[EVENT_COLUMN].astype(int)
    n_splits = min(folds, int(y.value_counts().min())) if int(y.value_counts().min()) >= 2 else 2
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: list[float] = []
    failure_count = 0
    for train_idx, test_idx in skf.split(frame, y):
        train = frame.iloc[train_idx].copy()
        test = frame.iloc[test_idx].copy()
        try:
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(train, duration_col=TIME_COLUMN, event_col=EVENT_COLUMN, show_progress=False)
            risk = cph.predict_partial_hazard(test)
            score = concordance_index(test[TIME_COLUMN], -risk, test[EVENT_COLUMN])
            scores.append(float(score))
        except Exception:
            failure_count += 1
            scores.append(0.5)
    while len(scores) < folds:
        scores.append(float(np.mean(scores)) if scores else 0.5)
    status = "cox_failed" if failure_count else "ok"
    return float(np.mean(scores)), scores[:folds], status, failure_count


def prepare_target_frames(cfg: dict[str, Any], knowledge: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    frames: dict[str, dict[str, Any]] = {}
    for ep in cfg["endpoints"]:
        path = Path(ep["train_file_resolved"])
        if any(marker in str(path).lower() for marker in FORBIDDEN_FILE_MARKERS):
            raise RuntimeError(f"Forbidden external/MIMIC path touched: {path}")
        df = pd.read_excel(path)
        cv_states = frozen_eval.prepare_frozen_cv_states(
            df,
            knowledge[ep["name"]],
            folds=int(cfg["smoke"]["cv_folds"]),
            seed=int(cfg["smoke"]["random_seed"]),
        )
        mean_base, fold_base, status, failure_count = frozen_eval.cross_validated_prepared_states(
            cv_states
        )
        frames[ep["name"]] = {
            "df": df,
            "knowledge": knowledge[ep["name"]],
            "base_features": [
                *list(knowledge[ep["name"]].get("main_effect_vars", []) or []),
                *[f"gp{i + 1}" for i, _ in enumerate(phasea_records(knowledge[ep["name"]]))],
            ],
            "baseline_mean_cindex": mean_base,
            "baseline_fold_cindex": fold_base,
            "baseline_status": status,
            "baseline_cox_failure_count": failure_count,
            "cv_states": cv_states,
            "candidate_evaluation_cache": {},
        }
    return frames


def cox_external_cindex(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> tuple[float | None, str]:
    train = clean_model_frame(train_df, features)
    kept = [c for c in train.columns if c not in {TIME_COLUMN, EVENT_COLUMN}]
    if len(train) < 40 or train[EVENT_COLUMN].nunique() < 2 or not kept:
        return None, "insufficient_train_data"
    test = test_df[[TIME_COLUMN, EVENT_COLUMN] + [c for c in kept if c in test_df.columns]].copy()
    for col in [TIME_COLUMN, EVENT_COLUMN] + kept:
        if col not in test.columns:
            test[col] = np.nan
        test[col] = pd.to_numeric(test[col], errors="coerce")
    for col in kept:
        med = train[col].median()
        fill = 0.0 if pd.isna(med) else med
        test[col] = test[col].replace([np.inf, -np.inf], np.nan).fillna(fill)
    test = test.dropna(subset=[TIME_COLUMN, EVENT_COLUMN])
    if len(test) < 10 or test[EVENT_COLUMN].nunique() < 2:
        return None, "insufficient_test_data"
    try:
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(train[[TIME_COLUMN, EVENT_COLUMN] + kept], duration_col=TIME_COLUMN, event_col=EVENT_COLUMN, show_progress=False)
        risk = cph.predict_partial_hazard(test[[TIME_COLUMN, EVENT_COLUMN] + kept])
        return float(concordance_index(test[TIME_COLUMN], -risk, test[EVENT_COLUMN])), "ok"
    except Exception as exc:
        return None, f"cox_failed:{exc}"


def cox_failure_handling_self_check() -> dict[str, Any]:
    n = 80
    df = pd.DataFrame({
        TIME_COLUMN: np.arange(1, n + 1, dtype=float),
        EVENT_COLUMN: [0, 1] * (n // 2),
        "bad_feature": np.linspace(0.0, 1.0, n),
    })
    original_fit = CoxPHFitter.fit

    def forced_failure(self, *args, **kwargs):
        raise RuntimeError("forced_cox_failure_self_check")

    CoxPHFitter.fit = forced_failure
    try:
        mean, folds, status, failure_count = cox_cv_cindex(df, ["bad_feature"], 4, 20260708)
    finally:
        CoxPHFitter.fit = original_fit
    return {
        "status": status,
        "failure_count": failure_count,
        "mean_cindex": mean,
        "fold_cindex": folds,
        "passed": status == "cox_failed" and failure_count > 0,
    }


def apply_transfer_features(df: pd.DataFrame, accepted: list[Candidate]) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]]]:
    out = df.copy()
    cols: list[str] = []
    records: list[dict[str, Any]] = []
    for cand in accepted:
        col = "FINAL_TRANSFER_" + re.sub(r"[^A-Za-z0-9_]+", "_", cand.candidate_id)[:110]
        out[col] = make_feature(out, cand)
        cols.append(col)
        records.append({
            "candidate_id": cand.candidate_id,
            "source_endpoint": cand.source_endpoint,
            "target_endpoint": cand.target_endpoint,
            "candidate_type": cand.candidate_type,
            "expression_or_rule": cand.expression_or_rule,
            "used_variables": cand.used_variables,
            "input_scope": cand.input_scope,
        })
    return out, cols, records


def reference_metric(payload: dict[str, Any], key: str) -> float | None:
    cache_keys = {
        "ordinary_cox": ["reference_top10_external_cindex"],
        "single_gp": ["ABC_external_cindex", "external_abc_cindex", "external_ABC_timevarying_cindex"],
    }
    for candidate_key in cache_keys[key]:
        if candidate_key in payload:
            return safe_float(payload.get(candidate_key), None)
    cache_summary = payload.get("summary", {})
    if isinstance(cache_summary, dict):
        for candidate_key in cache_keys[key]:
            if candidate_key in cache_summary:
                return safe_float(cache_summary.get(candidate_key), None)
    return None


def run_external_validation(
    cfg: dict[str, Any],
    knowledge: dict[str, dict[str, Any]],
    candidates: list[Candidate],
    transfer_plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    branch_root = Path(cfg["_output_root"])
    candidate_by_id = {c.candidate_id: c for c in candidates}
    accepted_by_target: dict[str, list[Candidate]] = {name: [] for name in endpoint_names(cfg)}
    for item in transfer_plan.get("accepted_transfers", []):
        cand = candidate_by_id.get(str(item.get("candidate_id")))
        if cand is not None:
            accepted_by_target[cand.target_endpoint].append(cand)

    rows: list[dict[str, Any]] = []
    zero_exchange_audit = []
    for ep in cfg["endpoints"]:
        endpoint = ep["name"]
        train_path = Path(ep["train_file_resolved"])
        mimic_path = Path(ep["mimic_file_resolved"])
        train_df = pd.read_excel(train_path)
        mimic_df = pd.read_excel(mimic_path)
        accepted = accepted_by_target[endpoint]
        extra_gp = [
            candidate.expression_or_rule
            for candidate in accepted
            if candidate.candidate_type == "phaseA_gp"
        ]
        extra_phasec = [
            dict(candidate.raw)
            for candidate in accepted
            if candidate.candidate_type in {"phaseC_and_rule", "phaseC_main_effect"}
        ]
        zero_result = frozen_eval.evaluate_frozen_endpoint(
            train_df, mimic_df, knowledge[endpoint]
        )
        source_2g = reference_metric(knowledge[endpoint], "single_gp")
        zero_delta = None if source_2g is None else float(zero_result["external_cindex"] - source_2g)
        zero_exchange_audit.append({
            "endpoint": endpoint,
            "reconstructed_zero_exchange_cindex": zero_result["external_cindex"],
            "stored_2G_cindex": source_2g,
            "delta": zero_delta,
            "equal_within_1e_12": zero_delta is not None and abs(zero_delta) <= 1e-12,
            "evaluation_backend": "original_single_target_staged_model",
        })
        final_result = frozen_eval.evaluate_frozen_endpoint(
            train_df,
            mimic_df,
            knowledge[endpoint],
            extra_gp_expressions=extra_gp,
            extra_phasec_candidates=extra_phasec,
        )
        external_cindex = float(final_result["external_cindex"])
        external_status = "ok"
        transfer_records = [
            {
                "candidate_id": candidate.candidate_id,
                "source_endpoint": candidate.source_endpoint,
                "target_endpoint": candidate.target_endpoint,
                "candidate_type": candidate.candidate_type,
                "expression_or_rule": candidate.expression_or_rule,
                "used_variables": candidate.used_variables,
                "input_scope": candidate.input_scope,
            }
            for candidate in accepted
        ]
        ordinary = reference_metric(knowledge[endpoint], "ordinary_cox")
        single = reference_metric(knowledge[endpoint], "single_gp")
        rows.append({
            "endpoint": endpoint,
            "ordinary_cox_external_cindex": ordinary,
            "single_target_gpcox_external_cindex": single,
            "multitarget_exchange_gp_external_cindex": external_cindex,
            "external_validation_status": external_status,
            "delta_vs_ordinary_cox": None if external_cindex is None or ordinary is None else external_cindex - ordinary,
            "delta_vs_single_target_gpcox": None if external_cindex is None or single is None else external_cindex - single,
            "number_of_accepted_phaseA_gp_transfers": sum(c.candidate_type == "phaseA_gp" for c in accepted),
            "number_of_accepted_phaseC_AND_rule_transfers": sum(c.candidate_type == "phaseC_and_rule" for c in accepted),
            "number_of_accepted_phaseC_main_effect_transfers": sum(c.candidate_type == "phaseC_main_effect" for c in accepted),
            "final_transferred_objects": json.dumps(transfer_records, ensure_ascii=False),
            "ranking_method": transfer_plan["ranking_method"],
            "evaluation_backend": "original_single_target_staged_model",
            "final_model": final_result.get("final_model"),
            "zero_exchange_reconstructed_cindex": zero_result["external_cindex"],
            "zero_exchange_delta_vs_stored_2G": zero_delta,
        })

    label = "4endpoint"
    df = pd.DataFrame(rows)
    df.to_csv(branch_root / f"external_validation_{label}.csv", index=False, encoding="utf-8-sig")
    df.to_excel(branch_root / f"external_validation_{label}.xlsx", index=False)
    audit = {
        "mimic_used_only_after_transfer_selection": True,
        "mimic_not_used_during_candidate_ranking": True,
        "mimic_not_used_during_internal_cv_selection": True,
        "external_validation_rows": len(rows),
        "external_validation_files": [str(branch_root / f"external_validation_{label}.csv"), str(branch_root / f"external_validation_{label}.xlsx")],
        "evaluation_backend": "original_single_target_staged_model",
        "zero_exchange_equivalence_audit": zero_exchange_audit,
        "zero_exchange_equivalence_all_endpoints_passed": all(
            row["equal_within_1e_12"] for row in zero_exchange_audit
        ),
    }
    if not audit["zero_exchange_equivalence_all_endpoints_passed"]:
        raise RuntimeError(
            "The exact frozen-2G evaluator failed zero-exchange equivalence"
        )
    write_json(branch_root / "audit" / "external_validation_audit.json", audit)
    return rows, audit


def evaluate_final_plan_internal(
    cfg: dict[str, Any],
    target_frames: dict[str, dict[str, Any]],
    candidates: list[Candidate],
    transfer_plan: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    accepted_by_target: dict[str, list[Candidate]] = {
        name: [] for name in endpoint_names(cfg)
    }
    for item in transfer_plan.get("accepted_transfers", []):
        candidate = candidate_by_id.get(str(item.get("candidate_id")))
        if candidate is not None:
            accepted_by_target[candidate.target_endpoint].append(candidate)
    output: dict[str, dict[str, Any]] = {}
    for name, target_frame in target_frames.items():
        accepted = accepted_by_target[name]
        mean, fold_scores, status, failures = frozen_eval.cross_validated_prepared_states(
            target_frame["cv_states"],
            extra_gp_expressions=[
                candidate.expression_or_rule
                for candidate in accepted
                if candidate.candidate_type == "phaseA_gp"
            ],
            extra_phasec_candidates=[
                dict(candidate.raw)
                for candidate in accepted
                if candidate.candidate_type in {"phaseC_and_rule", "phaseC_main_effect"}
            ],
        )
        output[name] = {
            "mean_cindex": mean,
            "fold_cindex": fold_scores,
            "status": status,
            "cox_failure_count": failures,
            "accepted_transfer_n": len(accepted),
            "evaluation_backend": "original_single_target_staged_model",
        }
    return output


def apply_current_acceptance(result: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    output = dict(result)
    status = str(output.get("status", "cox_failed"))
    fold_deltas = [float(value) for value in output.get("fold_deltas", [])]
    is_phase_c_rule = output.get("candidate_type") in {"phaseC_main_effect", "phaseC_and_rule"}
    accepted = status == "ok" and bool(fold_deltas)
    if accepted:
        if is_phase_c_rule:
            accepted = all(value > 0.0 for value in fold_deltas)
        else:
            accepted = (
                sum(value > 0 for value in fold_deltas) >= cfg["positive_folds_min"]
                and min(fold_deltas) >= float(cfg["worst_fold_drop_min"])
            )
    output["accepted"] = accepted
    output["reason"] = (
        "accepted"
        if accepted
        else ("cox_failed" if status == "cox_failed" else "acceptance_threshold_not_met")
    )
    output["fitness_penalty_applied"] = status == "cox_failed"
    return output


def evaluate_candidate(target_frame: dict[str, Any], cand: Candidate, cfg: dict[str, Any]) -> dict[str, Any]:
    cache = target_frame.setdefault("candidate_evaluation_cache", {})
    if cand.candidate_id in cache:
        return dict(cache[cand.candidate_id])
    shared_cache_path = Path(cfg["_branch_root"]) / "frozen_2g_exact_cv_cache.json"
    shared_cache = read_json(shared_cache_path, {}) or {}
    shared_key_payload = {
        "evaluator_version": "single_target_staged_v2_acceptance_recomputed",
        "candidate_id": cand.candidate_id,
        "candidate_type": cand.candidate_type,
        "expression_or_rule": cand.expression_or_rule,
        "target_endpoint": cand.target_endpoint,
        "source_result_json": target_frame["knowledge"].get("source_result_json"),
        "folds": int(cfg["smoke"]["cv_folds"]),
        "seed": int(cfg["smoke"]["random_seed"]),
    }
    shared_key = hashlib.sha256(
        json.dumps(shared_key_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if shared_key in shared_cache:
        result = apply_current_acceptance(dict(shared_cache[shared_key]), cfg)
        result["loaded_from_shared_exact_cv_cache"] = True
        cache[cand.candidate_id] = dict(result)
        return result
    try:
        extra_gp = [cand.expression_or_rule] if cand.candidate_type == "phaseA_gp" else []
        extra_phasec = [dict(cand.raw)] if cand.candidate_type in {
            "phaseC_and_rule", "phaseC_main_effect"
        } else []
        mean, folds, status, failure_count = frozen_eval.cross_validated_prepared_states(
            target_frame["cv_states"],
            extra_gp_expressions=extra_gp,
            extra_phasec_candidates=extra_phasec,
        )
    except Exception as exc:
        result = {
            "candidate_id": cand.candidate_id,
            "target_endpoint": cand.target_endpoint,
            "accepted": False,
            "reason": f"cox_or_feature_failed:{exc}",
            "status": "cox_failed",
            "fitness_penalty_applied": True,
            "cox_failure_count": int(cfg["smoke"]["cv_folds"]),
            "delta": 0.0,
            "fold_deltas": [],
        }
        cache[cand.candidate_id] = dict(result)
        shared_cache[shared_key] = dict(result)
        write_json(shared_cache_path, shared_cache)
        return result
    base_folds = target_frame["baseline_fold_cindex"]
    fold_deltas = [float(a - b) for a, b in zip(folds, base_folds)]
    delta = float(mean - target_frame["baseline_mean_cindex"])
    result = {
        "candidate_id": cand.candidate_id,
        "source_endpoint": cand.source_endpoint,
        "target_endpoint": cand.target_endpoint,
        "candidate_type": cand.candidate_type,
        "expression_or_rule": cand.expression_or_rule,
        "input_scope": cand.input_scope,
        "status": status,
        "cox_failure_count": failure_count,
        "baseline_mean_cindex": target_frame["baseline_mean_cindex"],
        "candidate_mean_cindex": mean,
        "delta": delta,
        "fold_deltas": fold_deltas,
        "used_variables": cand.used_variables,
        "evaluation_backend": "original_single_target_staged_model",
    }
    result = apply_current_acceptance(result, cfg)
    cache[cand.candidate_id] = dict(result)
    shared_cache[shared_key] = {
        key: value
        for key, value in result.items()
        if key not in {"accepted", "reason", "fitness_penalty_applied", "loaded_from_shared_exact_cv_cache"}
    }
    write_json(shared_cache_path, shared_cache)
    return result


def apply_transfer_capacity(accepted: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ranked = sorted(accepted, key=lambda item: float(item["delta"]), reverse=True)
    return ranked[:cfg["max_total_accepted_transfers"]]


def select_transfers(
    cfg: dict[str, Any],
    candidates: list[Candidate],
    target_frames: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_target: dict[str, list[Candidate]] = {target: [] for target in target_frames}
    for candidate in candidates:
        by_target[candidate.target_endpoint].append(candidate)

    phase_a_top_k = cfg["phaseA_top_k"]
    phase_c_top_k = cfg["phaseC_top_k"]
    evaluated: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    endpoint_evaluated_by_type: dict[str, dict[str, int]] = {}
    for target, pool in by_target.items():
        # Stable sorting retains the candidate-pool order when weights tie.
        ranked = sorted(pool, key=lambda candidate: candidate.relation_weight, reverse=True)
        expressions = [candidate for candidate in ranked if candidate.candidate_type == "phaseA_gp"]
        rules = [candidate for candidate in ranked if candidate.candidate_type != "phaseA_gp"]
        shortlist = expressions[:phase_a_top_k] + rules[:phase_c_top_k]
        shortlist.sort(key=lambda candidate: candidate.relation_weight, reverse=True)

        type_counts: dict[str, int] = {}
        for candidate in shortlist:
            candidate_type = candidate.candidate_type
            type_counts[candidate_type] = type_counts.get(candidate_type, 0) + 1
            result = evaluate_candidate(target_frames[target], candidate, cfg)
            result["relation_weight"] = candidate.relation_weight
            evaluated.append(result)
            if result["accepted"]:
                eligible.append(result)
        endpoint_evaluated_by_type[target] = type_counts

    return {
        "ranking_method": "relation_weight",
        "phaseA_top_k": phase_a_top_k,
        "phaseC_top_k": phase_c_top_k,
        "endpoint_evaluated_by_type": endpoint_evaluated_by_type,
        "accepted_transfers_before_capacity": eligible,
        "accepted_transfers": apply_transfer_capacity(eligible, cfg),
        "evaluated_transfers": evaluated,
        "cox_failed_evaluation_count": sum(row.get("status") == "cox_failed" for row in evaluated),
    }


def run_smoke(config_path: Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    branch_root = Path(cfg["_output_root"])
    branch_root.mkdir(parents=True, exist_ok=True)
    for dirname in ["knowledge_library", "candidate_pool", "transfer_results", "audit", "smoke_test"]:
        (branch_root / dirname).mkdir(exist_ok=True)

    knowledge = load_knowledge(cfg)
    expected_n = len(cfg["endpoints"])
    if len(knowledge) != expected_n:
        raise RuntimeError(f"Endpoint count mismatch: expected {expected_n}, got {len(knowledge)}")

    candidates = build_candidates(cfg, knowledge)
    target_frames = prepare_target_frames(cfg, knowledge)
    cox_failure_check = cox_failure_handling_self_check()
    if not cox_failure_check["passed"]:
        raise RuntimeError("Cox failure handling self-check failed.")
    transfer_plan = select_transfers(cfg, candidates, target_frames)
    final_plan_internal_cv = evaluate_final_plan_internal(
        cfg, target_frames, candidates, transfer_plan
    )
    external_rows, external_audit = run_external_validation(cfg, knowledge, candidates, transfer_plan)

    safety = {
        "no_single_target_gp_rerun_occurred": True,
        "no_new_gp_expression_generation_occurred": True,
        "no_new_phaseC_rule_generation_occurred": True,
        "no_mimic_metric_used_during_transfer_selection": True,
        "forbidden_mimic_or_external_files_accessed": [],
        "evaluation_data_role": "eICU_internal_cv_only",
        "mimic_role": "final_external_validation_after_transfer_selection",
    }
    audit = {
        "branch_name": cfg["branch_name"],
        "endpoint_count": expected_n,
        "endpoints": endpoint_names(cfg),
        "relation_matrix_dimension": [len(cfg["relation_matrix"]), len(cfg["relation_matrix"][0])],
        "source_notebook": cfg["source_notebook"],
        "source_parameter_profile": cfg["source_parameter_profile"],
        "safety_audit": safety,
    }
    write_json(branch_root / "audit" / "safety_audit.json", safety)
    write_json(branch_root / "audit" / "run_audit.json", audit)
    write_json(branch_root / "transfer_results" / "relation_ranking.json", transfer_plan)

    smoke_summary = {
        "success": True,
        "branch_name": cfg["branch_name"],
        "endpoint_count": expected_n,
        "candidate_count": len(candidates),
        "phaseA_candidate_count": sum(c.candidate_type == "phaseA_gp" for c in candidates),
        "phaseC_candidate_count": sum(c.candidate_type in {"phaseC_and_rule", "phaseC_main_effect"} for c in candidates),
        "phaseC_AND_rule_candidate_count": sum(c.candidate_type == "phaseC_and_rule" for c in candidates),
        "phaseC_main_effect_candidate_count": sum(c.candidate_type == "phaseC_main_effect" for c in candidates),
        "strict_target_gp_input_candidates": sum(c.input_scope == "strict_target_gp_input" for c in candidates),
        "eligible_predictor_pool_candidates": sum(c.input_scope == "eligible_predictor_pool" for c in candidates),
        "phaseA_top_k": transfer_plan["phaseA_top_k"],
        "phaseC_top_k": transfer_plan["phaseC_top_k"],
        "endpoint_evaluated_by_type": transfer_plan["endpoint_evaluated_by_type"],
        "ranking_method": transfer_plan["ranking_method"],
        "evaluated_transfer_count": len(transfer_plan["evaluated_transfers"]),
        "accepted_transfer_examples": transfer_plan["accepted_transfers"][:5],
        "accepted_phaseA_gp_transfer_count": sum(x.get("candidate_type") == "phaseA_gp" for x in transfer_plan["accepted_transfers"]),
        "accepted_phaseC_AND_rule_transfer_count": sum(x.get("candidate_type") == "phaseC_and_rule" for x in transfer_plan["accepted_transfers"]),
        "accepted_phaseC_main_effect_transfer_count": sum(x.get("candidate_type") == "phaseC_main_effect" for x in transfer_plan["accepted_transfers"]),
        "cox_failed_evaluation_count": transfer_plan["cox_failed_evaluation_count"],
        "cox_failure_handling_self_check": cox_failure_check,
        "baseline_internal_cv": {
            target: {
                "mean_cindex": frame["baseline_mean_cindex"],
                "fold_cindex": frame["baseline_fold_cindex"],
                "status": frame["baseline_status"],
                "cox_failure_count": frame["baseline_cox_failure_count"],
                "feature_count": len(frame["base_features"]),
            }
            for target, frame in target_frames.items()
        },
        "external_validation": external_rows,
        "external_validation_audit": external_audit,
        "final_plan_internal_cv": final_plan_internal_cv,
        "outputs": {
            "knowledge_library": str(branch_root / "knowledge_library"),
            "candidate_pool": str(branch_root / "candidate_pool"),
            "transfer_results": str(branch_root / "transfer_results"),
            "audit": str(branch_root / "audit"),
            "smoke_test": str(branch_root / "smoke_test"),
        },
        "safety_audit": safety,
    }
    write_json(branch_root / "smoke_test" / "smoke_summary.json", smoke_summary)
    return smoke_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="branch_config.json")
    args = parser.parse_args()
    summary = run_smoke(Path(args.config))
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
