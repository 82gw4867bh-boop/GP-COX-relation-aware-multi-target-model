from __future__ import annotations

import re
from typing import Sequence


def remap_expression_by_feature_names(expr: str, source_features: Sequence[str], target_features: Sequence[str]) -> tuple[str | None, bool, str]:
    """Map source x-index expression into target x-index expression by feature name."""
    source = [str(x) for x in source_features]
    target_idx = {str(name): i for i, name in enumerate(target_features)}
    missing: list[str] = []

    def repl(match):
        old_i = int(match.group(1))
        if old_i >= len(source):
            missing.append(f"x{old_i}:source_index_out_of_range")
            return match.group(0)
        name = source[old_i]
        if name not in target_idx:
            missing.append(name)
            return match.group(0)
        return f"x{target_idx[name]}"

    mapped = re.sub(r"\bx(\d+)\b", repl, str(expr))
    if missing:
        return None, False, "missing_target_features_for_transfer:" + ",".join(sorted(set(missing)))
    return mapped, True, ""
