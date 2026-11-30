"""Check concrete operator shape coverage and per-stage experience search records."""


def inventory_errors(inventory, stage="a"):
    errors = []
    operators = inventory.get("operators", [])
    if not operators:
        return ["operator inventory is empty"]
    seen = set()
    for operator in operators:
        name = operator.get("id", "?")
        if name in seen:
            errors.append(f"duplicate call-site/shape-case id: {name}")
        seen.add(name)
        for key in ("id", "component", "source", "semantics", "cache"):
            if not operator.get(key):
                errors.append(f"{name}: requires {key}")
        if type(operator.get("repeats")) is not int or operator["repeats"] < 1:
            errors.append(f"{name}: positive invocation count required")
        for direction in ("inputs", "outputs"):
            tensors = operator.get(direction, {})
            if not tensors:
                errors.append(f"{name}: {direction} are missing")
            for tensor_name, tensor in tensors.items():
                label = f"{name}/{direction}/{tensor_name}"
                if tensor.get("kind", "tensor") != "tensor":
                    if not tensor.get("description"):
                        errors.append(f"{label}: describe non-tensor argument")
                    continue
                shape = tensor.get("shape")
                if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
                    errors.append(f"{label}: concrete observed shape required")
                for key in ("dtype", "layout", "device"):
                    if not tensor.get(key):
                        errors.append(f"{label}: requires {key}")
        if stage in ("c", "d", "e"):
            for phase in (("c", "d") if stage == "e" else (stage,)):
                review = operator.get("reviews", {}).get(phase, {})
                search = review.get("experience_search", {})
                if not search.get("patterns") or not isinstance(search.get("matched"), list):
                    errors.append(f"{name}: stage {phase} needs experience search including no-match")
                if review.get("decision") not in ("retained", "rejected", "deferred", "not_applicable"):
                    errors.append(f"{name}: stage {phase} needs a review decision")
                if not review.get("reason"):
                    errors.append(f"{name}: stage {phase} needs a review reason")
    return errors
