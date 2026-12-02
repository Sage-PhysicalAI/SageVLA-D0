import numpy as np
from .validity import outcome, unable


def evaluate(context, rule):
    name, p = rule["name"], rule["params"]
    if name == "extreme":
        stats = context.statistics[rule["id"]]
        if stats.get("unable"):
            return unable(rule, stats["unable"])
        data = context.signal(p["signal"])
        low, high = np.asarray(stats["lower"]), np.asarray(stats["upper"])
        active = np.asarray(stats["active"], dtype=bool)
        mask = ((data < low) | (data > high))[:, active].any(axis=1) if active.any() else np.zeros(context.length, dtype=bool)
        return outcome(rule, mask, "Signal outside fixed quantile bounds", {"lower": stats["lower"], "upper": stats["upper"], "active": stats["active"], "samples": stats["samples"]})
    if name == "spike":
        if context.length < max(p["median_window"], p["savgol_window"], 4):
            result = unable(rule, "Sequence shorter than smoothing windows")
            if p["short_sequence"] == "drop_episode":
                result.drop_episode = True
            return result
        raw = context.signal(p["signal"])
        if not np.isfinite(raw).all():
            return unable(rule, "Signal contains nonfinite values")
        trend = context.smooth(p["signal"], p["median_window"], p["savgol_window"], p["polyorder"])
        if p["normalize_time"]:
            delta = np.diff(context.timestamps)
            if not np.isfinite(delta).all() or (delta <= 0).any() or not np.allclose(delta, delta[0], rtol=1e-4, atol=1e-6):
                return unable(rule, "Time-normalized finite differences require uniform timestamps")
            dt = float(delta[0])
        else:
            dt = 1.0
        second = np.full_like(raw, np.nan)
        third = np.full_like(raw, np.nan)
        second[1:-1] = np.diff(raw, n=2, axis=0) / dt ** 2
        # Third difference spans t-1 .. t+2 and is attributed to t.
        third[1:-2] = np.diff(raw, n=3, axis=0) / dt ** 3
        residual = np.abs(raw - trend)
        valid = np.isfinite(second).all(axis=1) & np.isfinite(third).all(axis=1)
        if p["edge"] == "exclude":
            edge = max(p["median_window"], p["savgol_window"]) // 2
            valid[:edge] = False
            valid[-edge:] = False
        if not valid.any():
            return unable(rule, "No valid interior samples after edge exclusion")
        mask = valid & ((residual > p["residual_threshold"]) & ((np.abs(second) > p["second_threshold"]) | (np.abs(third) > p["third_threshold"]))).any(axis=1)
        return outcome(rule, mask, "Residual and finite-difference spike", {"valid_samples": int(valid.sum()), "invalid_edge_samples": int((~valid).sum()), "time_normalized": p["normalize_time"], "max_residual": float(residual[valid].max())})
    if name == "alignment":
        if context.length < max(p["median_window"], p["savgol_window"]) + 1:
            return unable(rule, "Sequence shorter than smoothing windows")
        state = context.signal(p["state_signal"])
        action = context.signal(p["action_signal"])
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            return unable(rule, "State/action contains nonfinite values")
        semantics = p["action_semantics"]
        if semantics == "delta_current":
            action = state + action
        elif semantics == "delta_target":
            action = state[0] + np.cumsum(action, axis=0)
        elif semantics == "velocity":
            dt = np.diff(context.timestamps)
            if (dt <= 0).any() or not np.isfinite(dt).all():
                return unable(rule, "Velocity reconstruction requires valid timestamps")
            action = np.vstack([state[0], state[0] + np.cumsum(action[:-1] * dt[:, None], axis=0)])
        if semantics == "absolute":
            smoothed_action = context.smooth(p["action_signal"], p["median_window"], p["savgol_window"], p["polyorder"])
        else:
            from scipy.ndimage import median_filter
            from scipy.signal import savgol_filter
            smoothed_action = savgol_filter(median_filter(action, size=(p["median_window"], 1), mode="nearest"), p["savgol_window"], p["polyorder"], axis=0, mode="interp")
        smoothed_state = context.smooth(p["state_signal"], p["median_window"], p["savgol_window"], p["polyorder"])
        sd, ad = np.diff(smoothed_state, axis=0), np.diff(smoothed_action, axis=0)
        edge = max(p["median_window"], p["savgol_window"]) // 2
        candidates = []
        for lag in range(p["lag_search"][0], p["lag_search"][1] + 1):
            a, b = max(edge, edge - lag), min(len(ad) - edge, len(sd) - edge - lag)
            if b <= a:
                continue
            x, y = ad[a:b], sd[a + lag:b + lag]
            valid = (np.abs(x) > p["epsilon"]) & (np.abs(y) > p["epsilon"])
            if valid.sum() < p["min_samples"]:
                continue
            # Correlate trends after centering each dimension. Ignore DC dimensions.
            xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
            norms = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc, axis=0)
            useful = norms > p["epsilon"] ** 2
            if not useful.any():
                continue
            correlation = float(((xc[:, useful] * yc[:, useful]).sum(axis=0) / norms[useful]).mean())
            da = float((np.sign(x[valid]) == np.sign(y[valid])).mean())
            candidates.append((correlation, -abs(lag), -lag, lag, da, int(valid.sum())))
        if not candidates:
            return unable(rule, "Insufficient varying motion for lag estimation and DA")
        correlation, _, _, lag, da, count = max(candidates)
        if correlation < p['min_correlation']:
            return unable(rule, f'Correlation {correlation:.4f} below reliable alignment threshold')
        hit = not p["allowed_lag"][0] <= lag <= p["allowed_lag"][1] or da < p["min_da"]
        return outcome(rule, hit=hit, reason="State/action lag or direction agreement outside limits", metrics={"best_lag": lag, "da": da, "correlation": correlation, "valid_samples": count, "lag_convention": "action[t] -> state[t+lag]"})
    raise ValueError(f"Unknown signal rule: {name}")
