"""Score a fixed, independent Road Guard end-to-end replay or controlled trial."""
import argparse
from collections import Counter
import math
from pathlib import Path

from scipy.special import betaincinv

from background_training import atomic_json, now, read


def lower_bound(successes, trials, alpha):
    """One-sided exact Clopper–Pearson lower bound."""
    return float(betaincinv(successes, trials - successes + 1, alpha)) if successes else 0.0


def number(value, label, *, positive=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def assess(policy, trial):
    scenarios = policy["required_scenarios"]
    if (not scenarios or len(set(scenarios)) != len(scenarios)
            or any(not isinstance(name, str) or not name.strip() for name in scenarios)):
        raise ValueError("Specify unique required scenarios before testing.")
    if not trial["system_build_id"].strip() or not trial["evidence_id"].strip():
        raise ValueError("Record a frozen system build and source evidence ID.")
    expected_domain = policy["operating_domain"]
    if not expected_domain.strip() or trial["operating_domain"] != expected_domain:
        raise ValueError("Trial conditions must match the predeclared operating domain.")
    target = 0.95
    confidence = 0.95
    group_alpha = (1.0 - confidence) / len(scenarios)
    min_minutes = number(policy["min_negative_minutes"], "minimum negative minutes", positive=True)
    false_limit = number(policy["max_false_alerts_per_hour"], "false alerts/hour limit")
    latency_limit = number(policy["max_latency_p95_ms"], "latency limit", positive=True)
    min_latency = policy["min_latency_samples"]
    if type(min_latency) is not int or min_latency < 1:
        raise ValueError("Specify a positive integer minimum latency sample count.")

    ids = set()

    def check_id(row):
        trial_id = row["trial_id"]
        if not isinstance(trial_id, str) or not trial_id.strip() or trial_id in ids:
            raise ValueError(f"Use one score per independent trial; duplicated or missing ID {trial_id!r}.")
        ids.add(trial_id)

    counts = {scenario: Counter() for scenario in scenarios}
    late_or_missed = []
    for event in trial["hazards"]:
        check_id(event)
        scenario = event["scenario"]
        if scenario not in counts:
            raise ValueError(f"Unknown scenario {scenario!r}.")
        start = number(event["start_ms"], "hazard start")
        deadline = number(event["deadline_ms"], "alert deadline")
        if start >= deadline:
            raise ValueError("Alert deadline must follow hazard onset.")
        alert = event["matched_alert_ms"]
        if alert is not None:
            alert = number(alert, "matched alert")
        on_time = alert is not None and start <= alert <= deadline
        counts[scenario]["total"] += 1
        counts[scenario]["on_time"] += int(on_time)
        if not on_time:
            kind = "missing" if alert is None else "early" if alert < start else "late"
            counts[scenario][kind] += 1
            late_or_missed.append({"trial_id": event["trial_id"], "scenario": scenario, "outcome": kind})

    false_alerts = 0
    minutes = 0.0
    for segment in trial["negative_segments"]:
        check_id(segment)
        duration = number(segment["duration_ms"], "negative segment duration", positive=True)
        times = [number(t, "false alert timestamp") for t in segment["alert_times_ms"]]
        if len(set(times)) != len(times) or any(t >= duration for t in times):
            raise ValueError("Negative-segment alerts must be unique timestamps inside the segment.")
        false_alerts += len(times)
        minutes += duration / 60_000

    latencies = sorted(number(ms, "capture-to-alert latency") for ms in trial["latencies_ms"])
    p95 = latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
    spurious_per_hour = 60 * false_alerts / minutes if minutes else None
    groups = {}
    for name, count in counts.items():
        good, total = count["on_time"], count["total"]
        lower = lower_bound(good, total, group_alpha)
        groups[name] = {"hazards": total, "on_time": good, "observed_rate": good / total if total else None,
                        "one_sided_lower_bound": lower if total else None,
                        "late": count["late"], "missed": count["missing"], "early": count["early"],
                        "threshold_met": total > 0 and lower >= target}
    evidence_ok = (all(group["threshold_met"] for group in groups.values())
                   and spurious_per_hour is not None and minutes >= min_minutes and spurious_per_hour <= false_limit
                   and p95 is not None and len(latencies) >= min_latency and p95 <= latency_limit)
    return {
        "recorded_at": now(), "system_build_id": trial["system_build_id"], "evidence_id": trial["evidence_id"],
        "operating_domain": expected_domain, "policy": policy, "target_timely_alert_rate": target,
        "one_sided_confidence": confidence, "per_scenario_alpha": group_alpha, "scenarios": groups,
        "minimum_trials_per_scenario_if_no_misses": math.ceil(math.log(group_alpha) / math.log(target)),
        "negative_minutes": minutes, "false_alerts": false_alerts, "false_alerts_per_hour": spurious_per_hour,
        "latency_samples": len(latencies), "latency_p95_ms": p95, "unsuccessful_hazards": late_or_missed,
        "status": "thresholds_met_for_review" if evidence_ok else "thresholds_not_met",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new report path to preserve previous verification.")
    result = assess(read(args.policy), read(args.trial))
    atomic_json(args.out, result)
    print(f"{result['status']}: {args.out}")


if __name__ == "__main__":
    main()
