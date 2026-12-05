"""Multi-scenario evaluation and feasible trade-off comparison for CNC TwinIQ."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .schemas import (
    ConstraintViolation,
    EngineeringWarning,
    MachineConstraints,
    MachiningInput,
    MetricDelta,
    MetricValue,
    SimulationResult,
)
from .simulator import (
    _coerce_constraints,
    _coerce_machining_input,
    _derive_machine_fallback_constraints,
    build_unmodelled_phenomena_notice,
    compute_metric_deltas,
    run_single_simulation,
)

ObjectiveType = Literal[
    "maximize_mrr",
    "minimize_idealized_time",
    "minimize_straight_path_time",
]

_REQUIRED_MACHINING_FIELDS: frozenset[str] = frozenset(
    name for name, info in MachiningInput.model_fields.items() if info.is_required()
)

_COMPARED_DELTA_KEYS: tuple[str, ...] = (
    "cutting_speed_m_min",
    "feed_per_tooth_mm",
    "material_removal_rate_mm3_min",
    "idealized_material_removal_time_min",
    "straight_path_machining_time_min",
    "single_pass_workpiece_length_time_min",
    "spindle_power_kw",
    "tangential_cutting_force_n",
)


class ScenarioComparisonEntry(BaseModel):
    """Comparison summary for a single baseline or alternative machining scenario."""

    model_config = ConfigDict(frozen=True)

    name: str
    is_feasible: bool
    configuration: MachiningInput
    cutting_speed_m_min: MetricValue
    feed_per_tooth_mm: MetricValue
    material_removal_rate_mm3_min: MetricValue
    material_removal_rate_cm3_min: MetricValue
    idealized_material_removal_time_min: MetricValue
    idealized_material_removal_time_sec: MetricValue
    straight_path_machining_time_min: MetricValue
    single_pass_workpiece_length_time_min: MetricValue
    spindle_power_kw: MetricValue
    tangential_cutting_force_n: MetricValue
    deltas_vs_baseline: dict[str, MetricDelta]
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    engineering_warnings: list[EngineeringWarning] = Field(default_factory=list)


class FeasibleExtremaResult(BaseModel):
    """Identifies the best feasible scenario(s) for a specific single numerical metric."""

    model_config = ConfigDict(frozen=True)

    metric: str
    unit: str
    primary_scenario: str | None = None
    scenario_names: list[str] = Field(default_factory=list)
    value: float | None = None
    note: str


class ExplicitObjectiveSelection(BaseModel):
    """Outcome of explicit objective-based selection; never declares an unguided 'best' or 'safest'."""

    model_config = ConfigDict(frozen=True)

    objective: ObjectiveType | None = None
    selected_scenarios: list[str] = Field(default_factory=list)
    primary_scenario: str | None = None
    value: float | None = None
    unit: str | None = None
    caveats: list[str] = Field(default_factory=list)
    note: str


class ScenarioComparisonReport(BaseModel):
    """Complete multi-scenario comparison output."""

    model_config = ConfigDict(frozen=True)

    baseline: ScenarioComparisonEntry
    scenarios: list[ScenarioComparisonEntry]
    feasible_scenarios: list[str]
    infeasible_scenarios: list[str]
    highest_mrr_feasible: FeasibleExtremaResult
    lowest_idealized_machining_time_feasible: FeasibleExtremaResult
    explicit_objective_selection: ExplicitObjectiveSelection
    overall_recommendation_note: str
    unmodelled_phenomena_notice: str


def _build_entry(
    name: str,
    sim: SimulationResult,
    baseline_sim: SimulationResult,
) -> ScenarioComparisonEntry:
    all_deltas = compute_metric_deltas(baseline_sim.metrics, sim.metrics)
    filtered_deltas = {k: all_deltas[k] for k in _COMPARED_DELTA_KEYS if k in all_deltas}
    return ScenarioComparisonEntry(
        name=name,
        is_feasible=sim.is_feasible,
        configuration=sim.input_configuration,
        cutting_speed_m_min=sim.metrics.cutting_speed_m_min,
        feed_per_tooth_mm=sim.metrics.feed_per_tooth_mm,
        material_removal_rate_mm3_min=sim.metrics.material_removal_rate_mm3_min,
        material_removal_rate_cm3_min=sim.metrics.material_removal_rate_cm3_min,
        idealized_material_removal_time_min=sim.metrics.idealized_material_removal_time_min,
        idealized_material_removal_time_sec=sim.metrics.idealized_material_removal_time_sec,
        straight_path_machining_time_min=sim.metrics.straight_path_machining_time_min,
        single_pass_workpiece_length_time_min=sim.metrics.single_pass_workpiece_length_time_min,
        spindle_power_kw=sim.metrics.spindle_power_kw,
        tangential_cutting_force_n=sim.metrics.tangential_cutting_force_n,
        deltas_vs_baseline=filtered_deltas,
        constraint_violations=sim.constraint_violations,
        engineering_warnings=sim.engineering_warnings,
    )


def _resolve_scenario_config(
    raw_spec: MachiningInput | Mapping[str, Any],
    baseline: MachiningInput,
    default_name: str,
) -> tuple[str, MachiningInput]:
    """Parse full configurations or partial baseline overrides into a named MachiningInput."""
    if isinstance(raw_spec, MachiningInput):
        return default_name, raw_spec

    if not isinstance(raw_spec, Mapping):
        raise TypeError(f"Scenario specification must be MachiningInput or mapping, got {type(raw_spec).__name__}.")

    spec = dict(raw_spec)
    name = str(spec.pop("name", default_name)).strip() or default_name

    # Support explicit nested override/config wrappers
    if "config" in spec:
        cfg_val = spec["config"]
        return name, _coerce_machining_input(cfg_val)

    if "overrides" in spec or "parameters" in spec:
        patch = spec.get("overrides") if "overrides" in spec else spec.get("parameters")
        if not isinstance(patch, Mapping):
            raise TypeError("Scenario 'overrides'/'parameters' must be a mapping.")
        merged = baseline.model_dump()
        merged.update(dict(patch))
        return name, MachiningInput.model_validate(merged)

    # Full configuration if all required fields are supplied; otherwise partial overrides onto baseline
    if _REQUIRED_MACHINING_FIELDS.issubset(spec.keys()):
        return name, MachiningInput.model_validate(spec)

    merged = baseline.model_dump()
    merged.update(spec)
    return name, MachiningInput.model_validate(merged)


def _normalize_scenarios(
    scenarios: Mapping[str, MachiningInput | Mapping[str, Any]] | Sequence[MachiningInput | Mapping[str, Any]],
    baseline: MachiningInput,
) -> list[tuple[str, MachiningInput]]:
    """Convert mapping or sequence scenario inputs into unique (name, MachiningInput) pairs."""
    parsed: list[tuple[str, MachiningInput]] = []
    seen_names: set[str] = set()

    if isinstance(scenarios, Mapping):
        if not scenarios:
            raise ValueError("At least one scenario must be provided for comparison.")
        for scenario_name, raw_spec in scenarios.items():
            clean_name = str(scenario_name).strip()
            if not clean_name:
                raise ValueError("Scenario names must be non-empty.")
            if isinstance(raw_spec, MachiningInput):
                cfg = raw_spec
            elif isinstance(raw_spec, Mapping):
                _, cfg = _resolve_scenario_config(raw_spec, baseline, clean_name)
            else:
                raise TypeError(
                    f"Scenario '{clean_name}' must be MachiningInput or mapping, got {type(raw_spec).__name__}."
                )
            if clean_name in seen_names:
                raise ValueError(f"Duplicate scenario name: {clean_name!r}.")
            seen_names.add(clean_name)
            parsed.append((clean_name, cfg))
        return parsed

    if not isinstance(scenarios, Sequence) or isinstance(scenarios, (str, bytes)):
        raise TypeError("scenarios must be a sequence or mapping of scenario configurations.")
    if not scenarios:
        raise ValueError("At least one scenario must be provided for comparison.")

    for idx, raw_spec in enumerate(scenarios, start=1):
        name, cfg = _resolve_scenario_config(raw_spec, baseline, f"Scenario {idx}")
        if name in seen_names:
            raise ValueError(f"Duplicate scenario name: {name!r}.")
        seen_names.add(name)
        parsed.append((name, cfg))
    return parsed


def _select_feasible_extremum(
    entries: list[ScenarioComparisonEntry],
    *,
    metric_attr: str,
    metric_label: str,
    unit: str,
    mode: Literal["max", "min"],
    extra_note: str = "",
) -> FeasibleExtremaResult:
    """Identify the scenario(s) minimizing or maximizing a metric strictly among feasible entries."""
    feasible_with_metric = [
        (entry.name, getattr(entry, metric_attr).value)
        for entry in entries
        if entry.is_feasible and getattr(entry, metric_attr).value is not None
    ]
    if not feasible_with_metric:
        feasible_count = sum(1 for entry in entries if entry.is_feasible)
        reason = (
            "No feasible scenarios satisfied all active constraints."
            if feasible_count == 0
            else f"Metric '{metric_label}' is unavailable for all feasible scenarios due to missing inputs."
        )
        return FeasibleExtremaResult(
            metric=metric_label,
            unit=unit,
            primary_scenario=None,
            scenario_names=[],
            value=None,
            note=f"{reason} {extra_note}".strip(),
        )

    target_val = (
        max(val for _, val in feasible_with_metric)
        if mode == "max"
        else min(val for _, val in feasible_with_metric)
    )
    winners = [
        name
        for name, val in feasible_with_metric
        if math.isclose(val, target_val, rel_tol=1e-12, abs_tol=1e-12)
    ]
    tie_note = " (tied across multiple feasible scenarios)" if len(winners) > 1 else ""
    base_note = (
        f"Selected strictly among feasible scenarios{tie_note}."
        + (f" {extra_note}" if extra_note else "")
    )
    return FeasibleExtremaResult(
        metric=metric_label,
        unit=unit,
        primary_scenario=winners[0],
        scenario_names=winners,
        value=float(target_val),
        note=base_note.strip(),
    )


def _evaluate_explicit_objective(
    objective: ObjectiveType | None,
    entries: list[ScenarioComparisonEntry],
    highest_mrr: FeasibleExtremaResult,
    lowest_ideal_time: FeasibleExtremaResult,
) -> ExplicitObjectiveSelection:
    """Select a scenario ONLY when an explicit objective is requested and feasible candidates exist."""
    if objective is None:
        return ExplicitObjectiveSelection(
            objective=None,
            selected_scenarios=[],
            primary_scenario=None,
            value=None,
            unit=None,
            caveats=[
                "No explicit objective provided.",
                "Thermal risk, vibration/chatter, and uncalibrated tool wear remain unmodelled.",
            ],
            note=(
                "No scenario is automatically labeled 'best overall' or 'safest' without an "
                "explicit objective and complete, valid machine/tool/process constraints."
            ),
        )

    extrema_map: dict[ObjectiveType, FeasibleExtremaResult] = {
        "maximize_mrr": highest_mrr,
        "minimize_idealized_time": lowest_ideal_time,
        "minimize_straight_path_time": _select_feasible_extremum(
            entries,
            metric_attr="straight_path_machining_time_min",
            metric_label="Straight-Path Machining Time",
            unit="min",
            mode="min",
        ),
    }
    chosen = extrema_map[objective]
    caveats = [
        "Selection optimizes ONLY the explicitly requested single objective among feasible scenarios.",
        "This does NOT imply the selected scenario is 'safest' overall; unmodelled thermal, chatter, and wear factors require domain validation.",
    ]
    if chosen.primary_scenario is not None:
        primary_entry = next(e for e in entries if e.name == chosen.primary_scenario)
        if primary_entry.engineering_warnings:
            caveats.append(
                f"Selected scenario '{chosen.primary_scenario}' has {len(primary_entry.engineering_warnings)} "
                "engineering warning(s) / missing limit checks that must be reviewed."
            )

    return ExplicitObjectiveSelection(
        objective=objective,
        selected_scenarios=chosen.scenario_names,
        primary_scenario=chosen.primary_scenario,
        value=chosen.value,
        unit=chosen.unit,
        caveats=caveats,
        note=chosen.note,
    )


def evaluate_scenarios(
    baseline: MachiningInput | Mapping[str, Any],
    scenarios: Mapping[str, MachiningInput | Mapping[str, Any]] | Sequence[MachiningInput | Mapping[str, Any]],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
    objective: ObjectiveType | None = None,
) -> ScenarioComparisonReport:
    """Evaluate multiple machining configurations against a baseline without mutating baseline."""
    baseline_cfg = _coerce_machining_input(baseline).model_copy(deep=True)
    parsed_constraints = _coerce_constraints(constraints)
    effective_constraints = (
        parsed_constraints
        if parsed_constraints is not None
        else _derive_machine_fallback_constraints(baseline_cfg)
    )

    baseline_sim = run_single_simulation(baseline_cfg, constraints=effective_constraints)
    baseline_entry = _build_entry("Baseline", baseline_sim, baseline_sim)

    normalized_scenarios = _normalize_scenarios(scenarios, baseline_cfg)
    scenario_entries: list[ScenarioComparisonEntry] = []
    scenario_sims: list[SimulationResult] = []
    for name, cfg in normalized_scenarios:
        sim = run_single_simulation(cfg, constraints=effective_constraints)
        scenario_sims.append(sim)
        scenario_entries.append(_build_entry(name, sim, baseline_sim))

    feasible_names = [e.name for e in scenario_entries if e.is_feasible]
    infeasible_names = [e.name for e in scenario_entries if not e.is_feasible]

    highest_mrr = _select_feasible_extremum(
        scenario_entries,
        metric_attr="material_removal_rate_mm3_min",
        metric_label="Material Removal Rate",
        unit="mm^3/min",
        mode="max",
    )
    lowest_ideal_time = _select_feasible_extremum(
        scenario_entries,
        metric_attr="idealized_material_removal_time_min",
        metric_label="Idealized Material-Removal Time",
        unit="min",
        mode="min",
        extra_note="Idealized material-removal time estimate only; not a complete CNC cycle-time prediction.",
    )
    objective_selection = _evaluate_explicit_objective(
        objective=objective,
        entries=scenario_entries,
        highest_mrr=highest_mrr,
        lowest_ideal_time=lowest_ideal_time,
    )

    notice = build_unmodelled_phenomena_notice(scenario_sims[0].metrics)
    overall_note = (
        "Scenario ranking reports highest MRR and lowest idealized machining time strictly among "
        "constraint-feasible scenarios. No scenario is designated 'safest' or 'best overall' "
        "without an explicit engineering objective, verified machine/tool limits, and validated "
        "wear/thermal/chatter data."
    )

    return ScenarioComparisonReport(
        baseline=baseline_entry,
        scenarios=scenario_entries,
        feasible_scenarios=feasible_names,
        infeasible_scenarios=infeasible_names,
        highest_mrr_feasible=highest_mrr,
        lowest_idealized_machining_time_feasible=lowest_ideal_time,
        explicit_objective_selection=objective_selection,
        overall_recommendation_note=overall_note,
        unmodelled_phenomena_notice=notice,
    )


def compare_scenarios(
    baseline: MachiningInput | Mapping[str, Any],
    scenarios: Mapping[str, MachiningInput | Mapping[str, Any]] | Sequence[MachiningInput | Mapping[str, Any]],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
    objective: ObjectiveType | None = None,
) -> dict[str, Any]:
    """API-ready function comparing multiple scenarios and returning a JSON-serializable dict."""
    report = evaluate_scenarios(
        baseline=baseline,
        scenarios=scenarios,
        constraints=constraints,
        objective=objective,
    )
    return report.model_dump(mode="json")
