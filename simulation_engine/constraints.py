"""Machine, tooling, geometric, and completeness validation for CNC milling setups."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from .calculations import compute_all_metrics
from .schemas import (
    ConstraintViolation,
    EngineeringWarning,
    MachineConstraints,
    MachiningInput,
    MetricStatus,
    MissingParameterInfo,
    SeverityLevel,
    SimulationMetrics,
    ValidationReport,
)

# Missing optional engineering inputs and their exact impact on simulation fidelity
_MISSING_PARAMETER_CATALOG: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "specific_cutting_energy_j_mm3",
        "Cutting power, tangential cutting force, and spindle torque cannot be estimated without a documented specific cutting energy value.",
        ("spindle_power_w", "spindle_power_kw", "tangential_cutting_force_n", "spindle_torque_nm"),
    ),
    (
        "machine_max_spindle_speed_rpm",
        "Maximum spindle speed ceiling cannot be verified against machine capability.",
        ("max_spindle_speed_check",),
    ),
    (
        "machine_max_feed_rate_mm_min",
        "Maximum axis feed-rate ceiling cannot be verified against machine capability.",
        ("max_feed_rate_check",),
    ),
    (
        "machine_max_power_kw",
        "Spindle power demand cannot be checked against machine motor rating.",
        ("max_spindle_power_check",),
    ),
    (
        "tool_max_cutting_speed_m_min",
        "Surface cutting speed Vc cannot be checked against the cutting tool rating.",
        ("max_tool_cutting_speed_check",),
    ),
    (
        "tool_min_feed_per_tooth_mm",
        "Minimum chip load cannot be verified; insufficient chip thickness can cause rubbing/work hardening.",
        ("min_feed_per_tooth_check",),
    ),
    (
        "tool_max_feed_per_tooth_mm",
        "Maximum chip load cannot be verified; excessive feed per tooth can overload or chip flutes.",
        ("max_feed_per_tooth_check",),
    ),
    (
        "cutting_path_length_mm",
        "Exact straight-path machining time T = L / F is unavailable unless an explicit path length is provided.",
        ("straight_path_machining_time_min", "straight_path_machining_time_sec"),
    ),
    (
        "workpiece_length_mm",
        "Workpiece volume and single-pass workpiece-length time require workpiece_length_mm.",
        ("workpiece_volume_mm3", "idealized_material_removal_time_min", "single_pass_workpiece_length_time_min"),
    ),
    (
        "workpiece_width_mm",
        "Workpiece volume and idealized material-removal time require workpiece_width_mm.",
        ("workpiece_volume_mm3", "idealized_material_removal_time_min"),
    ),
    (
        "workpiece_depth_mm",
        "Workpiece volume and idealized material-removal time require workpiece_depth_mm.",
        ("workpiece_volume_mm3", "idealized_material_removal_time_min"),
    ),
    (
        "taylor_constant_c",
        "Empirical tool-life estimation (Taylor model) cannot be computed without calibrated constant C.",
        ("taylor_tool_life_min", "tool_wear_assessment"),
    ),
    (
        "taylor_exponent_n",
        "Empirical tool-life estimation (Taylor model) cannot be computed without calibrated exponent n.",
        ("taylor_tool_life_min", "tool_wear_assessment"),
    ),
)

_CONSTRAINT_FIELDS: tuple[str, ...] = tuple(MachineConstraints.model_fields.keys())
_UPPER_LIMIT_FIELDS: frozenset[str] = frozenset(
    {
        "machine_max_spindle_speed_rpm",
        "machine_max_power_kw",
        "machine_max_feed_rate_mm_min",
        "tool_max_cutting_speed_m_min",
        "tool_max_feed_per_tooth_mm",
        "tool_flute_length_mm",
        "calibrated_thermal_power_limit_kw",
        "calibrated_chatter_depth_limit_mm",
    }
)


def resolve_active_constraints(
    config: MachiningInput,
    explicit_constraints: MachineConstraints | None = None,
) -> tuple[MachineConstraints, list[EngineeringWarning]]:
    """Combine machine-level constraints and config-level limits without silently hiding conflicts."""
    config_constraints = MachineConstraints.from_machining_input(config)
    if explicit_constraints is None:
        return config_constraints, []

    merged: dict[str, float | None] = {}
    warnings: list[EngineeringWarning] = []

    for field_name in _CONSTRAINT_FIELDS:
        c_val = getattr(config_constraints, field_name)
        e_val = getattr(explicit_constraints, field_name)
        if c_val is None:
            merged[field_name] = e_val
        elif e_val is None:
            merged[field_name] = c_val
        elif math.isclose(c_val, e_val, rel_tol=1e-9, abs_tol=1e-12):
            merged[field_name] = e_val
        else:
            if field_name in _UPPER_LIMIT_FIELDS:
                chosen = min(c_val, e_val)
                rule_desc = "stricter upper limit"
            else:
                chosen = max(c_val, e_val)
                rule_desc = "stricter lower limit"
            merged[field_name] = chosen
            warnings.append(
                EngineeringWarning(
                    code="CONFLICTING_CONSTRAINT_LIMIT",
                    severity=SeverityLevel.WARNING,
                    parameter=field_name,
                    message=(
                        f"Conflicting values for {field_name}: machine constraints specify {e_val}, "
                        f"while configuration specifies {c_val}. Applying the {rule_desc} ({chosen})."
                    ),
                    recommendation="Align machine constraint definitions with configuration limits.",
                )
            )

    return MachineConstraints(**merged), warnings


def validate_raw_input_dimensions(raw_data: Mapping[str, Any]) -> list[ConstraintViolation]:
    """Inspect raw unvalidated dictionaries for non-positive or impossible cutting dimensions."""
    violations: list[ConstraintViolation] = []
    positive_fields = (
        ("spindle_speed_rpm", "RPM"),
        ("feed_rate_mm_min", "mm/min"),
        ("cutting_depth_mm", "mm"),
        ("cutting_width_mm", "mm"),
        ("tool_diameter_mm", "mm"),
        ("number_of_flutes", "flutes"),
        ("workpiece_length_mm", "mm"),
        ("workpiece_width_mm", "mm"),
        ("workpiece_depth_mm", "mm"),
        ("cutting_path_length_mm", "mm"),
        ("specific_cutting_energy_j_mm3", "J/mm^3"),
    )

    numeric_vals: dict[str, float] = {}
    for field_name, unit in positive_fields:
        val = raw_data.get(field_name)
        if val is None:
            continue
        if isinstance(val, bool):
            violations.append(
                ConstraintViolation(
                    code="INVALID_PARAMETER_TYPE",
                    parameter=field_name,
                    severity=SeverityLevel.ERROR,
                    unit=unit,
                    message=f"{field_name} cannot be a boolean value ({val!r}).",
                )
            )
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            violations.append(
                ConstraintViolation(
                    code="NON_NUMERIC_DIMENSION",
                    parameter=field_name,
                    severity=SeverityLevel.ERROR,
                    unit=unit,
                    message=f"{field_name} must be numeric, got {val!r}.",
                )
            )
            continue
        if not math.isfinite(num) or num <= 0.0:
            violations.append(
                ConstraintViolation(
                    code="NON_POSITIVE_DIMENSION",
                    parameter=field_name,
                    severity=SeverityLevel.ERROR,
                    actual_value=num if math.isfinite(num) else None,
                    limit_value=0.0,
                    unit=unit,
                    message=f"{field_name} must be finite and strictly positive (> 0), got {val!r}.",
                )
            )
        else:
            numeric_vals[field_name] = num

    ae = numeric_vals.get("cutting_width_mm")
    diameter = numeric_vals.get("tool_diameter_mm")
    if ae is not None and diameter is not None and ae > diameter:
        violations.append(
            ConstraintViolation(
                code="RADIAL_WIDTH_EXCEEDS_TOOL_DIAMETER",
                parameter="cutting_width_mm",
                severity=SeverityLevel.ERROR,
                actual_value=ae,
                limit_value=diameter,
                unit="mm",
                margin=diameter - ae,
                message=(
                    f"Radial cutting width ({ae} mm) exceeds tool diameter ({diameter} mm), "
                    "which is physically impossible in a single milling pass."
                ),
            )
        )
    return violations


def _check_positive_config_dimensions(config: MachiningInput) -> list[ConstraintViolation]:
    """Defensive verification of positive operating/cutting dimensions on a validated model."""
    checks = (
        ("spindle_speed_rpm", config.spindle_speed_rpm, "RPM"),
        ("feed_rate_mm_min", config.feed_rate_mm_min, "mm/min"),
        ("cutting_depth_mm", config.cutting_depth_mm, "mm"),
        ("cutting_width_mm", config.cutting_width_mm, "mm"),
        ("tool_diameter_mm", config.tool_diameter_mm, "mm"),
        ("number_of_flutes", float(config.number_of_flutes), "flutes"),
    )
    violations: list[ConstraintViolation] = []
    for name, value, unit in checks:
        if not math.isfinite(value) or value <= 0.0:
            violations.append(
                ConstraintViolation(
                    code="NON_POSITIVE_DIMENSION",
                    parameter=name,
                    severity=SeverityLevel.ERROR,
                    actual_value=value if math.isfinite(value) else None,
                    limit_value=0.0,
                    unit=unit,
                    message=f"{name} must be strictly positive (> 0), got {value}.",
                )
            )
    if config.cutting_width_mm > config.tool_diameter_mm:
        violations.append(
            ConstraintViolation(
                code="RADIAL_WIDTH_EXCEEDS_TOOL_DIAMETER",
                parameter="cutting_width_mm",
                severity=SeverityLevel.ERROR,
                actual_value=config.cutting_width_mm,
                limit_value=config.tool_diameter_mm,
                unit="mm",
                margin=config.tool_diameter_mm - config.cutting_width_mm,
                message=(
                    f"Radial cutting width ({config.cutting_width_mm} mm) exceeds tool "
                    f"diameter ({config.tool_diameter_mm} mm)."
                ),
            )
        )
    return violations


def evaluate_constraints(
    config: MachiningInput,
    metrics: SimulationMetrics,
    constraints: MachineConstraints | None = None,
) -> ValidationReport:
    """Validate machine limits, tooling limits, geometry, and missing engineering parameters."""
    active_constraints, warnings = resolve_active_constraints(config, constraints)
    violations: list[ConstraintViolation] = _check_positive_config_dimensions(config)
    missing_params: list[MissingParameterInfo] = []

    # Table-driven upper-bound constraint checks: (code, param, actual, limit, unit, description)
    upper_checks: tuple[tuple[str, str, float | None, float | None, str, str], ...] = (
        (
            "MAX_SPINDLE_SPEED_EXCEEDED",
            "spindle_speed_rpm",
            config.spindle_speed_rpm,
            active_constraints.machine_max_spindle_speed_rpm,
            "RPM",
            "Commanded spindle speed exceeds machine maximum spindle speed rating.",
        ),
        (
            "MAX_FEED_RATE_EXCEEDED",
            "feed_rate_mm_min",
            config.feed_rate_mm_min,
            active_constraints.machine_max_feed_rate_mm_min,
            "mm/min",
            "Commanded feed rate exceeds machine maximum linear axis feed rate.",
        ),
        (
            "MAX_TOOL_CUTTING_SPEED_EXCEEDED",
            "cutting_speed_m_min",
            metrics.cutting_speed_m_min.value,
            active_constraints.tool_max_cutting_speed_m_min,
            "m/min",
            "Calculated surface cutting speed exceeds the tool's maximum cutting speed rating.",
        ),
        (
            "MAX_MACHINE_POWER_EXCEEDED",
            "spindle_power_kw",
            metrics.spindle_power_kw.value,
            active_constraints.machine_max_power_kw,
            "kW",
            "Estimated spindle cutting power exceeds the machine's rated spindle power.",
        ),
        (
            "MAX_FEED_PER_TOOTH_EXCEEDED",
            "feed_per_tooth_mm",
            metrics.feed_per_tooth_mm.value,
            active_constraints.tool_max_feed_per_tooth_mm,
            "mm/tooth",
            "Calculated feed per tooth exceeds the tool's maximum recommended chip load (risk of flute overload/breakage).",
        ),
        (
            "MAX_TOOL_FLUTE_DEPTH_EXCEEDED",
            "cutting_depth_mm",
            config.cutting_depth_mm,
            active_constraints.tool_flute_length_mm,
            "mm",
            "Axial cutting depth exceeds the tool's available flute cutting length (risk of shank rubbing).",
        ),
        (
            "CALIBRATED_THERMAL_POWER_EXCEEDED",
            "spindle_power_kw",
            metrics.spindle_power_kw.value,
            active_constraints.calibrated_thermal_power_limit_kw,
            "kW",
            "Estimated cutting power exceeds the calibrated thermal power limit for this setup.",
        ),
        (
            "CALIBRATED_CHATTER_DEPTH_EXCEEDED",
            "cutting_depth_mm",
            config.cutting_depth_mm,
            active_constraints.calibrated_chatter_depth_limit_mm,
            "mm",
            "Axial cutting depth exceeds the calibrated chatter stability limit.",
        ),
    )

    for code, param, actual, limit, unit, explanation in upper_checks:
        if (
            actual is not None
            and limit is not None
            and actual > limit
            and not math.isclose(actual, limit, rel_tol=1e-12, abs_tol=1e-12)
        ):
            violations.append(
                ConstraintViolation(
                    code=code,
                    parameter=param,
                    severity=SeverityLevel.ERROR,
                    actual_value=actual,
                    limit_value=limit,
                    unit=unit,
                    margin=limit - actual,
                    message=f"{explanation} ({actual:.4g} {unit} > {limit:.4g} {unit}).",
                )
            )

    # Table-driven lower-bound constraint checks
    lower_checks: tuple[tuple[str, str, float | None, float | None, str, str], ...] = (
        (
            "MIN_SPINDLE_SPEED_VIOLATED",
            "spindle_speed_rpm",
            config.spindle_speed_rpm,
            active_constraints.machine_min_spindle_speed_rpm,
            "RPM",
            "Commanded spindle speed is below the machine's minimum rated spindle speed.",
        ),
        (
            "MIN_FEED_PER_TOOTH_VIOLATED",
            "feed_per_tooth_mm",
            metrics.feed_per_tooth_mm.value,
            active_constraints.tool_min_feed_per_tooth_mm,
            "mm/tooth",
            "Calculated feed per tooth is below the tool's minimum recommended chip load (risk of rubbing, heat buildup, and work hardening).",
        ),
    )

    for code, param, actual, limit, unit, explanation in lower_checks:
        if (
            actual is not None
            and limit is not None
            and actual < limit
            and not math.isclose(actual, limit, rel_tol=1e-12, abs_tol=1e-12)
        ):
            violations.append(
                ConstraintViolation(
                    code=code,
                    parameter=param,
                    severity=SeverityLevel.ERROR,
                    actual_value=actual,
                    limit_value=limit,
                    unit=unit,
                    margin=actual - limit,
                    message=f"{explanation} ({actual:.4g} {unit} < {limit:.4g} {unit}).",
                )
            )

    # Special warning: machine_max_power_kw is known, but power could not be estimated
    if active_constraints.machine_max_power_kw is not None and metrics.spindle_power_kw.value is None:
        warnings.append(
            EngineeringWarning(
                code="POWER_LIMIT_UNVERIFIABLE",
                severity=SeverityLevel.WARNING,
                parameter="specific_cutting_energy_j_mm3",
                message=(
                    f"Machine max power limit ({active_constraints.machine_max_power_kw:.4g} kW) "
                    "is configured, but spindle cutting power cannot be verified because "
                    "specific_cutting_energy_j_mm3 is missing."
                ),
                recommendation="Provide documented specific_cutting_energy_j_mm3 for the workpiece/tool pair.",
            )
        )

    # Workpiece geometry checks
    if config.workpiece_depth_mm is not None and config.cutting_depth_mm > config.workpiece_depth_mm:
        warnings.append(
            EngineeringWarning(
                code="AXIAL_DEPTH_EXCEEDS_WORKPIECE_DEPTH",
                severity=SeverityLevel.WARNING,
                parameter="cutting_depth_mm",
                message=(
                    f"Axial cutting depth ({config.cutting_depth_mm:.4g} mm) exceeds workpiece "
                    f"depth ({config.workpiece_depth_mm:.4g} mm); cutter will extend below the stock."
                ),
                recommendation="Verify fixture/spoilboard clearance or adjust cutting_depth_mm.",
            )
        )
    if config.workpiece_width_mm is not None and config.cutting_width_mm > config.workpiece_width_mm:
        warnings.append(
            EngineeringWarning(
                code="RADIAL_WIDTH_EXCEEDS_WORKPIECE_WIDTH",
                severity=SeverityLevel.WARNING,
                parameter="cutting_width_mm",
                message=(
                    f"Radial cutting width ({config.cutting_width_mm:.4g} mm) exceeds workpiece "
                    f"width ({config.workpiece_width_mm:.4g} mm); actual radial engagement is capped by workpiece width."
                ),
                recommendation="Adjust cutting_width_mm to <= workpiece_width_mm for accurate MRR.",
            )
        )
    if math.isclose(config.cutting_width_mm, config.tool_diameter_mm, rel_tol=1e-9):
        warnings.append(
            EngineeringWarning(
                code="FULL_SLOTTING_ENGAGEMENT",
                severity=SeverityLevel.INFO,
                parameter="cutting_width_mm",
                message=(
                    "Full radial engagement (ae = D, 100% slotting) increases chip evacuation demand "
                    "and radial cutting force compared with partial stepover."
                ),
                recommendation="Ensure adequate chip evacuation and rigid workholding.",
            )
        )

    # Incomplete Taylor model warning
    if (config.taylor_constant_c is None) != (config.taylor_exponent_n is None):
        warnings.append(
            EngineeringWarning(
                code="INCOMPLETE_TAYLOR_CONSTANTS",
                severity=SeverityLevel.WARNING,
                parameter="taylor_constant_c / taylor_exponent_n",
                message="Both taylor_constant_c and taylor_exponent_n are required to estimate Taylor tool life.",
                recommendation="Supply both calibrated constants or leave both unset.",
            )
        )

    # Missing parameter tracking (checking resolved active constraints + config)
    for param_name, impact, affected in _MISSING_PARAMETER_CATALOG:
        val = (
            getattr(active_constraints, param_name)
            if hasattr(active_constraints, param_name)
            else getattr(config, param_name)
        )
        if val is None:
            missing_params.append(
                MissingParameterInfo(
                    parameter=param_name,
                    impact=impact,
                    affected_metrics=list(affected),
                )
            )

    if missing_params:
        missing_names = ", ".join(item.parameter for item in missing_params)
        warnings.append(
            EngineeringWarning(
                code="MISSING_ENGINEERING_PARAMETERS",
                severity=SeverityLevel.WARNING,
                parameter=None,
                message=(
                    f"Missing optional engineering parameters ({len(missing_params)}): "
                    f"{missing_names}. Dependent estimates or limit checks are marked unavailable."
                ),
                recommendation="Supply documented machine limits and material cutting energy when available.",
            )
        )

    # Explicit unmodelled physics notices
    if metrics.tool_wear_assessment.status == MetricStatus.UNAVAILABLE:
        warnings.append(
            EngineeringWarning(
                code="TOOL_WEAR_UNMODELLED",
                severity=SeverityLevel.INFO,
                parameter="taylor_constant_c",
                message=metrics.tool_wear_assessment.explanation,
            )
        )
    if metrics.thermal_risk_assessment.status == MetricStatus.UNAVAILABLE:
        warnings.append(
            EngineeringWarning(
                code="THERMAL_RISK_UNMODELLED",
                severity=SeverityLevel.INFO,
                parameter=None,
                message=metrics.thermal_risk_assessment.explanation,
            )
        )
    if metrics.vibration_risk_assessment.status == MetricStatus.UNAVAILABLE:
        warnings.append(
            EngineeringWarning(
                code="VIBRATION_RISK_UNMODELLED",
                severity=SeverityLevel.INFO,
                parameter=None,
                message=metrics.vibration_risk_assessment.explanation,
            )
        )

    return ValidationReport(
        schema_valid=True,
        is_feasible=len(violations) == 0,
        active_constraints=active_constraints,
        constraint_violations=violations,
        engineering_warnings=warnings,
        missing_parameters=missing_params,
        validation_errors=[],
    )


def validate_machine_configuration(
    input_data: MachiningInput | Mapping[str, Any],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a raw or typed CNC configuration and return a JSON-serializable report."""
    parsed_constraints: MachineConstraints | None = None
    if constraints is not None:
        try:
            parsed_constraints = (
                constraints
                if isinstance(constraints, MachineConstraints)
                else MachineConstraints.model_validate(constraints)
            )
        except ValidationError as exc:
            return {
                "schema_valid": False,
                "is_feasible": False,
                "validation_errors": [
                    {
                        "field": ".".join(str(loc) for loc in err["loc"]),
                        "message": err["msg"],
                        "type": err["type"],
                    }
                    for err in exc.errors()
                ],
                "constraint_violations": [],
                "engineering_warnings": [],
                "missing_parameters": [],
            }

    if isinstance(input_data, MachiningInput):
        config = input_data
    else:
        try:
            config = MachiningInput.model_validate(input_data)
        except ValidationError as exc:
            raw_violations = validate_raw_input_dimensions(input_data)
            return {
                "schema_valid": False,
                "is_feasible": False,
                "validation_errors": [
                    {
                        "field": ".".join(str(loc) for loc in err["loc"]),
                        "message": err["msg"],
                        "type": err["type"],
                    }
                    for err in exc.errors()
                ],
                "constraint_violations": [v.model_dump(mode="json") for v in raw_violations],
                "engineering_warnings": [
                    EngineeringWarning(
                        code="INVALID_CONFIGURATION_UNMODIFIED",
                        severity=SeverityLevel.ERROR,
                        message=(
                            "Input configuration failed validation; invalid values were preserved "
                            "as reported and never silently modified."
                        ),
                    ).model_dump(mode="json")
                ],
                "missing_parameters": [],
            }

    active_constraints, _ = resolve_active_constraints(config, parsed_constraints)
    metrics = compute_all_metrics(config, active_constraints=active_constraints)
    report = evaluate_constraints(config, metrics, constraints=parsed_constraints)
    return report.model_dump(mode="json")
