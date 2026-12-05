"""Deterministic CNC milling engineering equations and conditional model estimates."""

from __future__ import annotations

import math

import numpy as np

from .schemas import (
    MachineConstraints,
    MachiningInput,
    MetricStatus,
    MetricValue,
    RiskAssessment,
    SimulationMetrics,
    ValueOrigin,
)


def _ensure_positive(value: float, name: str) -> float:
    """Validate that a numeric operand is finite and strictly positive."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive (> 0), got {value!r}.")
    return numeric


def calculate_cutting_speed_m_min(tool_diameter_mm: float, spindle_speed_rpm: float) -> float:
    """Calculate surface cutting speed Vc in m/min: Vc = (pi * D * N) / 1000."""
    diameter = _ensure_positive(tool_diameter_mm, "tool_diameter_mm")
    rpm = _ensure_positive(spindle_speed_rpm, "spindle_speed_rpm")
    return float((np.pi * diameter * rpm) / 1000.0)


def calculate_cutting_speed_m_s(cutting_speed_m_min: float) -> float:
    """Convert surface cutting speed from m/min to m/s."""
    vc = _ensure_positive(cutting_speed_m_min, "cutting_speed_m_min")
    return float(vc / 60.0)


def calculate_feed_per_tooth_mm(
    feed_rate_mm_min: float,
    spindle_speed_rpm: float,
    number_of_flutes: int,
) -> float:
    """Calculate chip load / feed per tooth fz in mm/tooth: fz = F / (N * Z)."""
    feed = _ensure_positive(feed_rate_mm_min, "feed_rate_mm_min")
    rpm = _ensure_positive(spindle_speed_rpm, "spindle_speed_rpm")
    if isinstance(number_of_flutes, bool) or int(number_of_flutes) < 1:
        raise ValueError(f"number_of_flutes must be an integer >= 1, got {number_of_flutes!r}.")
    flutes = int(number_of_flutes)
    return float(feed / (rpm * flutes))


def calculate_material_removal_rate_mm3_min(
    cutting_depth_mm: float,
    cutting_width_mm: float,
    feed_rate_mm_min: float,
) -> float:
    """Calculate simplified milling MRR in mm^3/min: MRR = ap * ae * F."""
    ap = _ensure_positive(cutting_depth_mm, "cutting_depth_mm")
    ae = _ensure_positive(cutting_width_mm, "cutting_width_mm")
    feed = _ensure_positive(feed_rate_mm_min, "feed_rate_mm_min")
    return float(ap * ae * feed)


def calculate_machining_time_minutes(path_length_mm: float, feed_rate_mm_min: float) -> float:
    """Calculate straight cutting path machining time in minutes: T = L / F."""
    length = _ensure_positive(path_length_mm, "path_length_mm")
    feed = _ensure_positive(feed_rate_mm_min, "feed_rate_mm_min")
    return float(length / feed)


def calculate_workpiece_volume_mm3(
    length_mm: float,
    width_mm: float,
    depth_mm: float,
) -> float:
    """Calculate rectangular stock workpiece volume in mm^3: V = L * W * D."""
    length = _ensure_positive(length_mm, "workpiece_length_mm")
    width = _ensure_positive(width_mm, "workpiece_width_mm")
    depth = _ensure_positive(depth_mm, "workpiece_depth_mm")
    return float(length * width * depth)


def calculate_idealized_material_removal_time_min(
    workpiece_volume_mm3: float,
    mrr_mm3_min: float,
) -> float:
    """Calculate idealized material-removal time in minutes: T = Volume / MRR."""
    volume = _ensure_positive(workpiece_volume_mm3, "workpiece_volume_mm3")
    mrr = _ensure_positive(mrr_mm3_min, "mrr_mm3_min")
    return float(volume / mrr)


def estimate_spindle_power_w(
    mrr_mm3_s: float,
    specific_cutting_energy_j_mm3: float,
) -> float:
    """Estimate cutting spindle power in Watts: Power (W) = MRR (mm^3/s) * uc (J/mm^3)."""
    mrr_s = _ensure_positive(mrr_mm3_s, "mrr_mm3_s")
    uc = _ensure_positive(specific_cutting_energy_j_mm3, "specific_cutting_energy_j_mm3")
    return float(mrr_s * uc)


def estimate_tangential_cutting_force_n(
    power_w: float,
    cutting_speed_m_s: float,
) -> float:
    """Estimate tangential cutting force in Newtons: Ft = Power (W) / Vc (m/s)."""
    power = _ensure_positive(power_w, "power_w")
    vc_s = _ensure_positive(cutting_speed_m_s, "cutting_speed_m_s")
    return float(power / vc_s)


def estimate_spindle_torque_nm(
    power_w: float,
    spindle_speed_rpm: float,
) -> float:
    """Estimate spindle cutting torque in N*m: T = P / omega, omega = 2 * pi * N / 60."""
    power = _ensure_positive(power_w, "power_w")
    rpm = _ensure_positive(spindle_speed_rpm, "spindle_speed_rpm")
    omega_rad_s = float((2.0 * np.pi * rpm) / 60.0)
    return float(power / omega_rad_s)


def estimate_taylor_tool_life_min(
    cutting_speed_m_min: float,
    taylor_constant_c: float,
    taylor_exponent_n: float,
) -> float:
    """Estimate tool life in minutes using Taylor's equation: T = (C / Vc)^(1 / n)."""
    vc = _ensure_positive(cutting_speed_m_min, "cutting_speed_m_min")
    c_val = _ensure_positive(taylor_constant_c, "taylor_constant_c")
    n_val = _ensure_positive(taylor_exponent_n, "taylor_exponent_n")
    if n_val >= 1.0:
        raise ValueError(f"taylor_exponent_n must be < 1.0, got {n_val}.")
    return float((c_val / vc) ** (1.0 / n_val))


def _available_metric(
    *,
    name: str,
    value: float,
    unit: str,
    origin: ValueOrigin,
    formula: str,
    assumptions: list[str] | None = None,
    notes: str | None = None,
) -> MetricValue:
    return MetricValue(
        name=name,
        value=float(value),
        unit=unit,
        origin=origin,
        status=MetricStatus.AVAILABLE,
        formula=formula,
        assumptions=assumptions or [],
        missing_inputs=[],
        notes=notes,
    )


def _unknown_metric(
    *,
    name: str,
    unit: str,
    formula: str | None,
    missing_inputs: list[str],
    notes: str,
) -> MetricValue:
    return MetricValue(
        name=name,
        value=None,
        unit=unit,
        origin=ValueOrigin.UNKNOWN,
        status=MetricStatus.UNAVAILABLE,
        formula=formula,
        assumptions=[],
        missing_inputs=missing_inputs,
        notes=notes,
    )


def _compute_time_metrics(
    config: MachiningInput,
    mrr_mm3_min: float,
) -> dict[str, MetricValue]:
    """Compute straight-path, single-pass length, volume, and idealized removal times."""
    if config.cutting_path_length_mm is not None:
        path_min = calculate_machining_time_minutes(
            config.cutting_path_length_mm,
            config.feed_rate_mm_min,
        )
        straight_min = _available_metric(
            name="Straight-Path Machining Time",
            value=path_min,
            unit="min",
            origin=ValueOrigin.CALCULATED,
            formula="T = L / F",
            assumptions=[
                "Constant feed rate along specified straight cutting path length",
                "Excludes axis acceleration/deceleration, rapid positioning, and tool changes",
            ],
        )
        straight_sec = _available_metric(
            name="Straight-Path Machining Time (Seconds)",
            value=path_min * 60.0,
            unit="s",
            origin=ValueOrigin.CALCULATED,
            formula="T_s = (L / F) * 60",
            assumptions=straight_min.assumptions,
        )
    else:
        straight_min = _unknown_metric(
            name="Straight-Path Machining Time",
            unit="min",
            formula="T = L / F",
            missing_inputs=["cutting_path_length_mm"],
            notes="Explicit cutting_path_length_mm was not supplied.",
        )
        straight_sec = _unknown_metric(
            name="Straight-Path Machining Time (Seconds)",
            unit="s",
            formula="T_s = (L / F) * 60",
            missing_inputs=["cutting_path_length_mm"],
            notes="Explicit cutting_path_length_mm was not supplied.",
        )

    if config.workpiece_length_mm is not None:
        pass_min = calculate_machining_time_minutes(
            config.workpiece_length_mm,
            config.feed_rate_mm_min,
        )
        single_pass_assumptions = [
            "Assumes straight cutting path length equals workpiece_length_mm for one pass",
            "Excludes tool approach/overtravel clearance, stepover passes, and rapid moves",
        ]
        pass_min_metric = _available_metric(
            name="Single-Pass Workpiece-Length Time",
            value=pass_min,
            unit="min",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T_pass = workpiece_length_mm / F",
            assumptions=single_pass_assumptions,
            notes="Simplified single-pass estimate across workpiece_length_mm; not total cycle time.",
        )
        pass_sec_metric = _available_metric(
            name="Single-Pass Workpiece-Length Time (Seconds)",
            value=pass_min * 60.0,
            unit="s",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T_pass_s = (workpiece_length_mm / F) * 60",
            assumptions=single_pass_assumptions,
            notes="Simplified single-pass estimate across workpiece_length_mm; not total cycle time.",
        )
    else:
        pass_min_metric = _unknown_metric(
            name="Single-Pass Workpiece-Length Time",
            unit="min",
            formula="T_pass = workpiece_length_mm / F",
            missing_inputs=["workpiece_length_mm"],
            notes="workpiece_length_mm was not supplied.",
        )
        pass_sec_metric = _unknown_metric(
            name="Single-Pass Workpiece-Length Time (Seconds)",
            unit="s",
            formula="T_pass_s = (workpiece_length_mm / F) * 60",
            missing_inputs=["workpiece_length_mm"],
            notes="workpiece_length_mm was not supplied.",
        )

    missing_vol_dims = [
        name
        for name, val in (
            ("workpiece_length_mm", config.workpiece_length_mm),
            ("workpiece_width_mm", config.workpiece_width_mm),
            ("workpiece_depth_mm", config.workpiece_depth_mm),
        )
        if val is None
    ]
    if not missing_vol_dims:
        volume = calculate_workpiece_volume_mm3(
            config.workpiece_length_mm,  # type: ignore[arg-type]
            config.workpiece_width_mm,  # type: ignore[arg-type]
            config.workpiece_depth_mm,  # type: ignore[arg-type]
        )
        ideal_min = calculate_idealized_material_removal_time_min(volume, mrr_mm3_min)
        ideal_assumptions = [
            "Assumes 100% of rectangular stock volume is removed at constant MRR = ap * ae * F",
            "Idealized estimate only — excludes rapid positioning, air cutting, stepover overlap, tool changes, and acceleration/deceleration",
        ]
        volume_metric = _available_metric(
            name="Workpiece Envelope Volume",
            value=volume,
            unit="mm^3",
            origin=ValueOrigin.CALCULATED,
            formula="V = L_w * W_w * D_w",
            assumptions=["Rectangular prismatic stock geometry"],
        )
        ideal_min_metric = _available_metric(
            name="Idealized Material-Removal Time",
            value=ideal_min,
            unit="min",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T_ideal = Workpiece_Volume / MRR",
            assumptions=ideal_assumptions,
            notes="Idealized estimate, NOT a complete CNC cycle-time prediction.",
        )
        ideal_sec_metric = _available_metric(
            name="Idealized Material-Removal Time (Seconds)",
            value=ideal_min * 60.0,
            unit="s",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T_ideal_s = (Workpiece_Volume / MRR) * 60",
            assumptions=ideal_assumptions,
            notes="Idealized estimate, NOT a complete CNC cycle-time prediction.",
        )
    else:
        volume_metric = _unknown_metric(
            name="Workpiece Envelope Volume",
            unit="mm^3",
            formula="V = L_w * W_w * D_w",
            missing_inputs=missing_vol_dims,
            notes="Complete workpiece volume requires length, width, and depth.",
        )
        ideal_min_metric = _unknown_metric(
            name="Idealized Material-Removal Time",
            unit="min",
            formula="T_ideal = Workpiece_Volume / MRR",
            missing_inputs=missing_vol_dims,
            notes="Complete workpiece dimensions are required to estimate idealized removal time.",
        )
        ideal_sec_metric = _unknown_metric(
            name="Idealized Material-Removal Time (Seconds)",
            unit="s",
            formula="T_ideal_s = (Workpiece_Volume / MRR) * 60",
            missing_inputs=missing_vol_dims,
            notes="Complete workpiece dimensions are required to estimate idealized removal time.",
        )

    return {
        "straight_path_machining_time_min": straight_min,
        "straight_path_machining_time_sec": straight_sec,
        "single_pass_workpiece_length_time_min": pass_min_metric,
        "single_pass_workpiece_length_time_sec": pass_sec_metric,
        "workpiece_volume_mm3": volume_metric,
        "idealized_material_removal_time_min": ideal_min_metric,
        "idealized_material_removal_time_sec": ideal_sec_metric,
    }


def _compute_power_and_force_metrics(
    config: MachiningInput,
    mrr_mm3_s: float,
    cutting_speed_m_s: float,
) -> dict[str, MetricValue]:
    """Estimate spindle cutting power, tangential force, and torque when uc is supplied."""
    uc = config.specific_cutting_energy_j_mm3
    if uc is None:
        return {
            "spindle_power_w": _unknown_metric(
                name="Estimated Cutting Power",
                unit="W",
                formula="P = MRR_mm3_s * uc",
                missing_inputs=["specific_cutting_energy_j_mm3"],
                notes="Specific cutting energy (uc) not supplied; cutting power cannot be estimated without inventing material constants.",
            ),
            "spindle_power_kw": _unknown_metric(
                name="Estimated Cutting Power (kW)",
                unit="kW",
                formula="P_kW = (MRR_mm3_s * uc) / 1000",
                missing_inputs=["specific_cutting_energy_j_mm3"],
                notes="Specific cutting energy (uc) not supplied; cutting power cannot be estimated.",
            ),
            "electrical_spindle_input_power_kw": _unknown_metric(
                name="Estimated Spindle Drive Input Power",
                unit="kW",
                formula="P_elec_kW = P_kW / spindle_drive_efficiency",
                missing_inputs=["specific_cutting_energy_j_mm3", "spindle_drive_efficiency"],
                notes="Requires both specific_cutting_energy_j_mm3 and spindle_drive_efficiency.",
            ),
            "tangential_cutting_force_n": _unknown_metric(
                name="Estimated Tangential Cutting Force",
                unit="N",
                formula="Ft = P_W / Vc_m_s",
                missing_inputs=["specific_cutting_energy_j_mm3"],
                notes="Cutting power is required to estimate tangential force; omitted because uc is missing.",
            ),
            "spindle_torque_nm": _unknown_metric(
                name="Estimated Spindle Cutting Torque",
                unit="N*m",
                formula="T = P_W / (2 * pi * N / 60)",
                missing_inputs=["specific_cutting_energy_j_mm3"],
                notes="Cutting power is required to estimate spindle torque; omitted because uc is missing.",
            ),
        }

    power_w = estimate_spindle_power_w(mrr_mm3_s, uc)
    power_kw = power_w / 1000.0
    force_n = estimate_tangential_cutting_force_n(power_w, cutting_speed_m_s)
    torque_nm = estimate_spindle_torque_nm(power_w, config.spindle_speed_rpm)

    power_assumptions = [
        "Uses user-supplied constant specific cutting energy uc without chip-thickness size effect adjustment",
        "Represents net mechanical cutting power at the cutting zone (excludes spindle bearing/motor losses unless spindle_drive_efficiency is supplied)",
    ]
    force_assumptions = [
        "Average tangential cutting force derived from cutting power and surface speed",
        "Does not resolve instantaneous tooth-passing variation, radial force, axial force, or helix angle effects",
    ]

    if config.spindle_drive_efficiency is not None:
        elec_power_kw = _available_metric(
            name="Estimated Spindle Drive Input Power",
            value=power_kw / config.spindle_drive_efficiency,
            unit="kW",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="P_elec_kW = P_kW / eta",
            assumptions=[
                f"Uses supplied spindle_drive_efficiency = {config.spindle_drive_efficiency:.4g}",
                "Excludes idle spindle no-load tare power",
            ],
        )
    else:
        elec_power_kw = _unknown_metric(
            name="Estimated Spindle Drive Input Power",
            unit="kW",
            formula="P_elec_kW = P_kW / spindle_drive_efficiency",
            missing_inputs=["spindle_drive_efficiency"],
            notes="spindle_drive_efficiency not supplied; only net cutting power at the tool is estimated.",
        )

    return {
        "spindle_power_w": _available_metric(
            name="Estimated Cutting Power",
            value=power_w,
            unit="W",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="P = MRR_mm3_s * uc",
            assumptions=power_assumptions,
        ),
        "spindle_power_kw": _available_metric(
            name="Estimated Cutting Power (kW)",
            value=power_kw,
            unit="kW",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="P_kW = (MRR_mm3_s * uc) / 1000",
            assumptions=power_assumptions,
        ),
        "electrical_spindle_input_power_kw": elec_power_kw,
        "tangential_cutting_force_n": _available_metric(
            name="Estimated Tangential Cutting Force",
            value=force_n,
            unit="N",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="Ft = P_W / Vc_m_s",
            assumptions=force_assumptions,
        ),
        "spindle_torque_nm": _available_metric(
            name="Estimated Spindle Cutting Torque",
            value=torque_nm,
            unit="N*m",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T = P_W / (2 * pi * N / 60)",
            assumptions=power_assumptions,
        ),
    }


def _compute_conditional_assessments(
    config: MachiningInput,
    cutting_speed_m_min: float,
    spindle_power_kw: float | None,
    active_constraints: MachineConstraints | None,
) -> tuple[MetricValue, RiskAssessment, RiskAssessment, RiskAssessment]:
    """Evaluate tool wear, thermal risk, and vibration risk ONLY when validated inputs exist."""
    # 1. Tool-wear / Taylor tool life
    if config.taylor_constant_c is not None and config.taylor_exponent_n is not None:
        tool_life_min = estimate_taylor_tool_life_min(
            cutting_speed_m_min,
            config.taylor_constant_c,
            config.taylor_exponent_n,
        )
        taylor_metric = _available_metric(
            name="Taylor Tool-Life Estimate",
            value=tool_life_min,
            unit="min",
            origin=ValueOrigin.MODEL_ESTIMATE,
            formula="T_life = (C / Vc)^(1 / n)",
            assumptions=[
                f"Uses user-supplied calibrated Taylor constants C={config.taylor_constant_c}, n={config.taylor_exponent_n}",
                "Valid only within the calibrated cutting-speed, feed, depth, and coolant envelope",
            ],
            notes="Empirical Taylor model estimate; flank-wear progression is not resolved dynamically.",
        )
        wear_assessment = RiskAssessment(
            phenomenon="tool_wear",
            status=MetricStatus.AVAILABLE,
            origin=ValueOrigin.MODEL_ESTIMATE,
            risk_level="modelled_taylor_estimate",
            predicted=True,
            model_used="Taylor Tool-Life Model: Vc * T^n = C",
            estimated_value=tool_life_min,
            unit="min",
            required_inputs=[],
            explanation=(
                f"Estimated tool life is {tool_life_min:.2f} min using user-supplied Taylor "
                f"constants (C={config.taylor_constant_c}, n={config.taylor_exponent_n}). "
                "Real tool wear also depends on chip load, engagement shock, and coolant."
            ),
        )
    else:
        missing_taylor = [
            name
            for name, val in (
                ("taylor_constant_c", config.taylor_constant_c),
                ("taylor_exponent_n", config.taylor_exponent_n),
            )
            if val is None
        ]
        taylor_metric = _unknown_metric(
            name="Taylor Tool-Life Estimate",
            unit="min",
            formula="T_life = (C / Vc)^(1 / n)",
            missing_inputs=missing_taylor,
            notes="Validated Taylor tool-life constants (C, n) not supplied.",
        )
        wear_assessment = RiskAssessment(
            phenomenon="tool_wear",
            status=MetricStatus.UNAVAILABLE,
            origin=ValueOrigin.UNKNOWN,
            risk_level="unknown (unmodelled)",
            predicted=False,
            model_used=None,
            estimated_value=None,
            unit="min",
            required_inputs=missing_taylor,
            explanation=(
                "Tool wear / tool life is NOT predicted because no validated wear model or "
                "calibrated Taylor constants (taylor_constant_c, taylor_exponent_n) were supplied."
            ),
        )

    # 2. Thermal risk (threshold load check only when calibrated thermal power limit is supplied)
    thermal_limit_kw = config.calibrated_thermal_power_limit_kw
    if (
        thermal_limit_kw is None
        and active_constraints is not None
        and active_constraints.calibrated_thermal_power_limit_kw is not None
    ):
        thermal_limit_kw = active_constraints.calibrated_thermal_power_limit_kw

    if thermal_limit_kw is not None and spindle_power_kw is not None:
        load_ratio = spindle_power_kw / thermal_limit_kw
        level = "elevated" if load_ratio > 1.0 else ("moderate" if load_ratio >= 0.8 else "within_calibrated_limit")
        thermal_assessment = RiskAssessment(
            phenomenon="thermal_risk",
            status=MetricStatus.AVAILABLE,
            origin=ValueOrigin.MODEL_ESTIMATE,
            risk_level=level,
            predicted=True,
            model_used="Calibrated cutting-power thermal threshold check (P_cut / P_thermal_limit)",
            estimated_value=load_ratio,
            unit="ratio",
            required_inputs=[],
            explanation=(
                f"Cutting power ({spindle_power_kw:.4f} kW) is {load_ratio * 100.0:.1f}% of the "
                f"calibrated thermal power limit ({thermal_limit_kw:.4f} kW). "
                "Absolute tool-chip interface temperature (deg C) is not modelled."
            ),
        )
    else:
        req_thermal = []
        if spindle_power_kw is None:
            req_thermal.append("specific_cutting_energy_j_mm3")
        if thermal_limit_kw is None:
            req_thermal.append("calibrated_thermal_power_limit_kw (or calibrated thermal/FEM model)")
        thermal_assessment = RiskAssessment(
            phenomenon="thermal_risk",
            status=MetricStatus.UNAVAILABLE,
            origin=ValueOrigin.UNKNOWN,
            risk_level="unknown (unmodelled)",
            predicted=False,
            model_used=None,
            estimated_value=None,
            unit=None,
            required_inputs=req_thermal,
            explanation=(
                "Thermal risk and cutting temperature are unmodelled: accurate prediction requires "
                "calibrated heat-partition coefficients, coolant conditions, thermal boundary "
                "calibration, or a calibrated thermal power limit."
            ),
        )

    # 3. Vibration / chatter risk (threshold check only when calibrated chatter limit is supplied)
    chatter_limit_mm = config.calibrated_chatter_depth_limit_mm
    if (
        chatter_limit_mm is None
        and active_constraints is not None
        and active_constraints.calibrated_chatter_depth_limit_mm is not None
    ):
        chatter_limit_mm = active_constraints.calibrated_chatter_depth_limit_mm

    if chatter_limit_mm is not None:
        depth_ratio = config.cutting_depth_mm / chatter_limit_mm
        level = "chatter_risk_exceeded" if depth_ratio > 1.0 else ("marginal" if depth_ratio >= 0.85 else "within_calibrated_limit")
        vibration_assessment = RiskAssessment(
            phenomenon="vibration_risk",
            status=MetricStatus.AVAILABLE,
            origin=ValueOrigin.MODEL_ESTIMATE,
            risk_level=level,
            predicted=True,
            model_used="Calibrated axial stability-lobe limit check (ap / ap_crit)",
            estimated_value=depth_ratio,
            unit="ratio",
            required_inputs=[],
            explanation=(
                f"Axial depth ({config.cutting_depth_mm:.3f} mm) is {depth_ratio * 100.0:.1f}% of "
                f"the calibrated chatter depth limit ({chatter_limit_mm:.3f} mm). "
                "Dynamic vibration amplitude and frequency spectrum are not simulated."
            ),
        )
    else:
        vibration_assessment = RiskAssessment(
            phenomenon="vibration_risk",
            status=MetricStatus.UNAVAILABLE,
            origin=ValueOrigin.UNKNOWN,
            risk_level="unknown (unmodelled)",
            predicted=False,
            model_used=None,
            estimated_value=None,
            unit=None,
            required_inputs=[
                "machine_spindle_tool_FRF",
                "modal_stiffness_and_damping",
                "directional_cutting_force_coefficients",
                "calibrated_chatter_depth_limit_mm",
            ],
            explanation=(
                "Vibration and regenerative chatter risk are unmodelled: accurate prediction "
                "requires measured spindle-holder-tool Frequency Response Function (FRF), modal "
                "damping, cutting force coefficients, or a calibrated stability depth limit."
            ),
        )

    return taylor_metric, wear_assessment, thermal_assessment, vibration_assessment


def compute_all_metrics(
    config: MachiningInput,
    active_constraints: MachineConstraints | None = None,
) -> SimulationMetrics:
    """Compute all kinematic, removal-rate, time, power, force, and risk metrics."""
    vc_m_min = calculate_cutting_speed_m_min(config.tool_diameter_mm, config.spindle_speed_rpm)
    vc_m_s = calculate_cutting_speed_m_s(vc_m_min)
    fz_mm = calculate_feed_per_tooth_mm(
        config.feed_rate_mm_min,
        config.spindle_speed_rpm,
        config.number_of_flutes,
    )
    mrr_mm3_min = calculate_material_removal_rate_mm3_min(
        config.cutting_depth_mm,
        config.cutting_width_mm,
        config.feed_rate_mm_min,
    )
    mrr_mm3_s = mrr_mm3_min / 60.0
    mrr_cm3_min = mrr_mm3_min / 1000.0

    time_metrics = _compute_time_metrics(config, mrr_mm3_min)
    power_force_metrics = _compute_power_and_force_metrics(config, mrr_mm3_s, vc_m_s)
    taylor_metric, wear_assessment, thermal_assessment, vibration_assessment = (
        _compute_conditional_assessments(
            config=config,
            cutting_speed_m_min=vc_m_min,
            spindle_power_kw=power_force_metrics["spindle_power_kw"].value,
            active_constraints=active_constraints,
        )
    )

    mrr_assumptions = [
        "Simplified rectangular engagement model: MRR = ap * ae * F",
        "Assumes full, steady engagement without entry/exit ramps or cutter deflection",
    ]

    return SimulationMetrics(
        cutting_speed_m_min=_available_metric(
            name="Cutting Speed",
            value=vc_m_min,
            unit="m/min",
            origin=ValueOrigin.CALCULATED,
            formula="Vc = (pi * D * N) / 1000",
            assumptions=["Rigid nominal cutter diameter D"],
        ),
        cutting_speed_m_s=_available_metric(
            name="Cutting Speed (m/s)",
            value=vc_m_s,
            unit="m/s",
            origin=ValueOrigin.CALCULATED,
            formula="Vc_m_s = Vc / 60",
            assumptions=["Direct unit conversion of Vc from m/min to m/s"],
        ),
        feed_per_tooth_mm=_available_metric(
            name="Feed per Tooth (Chip Load)",
            value=fz_mm,
            unit="mm/tooth",
            origin=ValueOrigin.CALCULATED,
            formula="fz = F / (N * Z)",
            assumptions=["Uniform tooth spacing and negligible spindle runout"],
        ),
        material_removal_rate_mm3_min=_available_metric(
            name="Material Removal Rate",
            value=mrr_mm3_min,
            unit="mm^3/min",
            origin=ValueOrigin.CALCULATED,
            formula="MRR = ap * ae * F",
            assumptions=mrr_assumptions,
        ),
        material_removal_rate_mm3_s=_available_metric(
            name="Material Removal Rate (mm^3/s)",
            value=mrr_mm3_s,
            unit="mm^3/s",
            origin=ValueOrigin.CALCULATED,
            formula="MRR_s = (ap * ae * F) / 60",
            assumptions=mrr_assumptions,
        ),
        material_removal_rate_cm3_min=_available_metric(
            name="Material Removal Rate (cm^3/min)",
            value=mrr_cm3_min,
            unit="cm^3/min",
            origin=ValueOrigin.CALCULATED,
            formula="MRR_cm3 = (ap * ae * F) / 1000",
            assumptions=mrr_assumptions,
        ),
        straight_path_machining_time_min=time_metrics["straight_path_machining_time_min"],
        straight_path_machining_time_sec=time_metrics["straight_path_machining_time_sec"],
        single_pass_workpiece_length_time_min=time_metrics["single_pass_workpiece_length_time_min"],
        single_pass_workpiece_length_time_sec=time_metrics["single_pass_workpiece_length_time_sec"],
        workpiece_volume_mm3=time_metrics["workpiece_volume_mm3"],
        idealized_material_removal_time_min=time_metrics["idealized_material_removal_time_min"],
        idealized_material_removal_time_sec=time_metrics["idealized_material_removal_time_sec"],
        spindle_power_w=power_force_metrics["spindle_power_w"],
        spindle_power_kw=power_force_metrics["spindle_power_kw"],
        electrical_spindle_input_power_kw=power_force_metrics["electrical_spindle_input_power_kw"],
        tangential_cutting_force_n=power_force_metrics["tangential_cutting_force_n"],
        spindle_torque_nm=power_force_metrics["spindle_torque_nm"],
        taylor_tool_life_min=taylor_metric,
        tool_wear_assessment=wear_assessment,
        thermal_risk_assessment=thermal_assessment,
        vibration_risk_assessment=vibration_assessment,
    )
