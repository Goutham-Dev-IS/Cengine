"""Pydantic schemas and typed structures for the CNC TwinIQ simulation engine."""

from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)


def _validate_finite_positive_float(value: Any) -> float:
    """Validate that a numeric input is a finite, strictly positive float (rejecting booleans)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid numeric physical parameters.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a numeric value, got {value!r}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Numeric parameter must be finite, got {value!r}.")
    if numeric <= 0.0:
        raise ValueError(f"Physical parameter must be strictly positive (> 0), got {numeric}.")
    return numeric


def _validate_positive_int(value: Any) -> int:
    """Validate that a flute count is a strictly positive integer (rejecting booleans and decimals)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid integer parameters.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Integer parameter must be a whole number, got {value!r}.")
        value = int(value)
    elif not isinstance(value, int):
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Expected an integer value, got {value!r}.") from exc
        if not math.isfinite(parsed) or not parsed.is_integer():
            raise ValueError(f"Integer parameter must be a whole number, got {value!r}.")
        value = int(parsed)
    if value < 1:
        raise ValueError(f"Integer parameter must be >= 1, got {value}.")
    return value


def _validate_unit_interval_open_left(value: Any) -> float:
    """Validate efficiency values in (0, 1]."""
    numeric = _validate_finite_positive_float(value)
    if numeric > 1.0:
        raise ValueError(f"Efficiency must be in (0, 1], got {numeric}.")
    return numeric


def _validate_unit_interval_open(value: Any) -> float:
    """Validate empirical exponent values in (0, 1)."""
    numeric = _validate_finite_positive_float(value)
    if numeric >= 1.0:
        raise ValueError(f"Taylor exponent n must be strictly between 0 and 1, got {numeric}.")
    return numeric


PositiveFloat = Annotated[float, BeforeValidator(_validate_finite_positive_float)]
PositiveInt = Annotated[int, BeforeValidator(_validate_positive_int)]
EfficiencyFloat = Annotated[float, BeforeValidator(_validate_unit_interval_open_left)]
TaylorExponentFloat = Annotated[float, BeforeValidator(_validate_unit_interval_open)]


class ValueOrigin(str, Enum):
    """Distinguishes deterministic calculated values, model estimates, and unknown values."""

    CALCULATED = "calculated"
    MODEL_ESTIMATE = "model_estimate"
    UNKNOWN = "unknown"


class MetricStatus(str, Enum):
    """Availability status of a simulated metric or engineering assessment."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class SeverityLevel(str, Enum):
    """Severity classification for constraint violations and engineering warnings."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class MachiningInput(BaseModel):
    """Validated input parameters for a 3-axis CNC milling configuration.

    All physical dimensions, operating parameters, and optional machine/tool
    limits must be strictly positive and physically consistent.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    # Required operating & tooling parameters
    spindle_speed_rpm: PositiveFloat = Field(
        ...,
        description="Spindle rotational speed N in revolutions per minute (RPM).",
    )
    feed_rate_mm_min: PositiveFloat = Field(
        ...,
        description="Linear table feed rate F in mm/min.",
    )
    cutting_depth_mm: PositiveFloat = Field(
        ...,
        description="Axial depth of cut ap in mm.",
    )
    cutting_width_mm: PositiveFloat = Field(
        ...,
        description="Radial width of cut (stepover) ae in mm.",
    )
    tool_diameter_mm: PositiveFloat = Field(
        ...,
        description="Milling cutter diameter D in mm.",
    )
    number_of_flutes: PositiveInt = Field(
        ...,
        description="Number of cutting flutes/teeth Z on the tool.",
    )
    workpiece_material: str = Field(
        ...,
        min_length=1,
        description="Workpiece material name or specification (e.g., 'Aluminium').",
    )
    tool_material: str = Field(
        ...,
        min_length=1,
        description="Cutting tool substrate/material (e.g., 'Carbide').",
    )

    # Optional workpiece & cutting path geometry
    workpiece_length_mm: PositiveFloat | None = Field(
        default=None,
        description="Workpiece stock length in mm.",
    )
    workpiece_width_mm: PositiveFloat | None = Field(
        default=None,
        description="Workpiece stock width in mm.",
    )
    workpiece_depth_mm: PositiveFloat | None = Field(
        default=None,
        description="Workpiece stock depth/thickness in mm.",
    )
    cutting_path_length_mm: PositiveFloat | None = Field(
        default=None,
        description="Explicit straight cutting path length L in mm for T = L / F.",
    )

    # Optional cutting physics & efficiency parameters
    specific_cutting_energy_j_mm3: PositiveFloat | None = Field(
        default=None,
        description="Specific cutting energy uc in J/mm^3 when documented/known.",
    )
    spindle_drive_efficiency: EfficiencyFloat | None = Field(
        default=None,
        description="Optional mechanical/electrical spindle drive efficiency in (0, 1].",
    )

    # Optional machine & tool constraint limits
    machine_max_spindle_speed_rpm: PositiveFloat | None = Field(
        default=None,
        description="Maximum rated spindle speed of the CNC machine in RPM.",
    )
    machine_min_spindle_speed_rpm: PositiveFloat | None = Field(
        default=None,
        description="Minimum rated spindle speed of the CNC machine in RPM.",
    )
    machine_max_power_kw: PositiveFloat | None = Field(
        default=None,
        description="Maximum rated spindle power of the CNC machine in kW.",
    )
    machine_max_feed_rate_mm_min: PositiveFloat | None = Field(
        default=None,
        description="Maximum linear feed rate of the CNC machine axes in mm/min.",
    )
    tool_max_cutting_speed_m_min: PositiveFloat | None = Field(
        default=None,
        description="Maximum recommended surface cutting speed for the tool in m/min.",
    )
    tool_min_feed_per_tooth_mm: PositiveFloat | None = Field(
        default=None,
        description="Minimum recommended feed per tooth fz_min in mm/tooth.",
    )
    tool_max_feed_per_tooth_mm: PositiveFloat | None = Field(
        default=None,
        description="Maximum recommended feed per tooth fz_max in mm/tooth.",
    )
    tool_flute_length_mm: PositiveFloat | None = Field(
        default=None,
        description="Available cutting flute length of the tool in mm.",
    )

    # Optional validated empirical/calibrated model inputs (never defaulted or fabricated)
    taylor_constant_c: PositiveFloat | None = Field(
        default=None,
        description="Validated Taylor tool-life constant C (m/min for 1-minute tool life).",
    )
    taylor_exponent_n: TaylorExponentFloat | None = Field(
        default=None,
        description="Validated Taylor tool-life exponent n in (0, 1).",
    )
    calibrated_thermal_power_limit_kw: PositiveFloat | None = Field(
        default=None,
        description="Calibrated cutting-power thermal threshold in kW for this setup.",
    )
    calibrated_chatter_depth_limit_mm: PositiveFloat | None = Field(
        default=None,
        description="Calibrated critical axial depth of cut (chatter stability limit) in mm.",
    )

    @model_validator(mode="after")
    def validate_physical_consistency(self) -> MachiningInput:
        """Verify physical compatibility across coupled geometric and limit fields."""
        if self.cutting_width_mm > self.tool_diameter_mm:
            raise ValueError(
                f"Radial cutting width ({self.cutting_width_mm} mm) cannot exceed "
                f"tool diameter ({self.tool_diameter_mm} mm) in a single milling pass."
            )
        if (
            self.tool_min_feed_per_tooth_mm is not None
            and self.tool_max_feed_per_tooth_mm is not None
            and self.tool_min_feed_per_tooth_mm > self.tool_max_feed_per_tooth_mm
        ):
            raise ValueError(
                f"tool_min_feed_per_tooth_mm ({self.tool_min_feed_per_tooth_mm}) cannot "
                f"exceed tool_max_feed_per_tooth_mm ({self.tool_max_feed_per_tooth_mm})."
            )
        if (
            self.machine_min_spindle_speed_rpm is not None
            and self.machine_max_spindle_speed_rpm is not None
            and self.machine_min_spindle_speed_rpm > self.machine_max_spindle_speed_rpm
        ):
            raise ValueError(
                f"machine_min_spindle_speed_rpm ({self.machine_min_spindle_speed_rpm}) cannot "
                f"exceed machine_max_spindle_speed_rpm ({self.machine_max_spindle_speed_rpm})."
            )
        return self


class MachineConstraints(BaseModel):
    """Machine-tool and cutting-tool operating limits stored by the digital twin."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    machine_max_spindle_speed_rpm: PositiveFloat | None = None
    machine_min_spindle_speed_rpm: PositiveFloat | None = None
    machine_max_power_kw: PositiveFloat | None = None
    machine_max_feed_rate_mm_min: PositiveFloat | None = None
    tool_max_cutting_speed_m_min: PositiveFloat | None = None
    tool_min_feed_per_tooth_mm: PositiveFloat | None = None
    tool_max_feed_per_tooth_mm: PositiveFloat | None = None
    tool_flute_length_mm: PositiveFloat | None = None
    calibrated_thermal_power_limit_kw: PositiveFloat | None = None
    calibrated_chatter_depth_limit_mm: PositiveFloat | None = None

    @model_validator(mode="after")
    def validate_limit_ranges(self) -> MachineConstraints:
        """Ensure minimum limits never exceed maximum limits."""
        if (
            self.tool_min_feed_per_tooth_mm is not None
            and self.tool_max_feed_per_tooth_mm is not None
            and self.tool_min_feed_per_tooth_mm > self.tool_max_feed_per_tooth_mm
        ):
            raise ValueError(
                f"tool_min_feed_per_tooth_mm ({self.tool_min_feed_per_tooth_mm}) cannot "
                f"exceed tool_max_feed_per_tooth_mm ({self.tool_max_feed_per_tooth_mm})."
            )
        if (
            self.machine_min_spindle_speed_rpm is not None
            and self.machine_max_spindle_speed_rpm is not None
            and self.machine_min_spindle_speed_rpm > self.machine_max_spindle_speed_rpm
        ):
            raise ValueError(
                f"machine_min_spindle_speed_rpm ({self.machine_min_spindle_speed_rpm}) cannot "
                f"exceed machine_max_spindle_speed_rpm ({self.machine_max_spindle_speed_rpm})."
            )
        return self

    @classmethod
    def from_machining_input(cls, config: MachiningInput) -> MachineConstraints:
        """Extract constraint fields from a MachiningInput instance."""
        return cls(
            machine_max_spindle_speed_rpm=config.machine_max_spindle_speed_rpm,
            machine_min_spindle_speed_rpm=config.machine_min_spindle_speed_rpm,
            machine_max_power_kw=config.machine_max_power_kw,
            machine_max_feed_rate_mm_min=config.machine_max_feed_rate_mm_min,
            tool_max_cutting_speed_m_min=config.tool_max_cutting_speed_m_min,
            tool_min_feed_per_tooth_mm=config.tool_min_feed_per_tooth_mm,
            tool_max_feed_per_tooth_mm=config.tool_max_feed_per_tooth_mm,
            tool_flute_length_mm=config.tool_flute_length_mm,
            calibrated_thermal_power_limit_kw=config.calibrated_thermal_power_limit_kw,
            calibrated_chatter_depth_limit_mm=config.calibrated_chatter_depth_limit_mm,
        )


class MetricValue(BaseModel):
    """Structured engineering metric preserving value provenance and assumptions."""

    model_config = ConfigDict(frozen=True)

    name: str
    value: float | None = None
    unit: str
    origin: ValueOrigin
    status: MetricStatus
    formula: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    notes: str | None = None


class RiskAssessment(BaseModel):
    """Structured engineering assessment for wear, thermal, or vibration phenomena."""

    model_config = ConfigDict(frozen=True)

    phenomenon: Literal["tool_wear", "thermal_risk", "vibration_risk"]
    status: MetricStatus
    origin: ValueOrigin
    risk_level: str
    predicted: bool = False
    model_used: str | None = None
    estimated_value: float | None = None
    unit: str | None = None
    required_inputs: list[str] = Field(default_factory=list)
    explanation: str


class ConstraintViolation(BaseModel):
    """Represents a hard machine, tooling, or geometric constraint breach."""

    model_config = ConfigDict(frozen=True)

    code: str
    parameter: str
    severity: SeverityLevel = SeverityLevel.ERROR
    actual_value: float | None = None
    limit_value: float | None = None
    unit: str | None = None
    margin: float | None = None
    message: str


class EngineeringWarning(BaseModel):
    """Represents a non-blocking engineering caution, gap, or assumption notice."""

    model_config = ConfigDict(frozen=True)

    code: str
    severity: SeverityLevel = SeverityLevel.WARNING
    parameter: str | None = None
    message: str
    recommendation: str | None = None


class MissingParameterInfo(BaseModel):
    """Documents an unspecified optional engineering parameter and its impact."""

    model_config = ConfigDict(frozen=True)

    parameter: str
    impact: str
    affected_metrics: list[str] = Field(default_factory=list)


class SimulationMetrics(BaseModel):
    """Complete set of engineering metrics and conditional assessments for a run."""

    model_config = ConfigDict(frozen=True)

    cutting_speed_m_min: MetricValue
    cutting_speed_m_s: MetricValue
    feed_per_tooth_mm: MetricValue
    material_removal_rate_mm3_min: MetricValue
    material_removal_rate_mm3_s: MetricValue
    material_removal_rate_cm3_min: MetricValue
    straight_path_machining_time_min: MetricValue
    straight_path_machining_time_sec: MetricValue
    single_pass_workpiece_length_time_min: MetricValue
    single_pass_workpiece_length_time_sec: MetricValue
    workpiece_volume_mm3: MetricValue
    idealized_material_removal_time_min: MetricValue
    idealized_material_removal_time_sec: MetricValue
    spindle_power_w: MetricValue
    spindle_power_kw: MetricValue
    electrical_spindle_input_power_kw: MetricValue
    tangential_cutting_force_n: MetricValue
    spindle_torque_nm: MetricValue
    taylor_tool_life_min: MetricValue
    tool_wear_assessment: RiskAssessment
    thermal_risk_assessment: RiskAssessment
    vibration_risk_assessment: RiskAssessment


class ValidationReport(BaseModel):
    """Result of evaluating machine, tooling, geometric, and input completeness checks."""

    model_config = ConfigDict(frozen=True)

    schema_valid: bool = True
    is_feasible: bool
    active_constraints: MachineConstraints
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    engineering_warnings: list[EngineeringWarning] = Field(default_factory=list)
    missing_parameters: list[MissingParameterInfo] = Field(default_factory=list)
    validation_errors: list[dict[str, Any]] = Field(default_factory=list)


class SimulationResult(BaseModel):
    """Full output for a single CNC milling configuration simulation."""

    model_config = ConfigDict(frozen=True)

    input_configuration: MachiningInput
    active_constraints: MachineConstraints
    is_feasible: bool
    metrics: SimulationMetrics
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    engineering_warnings: list[EngineeringWarning] = Field(default_factory=list)
    missing_parameters: list[MissingParameterInfo] = Field(default_factory=list)
    value_classification_summary: dict[str, list[str]]
    unmodelled_phenomena_notice: str


class MetricDelta(BaseModel):
    """Absolute and percentage difference for a single metric between baseline and proposed."""

    model_config = ConfigDict(frozen=True)

    metric: str
    unit: str
    origin: str
    baseline_value: float | None = None
    proposed_value: float | None = None
    absolute_difference: float | None = None
    percentage_difference: float | None = None
    direction: Literal["increased", "decreased", "unchanged", "unavailable"]


class WhatIfSimulationResult(BaseModel):
    """Comparison between a baseline configuration and a proposed what-if configuration."""

    model_config = ConfigDict(frozen=True)

    baseline_configuration: MachiningInput
    proposed_configuration: MachiningInput
    active_constraints: MachineConstraints
    baseline_is_feasible: bool
    proposed_is_feasible: bool
    baseline_metrics: SimulationMetrics
    proposed_metrics: SimulationMetrics
    differences: dict[str, MetricDelta]
    constraint_violations: dict[str, list[ConstraintViolation]]
    engineering_warnings: dict[str, list[EngineeringWarning]]
    missing_parameters: dict[str, list[MissingParameterInfo]]
    unmodelled_phenomena_notice: str
