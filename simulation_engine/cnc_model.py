"""Stateful 3-axis CNC Digital Twin representation managing baseline, current state, and constraints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from .constraints import resolve_active_constraints
from .schemas import (
    MachineConstraints,
    MachiningInput,
    SimulationResult,
    WhatIfSimulationResult,
)
from .simulator import run_single_simulation, run_what_if_simulation


class CNCdigitalTwin:
    """Virtual representation of a 3-axis CNC milling machine.

    Maintains an immutable baseline configuration alongside the active machine
    configuration and machine/tooling constraints, supporting non-destructive
    what-if simulation and reset-to-baseline workflows.
    """

    def __init__(
        self,
        baseline_config: MachiningInput | Mapping[str, Any],
        constraints: MachineConstraints | Mapping[str, Any] | None = None,
    ) -> None:
        validated_baseline = (
            baseline_config
            if isinstance(baseline_config, MachiningInput)
            else MachiningInput.model_validate(dict(baseline_config))
        )
        self._baseline_config: MachiningInput = validated_baseline.model_copy(deep=True)
        self._current_config: MachiningInput = validated_baseline.model_copy(deep=True)

        if constraints is None:
            self._constraints = MachineConstraints.from_machining_input(self._baseline_config)
        else:
            parsed_constraints = (
                constraints
                if isinstance(constraints, MachineConstraints)
                else MachineConstraints.model_validate(dict(constraints))
            )
            resolved, _ = resolve_active_constraints(self._baseline_config, parsed_constraints)
            self._constraints = resolved

    @property
    def baseline_config(self) -> MachiningInput:
        """Return a copy of the preserved baseline configuration."""
        return self._baseline_config.model_copy(deep=True)

    @property
    def current_config(self) -> MachiningInput:
        """Return a copy of the active current machine configuration."""
        return self._current_config.model_copy(deep=True)

    @property
    def constraints(self) -> MachineConstraints:
        """Return a copy of the stored machine/tooling constraints."""
        return self._constraints.model_copy(deep=True)

    def run_baseline_simulation(self) -> SimulationResult:
        """Simulate the stored baseline configuration under the twin's constraints."""
        return run_single_simulation(self._baseline_config, constraints=self._constraints)

    def simulate_current(self) -> SimulationResult:
        """Simulate the active current configuration under the twin's constraints."""
        return run_single_simulation(self._current_config, constraints=self._constraints)

    def evaluate_what_if(
        self,
        proposed_config: MachiningInput | Mapping[str, Any],
    ) -> WhatIfSimulationResult:
        """Evaluate a proposed configuration against baseline without modifying baseline or current state."""
        return run_what_if_simulation(
            baseline_config=self._baseline_config,
            proposed_config=proposed_config,
            constraints=self._constraints,
        )

    def build_proposed_configuration(
        self,
        *,
        base: Literal["baseline", "current"] = "baseline",
        **parameter_overrides: Any,
    ) -> MachiningInput:
        """Construct and validate a proposed MachiningInput by overriding fields on baseline or current."""
        source = self._baseline_config if base == "baseline" else self._current_config
        merged_dict = source.model_dump()
        merged_dict.update(parameter_overrides)
        return MachiningInput.model_validate(merged_dict)

    def propose_parameters(
        self,
        *,
        apply: bool = False,
        base: Literal["baseline", "current"] = "baseline",
        **parameter_overrides: Any,
    ) -> WhatIfSimulationResult:
        """Evaluate parameter changes relative to baseline, optionally updating current_config.

        The baseline configuration is never modified.
        """
        proposed = self.build_proposed_configuration(base=base, **parameter_overrides)
        result = self.evaluate_what_if(proposed)
        if apply:
            self._current_config = proposed.model_copy(deep=True)
        return result

    def apply_configuration(
        self,
        new_config: MachiningInput | Mapping[str, Any],
    ) -> SimulationResult:
        """Accept and store a new current configuration without modifying the baseline."""
        validated = (
            new_config
            if isinstance(new_config, MachiningInput)
            else MachiningInput.model_validate(dict(new_config))
        )
        self._current_config = validated.model_copy(deep=True)
        return self.simulate_current()

    def compare_current_to_baseline(self) -> WhatIfSimulationResult:
        """Compare the active current configuration against the preserved baseline."""
        return run_what_if_simulation(
            baseline_config=self._baseline_config,
            proposed_config=self._current_config,
            constraints=self._constraints,
        )

    def reset_to_baseline(self) -> MachiningInput:
        """Reset current_config back to a fresh copy of the baseline configuration."""
        self._current_config = self._baseline_config.model_copy(deep=True)
        return self.current_config

    def update_constraints(
        self,
        constraints: MachineConstraints | Mapping[str, Any],
    ) -> MachineConstraints:
        """Replace the stored machine/tooling constraints with a validated new constraint set."""
        validated = (
            constraints
            if isinstance(constraints, MachineConstraints)
            else MachineConstraints.model_validate(dict(constraints))
        )
        self._constraints = validated.model_copy(deep=True)
        return self.constraints


# Convenience PascalCase alias while keeping CNCdigitalTwin as the canonical class name
CNCDigitalTwin = CNCdigitalTwin
