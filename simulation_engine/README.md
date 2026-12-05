# CNC TwinIQ – Simulation Engine

Engineering calculation, machine/tooling constraint validation, stateful digital twin (`CNCdigitalTwin`), and what-if scenario comparison engine for a 3-axis CNC milling machine.

## Architecture & Module Breakdown

- **`schemas.py`**: Strict Pydantic v2 models (`MachiningInput`, `MachineConstraints`, `MetricValue`, `RiskAssessment`, `SimulationResult`, `WhatIfSimulationResult`, `ValidationReport`). Enforces finite strictly positive operating/geometric inputs and physical consistency (e.g. `cutting_width_mm <= tool_diameter_mm`), while distinguishing `calculated`, `model_estimate`, and `unknown` outputs.
- **`calculations.py`**: Pure deterministic engineering equations (using Python/NumPy) for cutting speed, feed per tooth, simplified milling MRR, straight-path and idealized material-removal machining time, cutting power, tangential force, spindle torque, and conditional Taylor tool-life / calibrated thermal & chatter threshold assessments. Never fabricates missing parameters.
- **`constraints.py`**: Evaluates machine spindle speed, feed rate, tool cutting speed, spindle power, chip-load ($f_z$) window, flute length, positive dimensions, geometric warnings, and missing engineering parameters. Provides `validate_machine_configuration(input_data)`.
- **`simulator.py`**: Single-run and what-if comparison engine computing absolute and percentage differences across metrics, collecting violations and warnings, and exposing JSON-serializable functions `simulate_machine(input_data)` and `simulate_what_if(baseline_data, proposed_data)`.
- **`cnc_model.py`**: Stateful `CNCdigitalTwin` class storing the preserved baseline configuration, active current configuration, and machine/tool constraints, supporting non-destructive what-if evaluation and `reset_to_baseline()`.
- **`scenario_comparison.py`**: Multi-scenario evaluator `compare_scenarios(baseline, scenarios)` comparing cutting speed, feed per tooth, MRR, idealized machining time, estimated power, and constraint violations, and identifying highest MRR and lowest idealized machining time strictly among feasible scenarios.

## Implemented Engineering Formulas & Units

1. **Cutting Speed ($V_c$)**:
   - $V_c = \frac{\pi \cdot D \cdot N}{1000}$ `[m/min]`, $V_{c,\text{m/s}} = \frac{V_c}{60}$ `[m/s]`
2. **Feed per Tooth ($f_z$)**:
   - $f_z = \frac{F}{N \cdot Z}$ `[mm/tooth]`
3. **Simplified Milling Material Removal Rate ($\text{MRR}$)**:
   - $\text{MRR} = a_p \cdot a_e \cdot F$ `[mm^3/min]`, $\text{MRR}_s = \frac{\text{MRR}}{60}$ `[mm^3/s]`
4. **Simplified Machining Time**:
   - Straight cutting path (when `cutting_path_length_mm` is supplied): $T = \frac{L}{F}$ `[min]` (and `T * 60` `[s]`)
   - Idealized material-removal time (when full workpiece dimensions are supplied): $T_{\text{ideal}} = \frac{L_w \cdot W_w \cdot D_w}{\text{MRR}}$ `[min]` — explicitly labeled as an idealized estimate, not a complete CNC cycle-time prediction.
5. **Spindle Power Estimation** (only when `specific_cutting_energy_j_mm3` $u_c$ is supplied):
   - $P_{\text{W}} = \text{MRR}_s \cdot u_c$ `[W]`, $P_{\text{kW}} = \frac{P_{\text{W}}}{1000}$ `[kW]`
6. **Tangential Cutting Force Estimation** (only when power and $V_{c,\text{m/s}}$ are valid):
   - $F_t = \frac{P_{\text{W}}}{V_{c,\text{m/s}}}$ `[N]`

## Running Examples & Tests

```bash
python -m simulation_engine.examples.sample_simulation
python -m pytest
```
