# SupersonicTurbineBlading

## Introduction

SupersonicTurbineBlading is a Python library for the preliminary aerodynamic design of two-dimensional supersonic
turbine rotor sections and supersonic stator nozzles. It combines method-of-characteristics (MOC)
design procedures with boundary-layer corrections. The library is largely based on old NASA Fortran codes.

The package is intended for aerospace and turbomachinery engineers who need a preliminary design tool.
It produces blade and nozzle coordinates, the principal quantities and design checks needed
to assess a candidate geometry before higher-fidelity CFD and experimental work.

## General Overview

### Engineering basis

The rotor design is based primarily on:

- L. J. Goldman and V. J. Scullin, [*Analytical Investigation of Supersonic Turbomachinery Blading. I - Computer
  Program for Blading Design*](https://ntrs.nasa.gov/citations/19680009151), NASA TN D-4421 (1968);
- L. J. Goldman and V. J. Scullin, [*Computer Program for Design of Two-Dimensional Supersonic Turbine Rotor
  Blades with Boundary-Layer Correction*](https://ntrs.nasa.gov/citations/19720005326), NASA TM X-2434 (1971).

The ideal rotor implementation is also checked against the impulse-blade cases in L. J. Goldman's *Analytical
Investigation of Supersonic Turbomachinery Blading. II - Analysis of Impulse Turbine-Blade Sections*,
NASA TN D-4422 (1968).

The sharp-throat MOC stator design is based primarily on:

- M. R. Vanco and L. J. Goldman, [*Computer Program for Design of Two-Dimensional Supersonic Nozzle with
  Sharp-Edged Throat*](https://ntrs.nasa.gov/citations/19680005278), NASA TM X-1502 (1968);
- L. J. Goldman and M. R. Vanco, [*Computer Program for Design of Two-Dimensional Sharp-Edged-Throat Supersonic
  Nozzle with Boundary Layer Correction*](https://ntrs.nasa.gov/citations/19710023317), NASA TM X-2343 (1971).

The package also provides an axisymmetric, straight-wall conical de Laval nozzle. This option is sized from the
perfect-gas area-Mach relation rather than from the two-dimensional MOC construction.

All three design routes assume an isentropic, calorically perfect gas for the inviscid geometry. For composition-based
fluids, the ratio of specific heats is evaluated at a representative static state and then frozen for construction.
Transport properties may still vary along the rotor and MOC stator surfaces during the boundary-layer calculation.
The conical de Laval route is inviscid: boundary-layer calculation, shape correction and aftermixing are disabled.

### Public classes

The three principal classes are imported directly from the package:

```python
from SupersonicTurbineBlading import Fluid, SupersonicRotorBlade, SupersonicStatorNozzle
```

| Class | Engineering purpose |
|---|---|
| `Fluid` | Defines a fixed gas composition using CoolProp or a RocketTurbines `IdealGas`. |
| `SupersonicRotorBlade` | Designs and scales a vortex-flow rotor section from rotor-relative flow inputs. |
| `SupersonicStatorNozzle` | Scales and designs a planar MOC or axisymmetric conical nozzle. |

Construction of a rotor or stator object performs the complete selected design. Results are therefore available as
properties immediately after initialization.

The package also exposes result containers useful in engineering scripts:

| Result class | Contents                                                                                   |
|---|--------------------------------------------------------------------------------------------|
| `FluidState` | Thermodynamic and transport properties at one temperature and pressure.                    |
| `SurfaceCoordinates` | Coordinates, framed flow-Mach array and surface `metal_angle`.                              |
| `BladeShape`, `NozzleShape` | `pressure_surface`, `suction_surface` and nondimensional passage dimensions. |
| `BladeShapes`, `NozzleShapes` | Ideal and optional BL-corrected geometries; `corrected` is `None` when BL calculation is disabled. |
| `DimensionalBladeShapes`, `DimensionalNozzleShapes` | Geometry in metres. |
| `BoundaryLayerResult` | Boundary-layer thicknesses, freestream flow Mach and transition or separation data.        |
| `FlowStateTable` | Printable summary of the principal rotor-relative flow states. |
| `StartingResult` | Rotor supersonic-starting limit and other design checks from NASA TN D-4421.               |

Unless stated otherwise, dimensional inputs and outputs use SI units: pressure in Pa, temperature in K,
length in m and rotational speed in rpm. Mach numbers in public properties are ordinary Mach numbers, not
critical velocity ratios. Flow and metal angles in public properties are in degrees. Row-level metal angles are
measured from the machine axial direction.

### Repository structure

```text
SupersonicTurbineBlading/
|-- boundary_layer/
|   `-- boundary_layer_solver.py
|-- rotor/
|   |-- rotor_blade.py
|   |-- rotor_entry.py
|   |-- rotor_geometry.py
|   |-- rotor_results.py
|   `-- rotor_starting.py
|-- stator/
|   |-- stator_geometry.py
|   |-- stator_results.py
|   `-- stator_nozzle.py
|-- common_results.py
|-- fluid.py
`-- gas_dynamics.py

rotor_example.py
stator_example.py
tests/
```

The `rotor` and `stator` folders contain the row-specific design procedures. The `boundary_layer` folder contains the
viscous integral solver shared by both rows. Fluid properties, perfect-gas relations and common result containers are
kept in the package root so the rotor and stator use the same definitions.

## Installation

Install the latest version directly from the GitHub repository with:

```text
pip3 install git+https://github.com/janstruzinski/SupersonicTurbineBlading.git
```

This also installs CoolProp, NumPy, SciPy and Matplotlib as declared by the package. To install a local copy instead,
run the following command from the project folder:

```text
python -m pip install .
```

For development, install the package in editable form and run the tests from the same folder:

```text
python -m pip install -e ".[test]"
python -m pytest
```

Python 3.10 or newer is required.

## Disclaimer

This library originated from legacy NASA FORTRAN IV programs. LLMs were used to assist with the
translation of that code to Python and with the building of additional features around it.

## Documentation

### Fluid class

`Fluid` represents the fixed composition of a gas. Temperature and pressure are supplied later to `properties()`, so
the same object can be reused at the stator throat, rotor inlet, blade surfaces and other states generated during a
design calculation.

#### Example and inputs

```python
from SupersonicTurbineBlading import Fluid

air = Fluid(
    coolprop_names=["Nitrogen", "Oxygen"],
    mass_fractions=[0.767, 0.233],
)

state = air.properties(temperature=900.0, pressure=1.0e6)

print(state.gamma)
print(state.speed_of_sound)
print(state.dynamic_viscosity)
```

`coolprop_names` contains the names recognized by CoolProp and `mass_fractions` contains the corresponding positive
mass fractions. Both lists must have the same length, names may not be repeated, and the mass fractions must sum to
one within a tolerance of $10^{-8}$.

Important composition properties stored by `Fluid` include:

| Property | Meaning |
|---|---|
| `coolprop_names`, `mass_fractions` | Validated fixed composition. |
| `mole_fractions` | Mole fractions calculated from the specified mass fractions. |
| `molar_masses`, `molar_mass` | Component and mixture molar masses in kg/mol. |
| `specific_gas_constant` | Mixture-specific gas constant in J/(kg K). |

`properties(temperature, pressure)` returns an immutable `FluidState`. Its most useful fields are `density`,
`specific_heat_cp`, `specific_heat_cv`, `gamma`, `dynamic_viscosity`, `kinematic_viscosity`,
`thermal_conductivity`, `prandtl_number` and `speed_of_sound`. All are in SI units.

#### CoolProp calls and mixing rules

CoolProp is not asked to perform a mixture flash. Instead, every component is evaluated separately at the mixture
temperature and its Dalton partial pressure. This avoids CoolProp raising any errors when mixtures are used.

Mass fractions $w_i$ are converted to mole fractions $x_i$ according to

$$x_i=\frac{w_i/M_i}{\sum_j w_j/M_j}, \qquad p_i=x_i p.$$

The mixture molar mass and gas constant are

$$\frac{1}{M_{\mathrm{mix}}}=\sum_i\frac{w_i}{M_i}, \qquad
R_{\mathrm{mix}}=\frac{R_u}{M_{\mathrm{mix}}}.$$

At each state, CoolProp supplies pure-component ideal-gas heat capacity (`CP0MASS`), viscosity and thermal
conductivity. The package applies the explicit mass-weighted rules

$$c_p=\sum_i w_i c_{p,i}^{0}, \qquad \mu=\sum_i w_i\mu_i, \qquad k=\sum_i w_i k_i.$$

The remaining mixture properties follow from

$$\rho=\frac{p}{R_{\mathrm{mix}}T}, \qquad c_v=c_p-R_{\mathrm{mix}}, \qquad \gamma=\frac{c_p}{c_v},$$

$$\mathrm{Pr}=\frac{c_p\mu}{k}, \qquad a=\sqrt{\gamma R_{\mathrm{mix}}T}, \qquad \nu=\frac{\mu}{\rho}.$$

The viscosity and conductivity averages are deliberately simple engineering approximations. The class also checks every
component phase at its partial-pressure state and rejects liquid or two-phase states.

#### Using a RocketTurbines IdealGas

An existing [`IdealGas`](https://github.com/janstruzinski/RocketTurbines/blob/dev/RocketTurbines/IdealGas.py)
from RocketTurbines can be passed directly through the `ideal_gas` keyword to ensure `Fluid` returns the same values 
for state and thermodynamic properties:

```python
from IdealGas import IdealGas  # Module installed by RocketTurbines
from SupersonicTurbineBlading import Fluid

gas = IdealGas(
    T_min=500.0,
    T_max=1100.0,
    species=["Water", "Oxygen"],
    mass_fractions=[0.54, 0.46],
    cea_species=["H2O", "O2"],
)
working_fluid = Fluid(ideal_gas=gas)
state = working_fluid.properties(temperature=900.0, pressure=1.0e6)

assert state.specific_heat_cp == gas.Cp
assert state.gamma == gas.gamma
assert state.dynamic_viscosity == gas.calculate_dynamic_viscosity(900.0)
assert state.thermal_conductivity == gas.calculate_thermal_conductivity(900.0)
```

Use `gas` for the RocketTurbines meanline calculation and pass `working_fluid` as the `fluid` argument to either
`SupersonicRotorBlade` or `SupersonicStatorNozzle`. This keeps `R`, `Cp`, `Cv`, `gamma`, density, sound speed and the
temperature-dependent viscosity and thermal-conductivity models consistent between the two libraries. The adapter
recovers mass fractions from the gas object's stored mole fractions and molar masses. Heat capacities and gamma stay
at the supplied calorically perfect values throughout the blade calculation.

The `FluidState` fields `component_specific_heats_cp`, `component_dynamic_viscosities` and
`component_thermal_conductivities` are empty tuples in this mode because the adapter uses `IdealGas` mixture values.
Component partial pressures remain available.

RocketTurbines must be installed separately to create an `IdealGas`; it is not a required dependency for
composition-based `Fluid` objects.

### Rotor

#### Introduction to the `SupersonicRotorBlade`

`SupersonicRotorBlade` designs one two-dimensional section at the specified mean radius. Inlet and outlet flow inputs
are supplied in the rotor-relative frame used by the NASA reports. The class uses the velocity triangle internally to
reconcile the stationary total state, then passes the relative Mach numbers and angles to the blade-passage MOC tool
that follows NASA TN D-4421.

The ideal passage consists of inlet transitions that convert uniform relative flow into a free-vortex distribution,
constant-Mach circular pressure- and suction-surface arcs, and outlet transitions that return the flow to a uniform
state. `lower_surface_relative_flow_mach` and `upper_surface_relative_flow_mach` are therefore surface-loading design
variables.

Positive flow and metal angles are measured from the machine axis toward the direction of rotation. The rotor design
domain uses a positive relative inlet flow angle and a negative relative outlet flow angle. Coordinates are initially
normalized by the vortex sonic radius $r^{\ast}$ and are subsequently scaled using mean radius and blade count.

#### Example of `SupersonicRotorBlade` with inputs and outputs

```python
from SupersonicTurbineBlading import Fluid, SupersonicRotorBlade

working_fluid = Fluid(["Nitrogen", "Oxygen"], [0.767, 0.233])

common_rotor_inputs = dict(
    lower_surface_relative_flow_mach=1.0,             # relative pressure-surface arc flow Mach
    upper_surface_relative_flow_mach=4.0,             # relative suction-surface arc flow Mach
    blade_count=80,
    mean_radius=0.15,                       # m
    rotational_speed_rpm=30000.0,
    fluid=working_fluid,
    inlet_total_temperature=1000.0,         # absolute total temperature, K
    inlet_total_pressure=5.0e6,             # absolute total pressure, Pa
    number_of_nodes=101,                     # optional nodes per MOC transition and circular arc
    leading_edge_thickness_over_total_pitch=0.07,
    use_leading_edge_entry_correction=True,
    calculate_starting=True,
    # The following three inputs are explained in "Boundary-layer correction - Rotor".
    boundary_layer_mode="fully_turbulent",
    initial_turbulent_displacement_thickness=2.0e-5,  # m
    initial_turbulent_momentum_thickness=5.0e-6,      # m
)

blade = SupersonicRotorBlade(
    ideal_inlet_relative_flow_mach=2.50,
    ideal_inlet_relative_flow_angle=70.0,
    requested_outlet_relative_flow_angle=-65.0,
    # requested_outlet_relative_flow_mach=2.50,  # optional; omission selects an impulse blade
    **common_rotor_inputs,
)

# Separate flow states and metal angles
print(blade.ideal_inlet_relative_flow_mach)
print(blade.ideal_inlet_relative_flow_angle)
print(blade.real_inlet_relative_flow_mach)
print(blade.real_inlet_relative_flow_angle)
print(blade.inlet_metal_angle)
print(blade.ideal_outlet_relative_flow_mach)
print(blade.ideal_outlet_relative_flow_angle)
print(blade.outlet_metal_angle)
print(blade.flow_state_table)

# Ideal coordinates divided by r*
ideal_shape = blade.nondimensional_shapes.uncorrected
pressure_x = ideal_shape.pressure_surface.x
pressure_y = ideal_shape.pressure_surface.y
pressure_relative_flow_mach = ideal_shape.pressure_surface.relative_flow_mach
suction_x = ideal_shape.suction_surface.x
suction_y = ideal_shape.suction_surface.y
suction_relative_flow_mach = ideal_shape.suction_surface.relative_flow_mach

# Ideal coordinates in metres
blade.dimensionalize()
ideal_shape_m = blade.dimensional_shapes.uncorrected

# CAD-ready ideal single-blade profile in millimetres
ideal_profile_x_mm = blade.uncorrected_blade_profile_x_CAD
ideal_profile_y_mm = blade.uncorrected_blade_profile_y_CAD
```

The three required rotor flow inputs are `ideal_inlet_relative_flow_mach`, `ideal_inlet_relative_flow_angle` and
`requested_outlet_relative_flow_angle`. The optional `requested_outlet_relative_flow_mach` specifies the ideal
premixing outlet Mach. Omitting it selects the impulse assumption
$M_{\mathrm{rel,out}}=M_{\mathrm{rel,in}}$. With Mach-based thickness matching, this value is the initial estimate.

The remaining required inputs describe the machine, thermodynamic operating point and two constant-Mach surface
arcs. The most important optional inputs used above are:

| Input | Meaning                                                                                       |
|---|-----------------------------------------------------------------------------------------------|
| `requested_outlet_relative_flow_mach` | Optional relative outlet Mach; `None` selects impulse flow. |
| `number_of_nodes` | Nodes per nonzero MOC transition and constant-Mach circular arc; default 101. |
| `leading_edge_thickness_over_total_pitch` | Ratio $t_{\mathrm{LE}}/G^{\ast}_{\mathrm{total}}$; default zero. |
| `use_leading_edge_entry_correction` | Corrects inlet Mach and flow angle for finite thickness; default `True`. |
| `calculate_starting` | Runs the NASA TN D-4421 supersonic-starting feasibility calculation; default `True`.          |
| `calculate_boundary_layer` | Calculates BL correction; default `True`. Set `False` for ideal geometry only, also disabling aftermixing. |
| `calculate_aftermixing` | Calculates the mixed-out outlet state; default `True`. Set `False` to retain BL correction without aftermixing. |
| `match_LE_and_TE_thickness` | Independently match LE and TE thickness for each shape; default `False`. |
| `match_thickness_with_angle` | Vary outlet metal angle at fixed ideal outlet Mach; default `True`. |
| `match_thickness_with_mach` | Vary ideal outlet Mach at fixed metal angle; default `False`. |

Useful properties available after construction include:

| Property | Engineering interpretation                                         |
|---|--------------------------------------------------------------------|
| `inlet_static_temperature`, `inlet_static_pressure`, `gamma` | Inlet static reference state and frozen $\gamma$. |
| `wheel_speed` | Blade speed $U$ at `mean_radius`.                                  |
| `ideal_inlet_relative_flow_mach`, `ideal_inlet_relative_flow_angle` | Far-field relative inlet flow state. |
| `real_inlet_relative_flow_mach`, `real_inlet_relative_flow_angle` | Relative finite-thickness passage-entry state. |
| `inlet_metal_angle` | Inlet metal angle in the stationary machine frame. |
| `ideal_outlet_relative_flow_mach`, `ideal_outlet_relative_flow_angle` | Premixing relative outlet flow state. |
| `outlet_metal_angle` | Outlet metal angle in the stationary machine frame. |
| `max_flow_turning_increment` | Largest turning increment between adjacent MOC nodes, in degrees. |
| `nondimensional_shapes.uncorrected` | Ideal surfaces, chord and open pitches in one `BladeShape`. |
| `boundary_layer_reference_shape` | Inviscid geometry used for the final BL calculation; `None` when BL is disabled. |
| `dimensional_shapes.uncorrected` | The same ideal `BladeShape` in metres after dimensionalization. |
| `dimensional_total_pitch`, `dimensional_passage_pitch` | Total and open inlet passage pitches in metres. |
| `sonic_radius_scale`, `dimensional_chord`, `chord_reynolds_number` | Dimensional scale and inlet Reynolds number. |
| `solidity` | Ideal axial chord divided by total blade pitch. |
| `leading_edge_thickness`, `dimensional_leading_edge_thickness` | Nondimensional and dimensional LE thickness. |
| `starting_result` | `StartingResult` when `calculate_starting=True`, otherwise `None`. |
| `flow_state_table` | Printable inlet-to-outlet summary of relative flow angles and Mach numbers. |

`flow_state_table.rows` retains the numerical values for further use, while `print(blade.flow_state_table)` produces
an aligned two-column engineering summary. The rows proceed from the ideal upstream inlet state through the real
passage-entry state, the ideal premixing outlet state and the real aftermixed outlet state. Every angle row precedes
the Mach-number row at the same station.

`BladeShape.pressure_surface` and `BladeShape.suction_surface` are the two rotor `SurfaceCoordinates` objects. Each
provides `x`, `y`, `relative_flow_mach` and `metal_angle` arrays at matching stations. The local `metal_angle` array is
stored in degrees.

Each rotor `BladeShape` stores `lower_surface_radius` (pressure side) and `upper_surface_radius` (suction side).
These are the ideal constant-Mach vortex arc radii, expressed as $r/r^{\ast}$ for nondimensional shapes and in metres
after `dimensionalize()`. `BladeShape.scaled(...)` scales both radii with the coordinates. BL-corrected shapes retain
the underlying ideal arc radii; the displaced surfaces themselves are not exact circles.

Each `BladeShape` also stores `ideal_outlet_relative_flow_mach`, signed `outlet_metal_angle`,
`leading_edge_thickness` and `trailing_edge_thickness`. Thicknesses use the shape's length scale and are scaled
by `BladeShape.scaled(...)`. These thicknesses are circumferential projections of LE and TE. Shape-level TE thickness
measures the actual separation in the assembled sunction and pressure surface; it can be negative for an geometry without
LE and TE matching and with BL correction. Shapes with and without BL correction have independent LE and TE matching
(if switched on) and can have different outlet Mach numbers or angles. Scalar blade flow states, BL results, chord,
Reynolds number and solidity refer to the corrected design when BL is enabled, and to the uncorrected design otherwise.

#### Theory of `SupersonicRotorBlade`

##### Reference frames and thermodynamic state

The rotor flow API uses the relative frame. The supplied Mach and flow angle define

$$W_x=W\cos\beta, \qquad W_{\theta}=W\sin\beta, \qquad U=\frac{2\pi r_m N}{60}.$$

The corresponding absolute velocity is used internally in the thermodynamic-state calculation:

$$V_x=W_x, \qquad V_{\theta}=W_{\theta}+U, \qquad
M_{\mathrm{abs}}=\frac{\sqrt{V_x^2+V_{\theta}^2}}{a}.$$

The specified thermodynamic reference is the absolute stagnation state. With $q=\sqrt{T_{\mathrm{in}}}$, the
temperature relation and velocity triangle give

$$Aq^2+Bq+C=0,$$

$$A=1+\frac{\gamma-1}{2}M_{\mathrm{rel}}^2, \qquad
B=\frac{(\gamma-1)M_{\mathrm{rel}}U\sin\beta}{\sqrt{\gamma R}}, \qquad
C=\frac{(\gamma-1)U^2}{2\gamma R}-T_{t,\mathrm{abs}}.$$

The positive root supplies the equivalent absolute Mach and static state. CoolProp then updates $\gamma$, and the
calculation repeats until the thermodynamic state and velocity triangle are consistent.

The static pressure follows from the calculated absolute Mach:

$$p_{\mathrm{in}}=\frac{p_{t,\mathrm{abs}}}
{\left(1+\frac{\gamma-1}{2}M_{\mathrm{abs}}^2\right)^{\gamma/(\gamma-1)}}.$$

The converged inlet-static $\gamma$ is frozen for the ideal geometry. The relative total state then follows from the
same static state and the supplied relative Mach number.

At the exit, `requested_outlet_relative_flow_angle` and the optional `requested_outlet_relative_flow_mach` directly
define the MOC construction state.

The current construction assumes zero incidence and zero deviation. Consequently, `inlet_metal_angle` is numerically
equal to `real_inlet_relative_flow_angle`, while `outlet_metal_angle` is numerically equal to
`ideal_outlet_relative_flow_angle`. They remain separate properties: the metal angles describe stationary geometry,
whereas the flow angles describe velocity directions in the explicitly named reference frame.

##### Vortex-flow blade construction

The NASA design uses the critical velocity ratio

$$M^{\ast}=\frac{V}{V_{\mathrm{cr}}}=
\sqrt{\frac{\frac{\gamma+1}{2}M^2}{1+\frac{\gamma-1}{2}M^2}}.$$

For free-vortex flow, the nondimensional radius is

$$\frac{r}{r^{\ast}}=\frac{1}{M^{\ast}}.$$

The pressure and suction constant-Mach arcs therefore have different radii. Their surface Mach numbers must bracket
the inlet and outlet relative Mach numbers:

$$1\le M_{\mathrm{lower}}\le\min(M_{\mathrm{rel,in}},M_{\mathrm{rel,out}}), \qquad
M_{\mathrm{upper}}\ge\max(M_{\mathrm{rel,in}},M_{\mathrm{rel,out}}).$$

The tighter angle-dependent limits are expressed conveniently with the Prandtl-Meyer angle $\nu$:

$$\nu(M)=\sqrt{\frac{\gamma+1}{\gamma-1}}
\tan^{-1}\sqrt{\frac{\gamma-1}{\gamma+1}(M^2-1)}-\tan^{-1}\sqrt{M^2-1}.$$

For $\beta_i>0$ and $\beta_o<0$,

$$\max(0,\nu_i-\beta_i,\nu_o-|\beta_o|)\le\nu_l\le\min(\nu_i,\nu_o),$$

$$\max(\nu_i,\nu_o)\le\nu_u\le\min(\nu_i+\beta_i,\nu_o+|\beta_o|).$$

The code checks these ranges before constructing the final section. Inlet and outlet transition arcs are generated by
the characteristic relations and rotated into the required relative flow directions. They are joined by the two
constant-Mach vortex arcs; short uniform-flow extensions complete the suction surface where required. The resulting
pressure and suction arrays bound one open periodic passage.

Every nonzero inlet or outlet transition and each constant-Mach circular arc uses `number_of_nodes` nodes. For a
region with total flow turning $\Delta\phi$, the resulting local increment is

$$\delta\phi=\frac{|\Delta\phi|}{N-1},$$

where $N$ is `number_of_nodes`. Because $N$ remains fixed, the node positions move continuously when an iterative
trial changes the outlet Mach or metal angle. `max_flow_turning_increment` stores the largest local increment across
the four transitions and two circular arcs for the final design.

`lower_surface_relative_flow_mach` and `upper_surface_relative_flow_mach` strongly influence the loading distribution,
peak surface Mach, thickness, chord and solidity. They should be treated as preliminary blade-design variables.

##### NASA TN D-4422 impulse-blade validation

The ideal geometry is regression-tested against all 36 zero-edge-thickness impulse blades in NASA TN D-4422,
figures 8--13. The tests use the report's tabulated Prandtl-Meyer angles and specific-heat ratios rather than the
rounded Mach numbers printed below the figures. The inlet and outlet relative Mach numbers are equal, and each flow
angle is one half of the reported total turning angle.

For all cases, calculated solidity $C/G$ differs from the published two-decimal value by no more than 0.0051. Plots
of two adjacent Python-generated blades reproduce the corresponding published outlines and the reported trends in
blade thickness and curvature. NASA TN D-4422 does not provide numerical surface coordinates, so the shape comparison
is visual; solidity is the quantitative geometry check retained in the automated tests.

##### Finite leading-edge thickness and passage-entry state

The MOC solution supplies the open inlet passage pitch $G^{\ast}_{\mathrm{passage}}$. With
$\tau=t_{\mathrm{LE}}/G^{\ast}_{\mathrm{total}}$,

$$G^{\ast}_{\mathrm{total}}=\frac{G^{\ast}_{\mathrm{passage}}}{1-\tau}, \qquad
t^{\ast}_{\mathrm{LE}}=\frac{\tau}{1-\tau}G^{\ast}_{\mathrm{passage}}.$$

For positive thickness, `use_leading_edge_entry_correction=True` applies the correction of inlet flow conditions
described in [NACA RM L52B06](https://ntrs.nasa.gov/citations/19930087012). The far-field relative state
$(M_i,\beta_i)$ is converted to the open-passage entry state $(M_e,\beta_e)$ by simultaneously satisfying

$$\frac{A_e}{A_i}=(1-\tau)\frac{\cos\beta_e}{\cos\beta_i}
=\frac{(A/A^{\ast})_e}{(A/A^{\ast})_i},$$

$$\beta_e-\beta_i=\nu_e-\nu_i.$$

The physical weak-wave root nearest the far-field Mach is selected. Finite blockage therefore changes both the Mach
number and direction presented to the MOC passage. The `ideal_inlet_*_flow_*` properties store the far-field state;
the `real_inlet_*_flow_*` properties store the transformed entry state in both absolute and relative frames. Setting
the flag to `False` retains the finite metal thickness and pitch definitions but uses the far-field relative state
directly. The code warns when the correction is requested for supersonic relative axial inflow because the NACA
construction was derived for subsonic axial inflow.

The same calculation is available without constructing a blade:

```python
from SupersonicTurbineBlading import calculate_leading_edge_entry_conditions

M_entry, beta_entry_deg = calculate_leading_edge_entry_conditions(
    inlet_relative_flow_mach=2.5,
    inlet_relative_flow_angle=70.0,
    leading_edge_thickness_over_total_pitch=0.05,
    gamma=1.4,
)
```

This gives `M_entry` approximately 2.47484024 and `beta_entry_deg` approximately 69.41007631.
Both input and output flow angles are in degrees. The thickness ratio is `t_LE/pitch`,
where pitch includes the metal thickness.

##### Physical scale and Reynolds number

The machine circumference fixes the dimensional total pitch:

$$g_{\mathrm{total}}=\frac{2\pi r_m}{Z}, \qquad
r^{\ast}=\frac{g_{\mathrm{total}}}{G^{\ast}_{\mathrm{total}}}, \qquad
c=C^{\ast}r^{\ast}.$$

The passage-entry state defines the chord Reynolds number:

$$W_{\mathrm{entry}}=M_{\mathrm{entry}}a_{\mathrm{entry}}, \qquad
Re_c=\frac{W_{\mathrm{entry}}c}{\nu_{\mathrm{entry}}}.$$

`dimensionalize()` multiplies both stored shapes by the same final $r^{\ast}$ and returns coordinates in metres. The CAD
profile arrays are assembled as a single blade outline in millimetres, with the lower-surface leading edge at the
origin.

##### Supersonic-starting check

When `calculate_starting=True`, the `START` procedure from NASA TN D-4421 estimates the largest relative inlet Mach
number for which the passage can swallow the assumed passage-spanning normal shock. It searches for the vortex
constant that maximizes swallowed mass flow, equates that flow to the design supersonic flow and returns the limiting
Mach and Prandtl-Meyer angle.

The calculation is a feasibility screen and does not alter the coordinates. Its direct output is `starting_result`,
including `maximum_starting_inlet_relative_flow_mach` and `starts_supersonically`. Applicability should be judged
from the throughflow Mach number: subsonic axial velocity will not cause a normal shock across the axial inlet plane.

Both values are returned together by `calculate_starting_limit(...)` and stored on the blade when
`calculate_starting=True`:

```python
starts = blade.starting_result.starts_supersonically
maximum_relative_mach = blade.starting_result.maximum_starting_inlet_relative_flow_mach
```

The maximum and reference Mach numbers use the inlet reference selected by the LE correction:

| `use_leading_edge_entry_correction` | Reference for the maximum starting Mach | Mach compared with the starting limit  |
|---|---|----------------------------------------|
| `True` | Passage-entry relative Mach **after LE correction**. | `blade.real_inlet_relative_flow_mach`  |
| `False` | Upstream relative Mach **before LE correction**. | `blade.ideal_inlet_relative_flow_mach` |

`starting_result.reference_inlet_relative_flow_mach` stores the selected Mach, and `starts_supersonically`
is `True` when that Mach is at or below `maximum_starting_inlet_relative_flow_mach`. The corresponding maximum
Prandtl-Meyer angle uses the same reference. With zero LE thickness, the two inlet states coincide.

The NASA `START` calculations depend only on the two surface Mach numbers and frozen `gamma`, so its numerical maximum
does not change when the LE correction is applied at fixed surface Mach numbers and `gamma`. The LE correction
selects the inlet state to which that Mach number limit applies and which is used for the starting flag. The maximum
Mach number before LE correction is not mapped back through an inverse LE correction if it is switched on. For finite
LE thickness and LE correction switched on, NASA `START` remains an engineering approximation; NACA RM L52B06 (p. 14)
requires thickened leading-edge sections to be "investigated individually".

When calling `calculate_starting_limit(...)` standalone, pass the Mach at the desired inlet reference as its first
argument (`inlet_relative_flow_mach`). The function applies no LE correction itself and returns the maximum
and starting flag for that supplied reference.

The two-dimensional flow-reduction factor $C$ can also be calculated independently from the vortex-radius ratio
$R_u/R_l$ and frozen `gamma`:

```python
from SupersonicTurbineBlading import calculate_starting_flow_reduction

C = calculate_starting_flow_reduction(radius_ratio=0.8, gamma=1.4)
```

This example gives $C \approx 0.00495755$; the flow-capacity multiplier is $1-C$.
Here $R_u$ and $R_l$ are the upper- and lower-surface vortex radii, with $R_u/R_l = M_l^\ast/M_u^\ast$.
The ratio must satisfy $0 < R_u/R_l \leq 1$, and `gamma` must be finite and greater than one. Equal radii give
`C = 0`. The complete starting calculation shares this vortex-flow calculation and also returns `C` as
`starting_result.two_dimensional_flow_reduction`.

#### Code implementation of `SupersonicRotorBlade`

The ideal rotor design follows this sequence:

1. `rotor_blade.py` validates the rotor-relative flow inputs and solves the inlet thermodynamic reference state.
2. The finite-thickness entry model supplies the Mach and angle at the open passage entrance.
3. `rotor_geometry.py` converts the four design Mach numbers to Prandtl-Meyer variables, builds every transition and
   vortex arc on its fixed-node mesh, and returns a nondimensional `BladeShape`.
4. Mean radius and blade count establish pitch, $r^{\ast}$, dimensional chord and Reynolds number.
5. `rotor_starting.py` optionally evaluates the starting limit.
6. `rotor_results.py` and `common_results.py` store the resulting geometry and design checks.

The files in `rotor/` have the following roles:

| File | Role |
|---|---|
| `rotor_blade.py` | Public class, frame transformations, scaling and design orchestration. |
| `rotor_geometry.py` | NASA TN D-4421 MOC transition and vortex-arc geometry. |
| `rotor_results.py` | Geometry, starting-result and printable `FlowStateTable` containers. |
| `rotor_starting.py` | Rotor-only normal-shock swallowing and maximum-starting-Mach calculation. |

The principal internal calls are `design_ideal_geometry(...)` in `rotor_geometry.py` and
`calculate_starting_limit(...)` in `rotor_starting.py`. `SupersonicRotorBlade` supplies them with inputs,
then exposes their results through the public containers.
`BladeShape.scaled(...)` returns a geometry-only scaled copy without changing the blade object. The public
`SupersonicRotorBlade.dimensionalize()` method uses the final pitch scale and stores both dimensional geometries under
`blade.dimensional_shapes`.

Additional design steps performed by `rotor_blade.py` are documented in the dedicated sections below.

### Nozzle

#### Introduction to the `SupersonicStatorNozzle`

`SupersonicStatorNozzle` designs the supersonic part of a turbine stator passage. A dimensional `reference_length`
scales the nondimensional nozzle contour, while `trailing_edge_thickness` specifies the circumferential metal
thickness in metres. The class constructs one of two contours:

- `contour_method="moc"` creates a two-dimensional, sharp-throat slot nozzle that delivers uniform parallel flow
  at its ideal exit;
- `contour_method="conical"` creates a conical de Laval nozzle whose circular exit area produces
  the requested ideal exit Mach. It calculates only ideal geometry, throat thermodynamics and dimensional scaling;
  boundary-layer calculations, shape correction and aftermixing are disabled.

For MOC, `reference_length` is the uncorrected rectangular nozzle's circumferential nozzle width, excluding
trailing-edge metal. For the conical nozzle, it is the uncorrected throat diameter. That diameter is represented by
the common `NozzleShape.throat_width` property.

`outlet_metal_angle` is measured from the machine axis and stored in the stationary frame. The ideal outlet absolute
flow angle is stored separately, although the zero-deviation nozzle construction makes the two values numerically
equal. Coordinates remain in the unrotated nozzle-axis system; `outlet_metal_angle` is applied when plotting in
axial/tangential coordinates.

#### Examples of `SupersonicStatorNozzle` with inputs and outputs

The MOC nozzle is shown first, because it is the direct implementation of NASA TM X-1502.

##### MOC stator nozzle

```python
from SupersonicTurbineBlading import Fluid, SupersonicStatorNozzle

working_fluid = Fluid(["Nitrogen", "Oxygen"], [0.767, 0.233])

moc_stator = SupersonicStatorNozzle(
    requested_outlet_absolute_flow_mach=1.77,          # ideal absolute outlet flow Mach in this example
    requested_outlet_absolute_flow_angle=70.0,         # ideal absolute outlet flow angle in this example
    reference_length=0.04,            # uncorrected circumferential nozzle width, excluding metal, m
    fluid=working_fluid,
    upstream_total_temperature=900.0,  # K
    upstream_total_pressure=1.0e6,     # Pa
    trailing_edge_thickness=0.002,    # uncorrected circumferential metal thickness, m; default 0.0
    contour_method="moc",
    number_of_nodes=101,                # nodes on each MOC/straight segment
)

print(moc_stator.dimensional_total_pitch)
print(moc_stator.dimensional_shapes.uncorrected.nozzle_passage_pitch)  # equals reference_length
print(moc_stator.dimensional_shapes.uncorrected.throat_width)
print(moc_stator.actual_flow_turning_increment)
print(moc_stator.outlet_metal_angle)
print(moc_stator.ideal_outlet_absolute_flow_angle)
print(moc_stator.ideal_outlet_absolute_flow_mach)

# Ideal nozzle-axis coordinates divided by throat half-width
ideal_moc = moc_stator.nondimensional_shapes.uncorrected

# Ideal coordinates in metres
ideal_moc_m = moc_stator.dimensional_shapes.uncorrected
```

`number_of_nodes` must be an integer of at least 20. It sets the number of nodes on the divergent MOC wall and on the
following straight wall, including the endpoints of each segment. The resulting characteristic turning increment is
stored in `actual_flow_turning_increment`.

##### Conical de Laval stator nozzle

```python
conical_stator = SupersonicStatorNozzle(
    requested_outlet_absolute_flow_mach=1.77,
    requested_outlet_absolute_flow_angle=70.0,
    reference_length=0.01,            # uncorrected throat diameter, m
    fluid=working_fluid,
    upstream_total_temperature=900.0,  # K
    upstream_total_pressure=1.0e6,     # Pa
    trailing_edge_thickness=0.002,    # uncorrected circumferential metal thickness, m
    contour_method="conical",
    half_cone_metal_angle=7.0,        # default divergent half-angle, degrees
    number_of_nodes=101,                # nodes on each divergent/straight segment
)

print(conical_stator.dimensional_total_pitch)
print(conical_stator.dimensional_shapes.uncorrected.throat_width)  # throat diameter in this 2D section
print(conical_stator.nondimensional_ideal_exit_area_ratio)
print(conical_stator.dimensional_conical_divergent_length)

# Ideal meridional coordinates divided by throat diameter
ideal_conical = conical_stator.nondimensional_shapes.uncorrected
ideal_conical_m = conical_stator.dimensional_shapes.uncorrected
```

`half_cone_metal_angle` is the divergent-wall half angle from the nozzle axis, defaults to 7 degrees for a conical
nozzle, and must lie between 0 and 90 degrees. `half_cone_metal_angle` must be omitted for a MOC nozzle.

The conical route has no corrected shape or real aftermixed outlet state. `nondimensional_shapes.corrected`,
`dimensional_shapes.corrected`, `pressure_boundary_layer`, `suction_boundary_layer`, `mixing_results`,
`mixing_solution`, `real_outlet_absolute_flow_mach`, `real_outlet_absolute_flow_angle`,
`supersonic_mixing_available`, `nondimensional_corrected_exit_area_ratio`, and both
`dimensional_corrected_exit_*_thickness` properties are `None`. Its plot displays only the ideal contour.
Both `calculate_boundary_layer` and `calculate_aftermixing` are stored as `False` for conical nozzles.
Omit `boundary_layer_mode`, initial turbulent thicknesses and `mixing_solution`, and leave both mixed-flow iteration
flags false; explicitly requesting these MOC-only calculations for a conical nozzle raises `ValueError`.

For both routes, the uncorrected dimensional total pitch is the circumferential nozzle width plus
`trailing_edge_thickness`. Changing metal thickness does not change the contour scale. For MOC, this nozzle width is
`reference_length`; `NozzleShape.nozzle_exit_width` is instead measured normal to the nozzle axis at the end of the
divergent contour. Remaining BL and iterative inputs are documented later. Important base-design properties are:

| Property | Engineering interpretation                                           |
|---|----------------------------------------------------------------------|
| `gamma`, `throat_static_temperature`, `throat_static_pressure` | Fluid state at the throat. |
| `reference_length` | Uncorrected MOC circumferential nozzle width or conical throat diameter, m. |
| `trailing_edge_thickness` | Specified uncorrected circumferential metal thickness, m. |
| `dimensional_total_pitch` | Uncorrected circumferential nozzle width plus trailing-edge metal, m. |
| `dimensional_scale_factor` | Metres per nondimensional nozzle-coordinate unit. |
| `outlet_metal_angle` | Outlet metal angle in the stationary machine frame.                   |
| `ideal_outlet_absolute_flow_angle` | Uniform premixing absolute flow angle.                              |
| `ideal_outlet_absolute_flow_mach` | Uniform premixing absolute flow Mach used to construct the contour.  |
| `nondimensional_shapes.uncorrected` | Ideal `NozzleShape` in throat-based coordinates. |
| `dimensional_shapes.uncorrected` | Ideal `NozzleShape` in metres. |
| `NozzleShape.throat_width` | MOC passage width or conical diameter in the active coordinate scale. |
| `NozzleShape.nozzle_exit_width` | Width or diameter at the divergent-contour exit. |
| `NozzleShape.nozzle_passage_pitch`, `NozzleShape.total_pitch` | Circumferential nozzle width and total pitch including metal. |
| `NozzleShape.trailing_edge_thickness` | Metal thickness remaining in that geometry. |
| `number_of_nodes` | Nodes on each MOC, conical or straight-wall segment. |
| `contour_point_count`, `pressure_number_of_nodes` | Divergent-contour node counts. |
| `actual_flow_turning_increment` | Derived MOC characteristic turning increment; `None` for conical nozzles. |
| `nondimensional_ideal_exit_area_ratio` | Isentropic ratio required by the final ideal exit Mach. |
| `nondimensional_uncorrected_exit_area_ratio` | Area ratio measured from the ideal contour. |
| `nondimensional_corrected_exit_area_ratio` | Area ratio measured from the MOC BL-corrected contour; `None` for conical. |
| `dimensional_conical_divergent_length` | Conical divergent length in metres; `None` for an MOC nozzle. |
| `dimensional_chord`, `chord_reynolds_number` | Dimensional length and sonic-throat Reynolds scale. |

#### Theory of `SupersonicStatorNozzle`

##### Common throat state and dimensional scaling

The constant $\gamma$ used by either contour is evaluated at the actual sonic static state. Because `Fluid` heat
capacity varies with temperature, the class iterates

$$T^{\ast}=T_t\frac{2}{\gamma+1}, \qquad
p^{\ast}=p_t\left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}$$

until `fluid.properties(T*, p*)` returns a consistent $\gamma$. That value is then frozen for the contour and
MOC aftermixing equations.

Let $L_{\mathrm{ref}}$ be `reference_length`, $S^{\ast}_{N,u}$ the uncorrected nondimensional circumferential
nozzle width and $w^{\ast}_{t,u}$ the uncorrected nondimensional throat width. The dimensional coordinate scale is

$$k_s=\begin{cases}
L_{\mathrm{ref}}/S^{\ast}_{N,u}, & \text{MOC}, \\
L_{\mathrm{ref}}/w^{\ast}_{t,u}, & \text{conical}.
\end{cases}$$

The conical coordinates are normalized by throat diameter, so $w^{\ast}_{t,u}=1$ and $k_s=L_{\mathrm{ref}}$.
Every ideal contour length is multiplied by $k_s$. The MOC corrected contour uses that same scale.

The specified dimensional trailing-edge thickness $t_{\mathrm{TE},u}$ is added to the dimensional exit width:

$$S_{N,u}=k_s S^{\ast}_{N,u}, \qquad
S_{\mathrm{total}}=S_{N,u}+t_{\mathrm{TE},u}.$$

For MOC, $S_{N,u}=L_{\mathrm{ref}}$. For either contour, the circumferential opening and the exit width normal to
the nozzle axis are related by

$$S_{N,u}=\frac{w_{e,u}}{\cos\alpha_N}.$$

The dimensional metal thickness is converted to the active nondimensional scale as
$t^{\ast}_{\mathrm{TE},u}=t_{\mathrm{TE},u}/k_s$. The same reference length and dimensional metal thickness are held
fixed throughout any outlet angle/Mach iteration; the scale and total pitch are recalculated for each trial geometry.

##### MOC nozzle

The sharp edge at the throat initiates a centered Prandtl-Meyer expansion. One characteristic family travels from the
throat toward the centerline, reflects, intersects the opposite family and is cancelled by the shaped wall. At the end
of the characteristic region the flow is uniform and parallel to the nozzle axis.

For a sharp-throat minimum-length construction, the initial wall angle is half the exit Prandtl-Meyer angle:

$$\theta_{\mathrm{wall},\ast}=\frac{\nu_e}{2}.$$

The two-dimensional compatibility variables and Mach angle are

$$K_+=\theta+\nu, \qquad K_-=\theta-\nu, \qquad \mu=\sin^{-1}\left(\frac{1}{M}\right),$$

and the characteristic slopes are formed from $\tan(\theta+\mu)$ and $\tan(\theta-\mu)$. The code uses averages from
adjacent finite regions when intersecting characteristic lines, consistent with NASA TM X-1502.

With $N$ equal to `number_of_nodes`, the characteristic increment is

$$\Delta\nu=\frac{\nu_e}{2(N-1)}.$$

The throat and exit are included in the $N$ stored divergent-wall nodes. The following straight segment also contains
$N$ nodes including its shared junction with the MOC contour.

The MOC coordinates use a throat half-width of one, so the full nondimensional throat width is two. The reference-length
scale gives the physical opening $w_t=2k_s$. The planar geometric exit area ratio is the width ratio

$$\left(\frac{A_e}{A_t}\right)_{\mathrm{MOC}}=\frac{w_e}{w_t}.$$

Here $w_e$ is measured where the divergent wall ends and the straight upper wall begins. The ideal area ratio required
by the final ideal exit Mach is stored separately from this geometric ratio.

After the shaped divergent contour, the suction wall continues as a straight line in the nozzle-axis system. If
$(x_e,y_e)$ is the end of the nondimensional upper contour and $\alpha_N$ is `outlet_metal_angle`, measured from the
machine axis, the added straight length and circumferential nozzle width are

$$L_s=2y_e\tan\alpha_N, \qquad S_N=\frac{2y_e}{\cos\alpha_N}.$$

The converging subsonic portion upstream of the sharp throat is not designed by this class.

##### Conical de Laval nozzle

The conical route is axisymmetric and uses the perfect-gas area-Mach relation:

$$\frac{A}{A^{\ast}}=\frac{1}{M}
\left[\frac{2}{\gamma+1}\left(1+\frac{\gamma-1}{2}M^2\right)\right]^{\frac{\gamma+1}{2(\gamma-1)}}.$$

Circular area scales with radius or diameter squared, giving

$$\frac{w_e}{w_t}=\sqrt{\frac{A_e}{A_t}}, \qquad
\left(\frac{A_e}{A_t}\right)_{\mathrm{conical}}=\left(\frac{w_e}{w_t}\right)^2.$$

The meridional coordinates are normalized by throat diameter. The walls run from $y=\pm0.5$ at the throat to
$y=\pm0.5\sqrt{A_e/A_t}$ at the exit. The dimensional throat and exit widths are obtained by multiplying these
nondimensional diameters by $k_s$. For divergent half-angle $\theta_c$,

$$\frac{L_d}{w_t}=\frac{\sqrt{A_e/A_t}-1}{2\tan\theta_c}.$$

The suction wall has the same straight downstream line as used by the MOC contour. `number_of_nodes` sets the nodes on
both the conical divergent segment and this straight segment, including their shared junction. At every divergent node,
the local circular area ratio is inverted on the supersonic branch to obtain the stored ideal Mach number.
The existing axial node distribution avoids clustering stations near the sonic throat. Boundary-layer calculations,
shape correction and aftermixing are not performed for this contour.

#### Code implementation of `SupersonicStatorNozzle`

The base stator design follows this sequence:

1. `stator_nozzle.py` validates the contour-specific inputs and gets throat flow state.
2. For `"moc"`, `stator_geometry.py` builds the fixed-node characteristic net and retains the final wall contour. For
   `"conical"`, it evaluates the area ratio, exit radius and fixed-node straight walls.
3. `reference_length` establishes the dimensional coordinate scale; the circumferential nozzle width plus dimensional metal
   thickness determines the total pitch.
4. `stator_results.py` stores the nested nondimensional and dimensional nozzle shapes.

The files in `stator/` have the following roles:

| File | Role |
|---|---|
| `stator_nozzle.py` | Public class, reference-length scaling, contour selection and engineering outputs. |
| `stator_geometry.py` | NASA TM X-1502 characteristic construction and the alternative conical de Laval geometry. |
| `stator_results.py` | `NozzleShape`, `NozzleShapes` and `DimensionalNozzleShapes` containers. |

`design_ideal_stator_nozzle(...)` builds the planar MOC contour and `design_conical_stator_nozzle(...)` builds the
axisymmetric alternative. Both return an `IdealNozzleConstruction`, which contains a `NozzleShape`.
`NozzleShape.pressure_surface` and `NozzleShape.suction_surface` contain the two walls.
`NozzleShape.scaled(...)` returns a geometry-only scaled copy. `SupersonicStatorNozzle.dimensionalize()` applies the
reference-length factor and stores the ideal geometry plus the optional MOC corrected geometry under
`dimensional_shapes`. Each stator `SurfaceCoordinates` object
stores `absolute_flow_mach`, while `relative_flow_mach` is `None`. The `metal_angle` array is in degrees.

Additional nozzle design features of `stator_nozzle.py` are documented below.

### Boundary-layer correction

#### Geometry without BL correction

Both `SupersonicRotorBlade` and `SupersonicStatorNozzle` accept `calculate_boundary_layer=False`.
The default is `True`; conical stator nozzles always skip BL calculations.
Disabling this setting also sets `calculate_aftermixing=False` and skips the BL solver, displacement correction
and aftermixing. The uncorrected geometry
and its dimensional scale are calculated as usual, while both shape containers' `corrected` fields,
`pressure_boundary_layer`, `suction_boundary_layer`, `mixing_results`, `mixing_solution` and real outlet
states are `None`.

When BL calculation is disabled, `iterate_outlet_metal_angle`, rotor `match_real_outlet_mach`,
and stator `match_real_outlet_absolute_flow_mach` are automatically
set to `False`. A supplied `mixing_solution` override is cleared. One `UserWarning` lists the overridden options.
BL mode and initial turbulent thickness inputs are ignored and their stored attributes are set to `None`.
Requested outlet Mach and angle are used directly unless rotor thickness matching is enabled; that option still
matches the uncorrected shape when BL is disabled. The ideal construction requires supersonic Mach.

Rotor corrected pitch residuals, scalar trailing-edge thickness diagnostics and corrected CAD arrays
(`blade_profile_x_CAD`, `blade_profile_y_CAD`) are also `None`. Use `uncorrected_blade_profile_x_CAD`
and `uncorrected_blade_profile_y_CAD` for CAD export. The flow-state table omits aftermixed outlet rows.
The inlet-entry correction and optional starting calculation remain available because they are independent of BL.
Stator corrected exit area and thickness diagnostics are `None`.
Both classes' `plot()` methods display only the uncorrected shape in this mode, including the rotor's default
`corrected=True` call.

#### Common theory and implementation

The rotor and planar MOC stator use the same compressible integral boundary-layer solver in
`boundary_layer/boundary_layer_solver.py`. It follows the methods used by NASA TM X-2434 and NASA TM X-2343:

- the Cohen-Reshotko method from [NACA Report 1294](https://ntrs.nasa.gov/search.jsp?R=19930091005) for laminar flow;
- the Sasman-Cresci [compressible turbulent boundary-layer method](https://doi.org/10.2514/3.3378) for flow with
  pressure gradient and heat transfer.

The compressible displacement and momentum thicknesses represent the mass-flow and momentum deficits:

$$\delta^{\ast}=\int_0^\delta\left(1-\frac{\rho u}{\rho_e U_e}\right)dy,$$

$$\theta=\int_0^\delta\frac{\rho u}{\rho_e U_e}
\left(1-\frac{u}{U_e}\right)dy.$$

The solver reconstructs the local edge state from the surface Mach distribution using

$$\frac{T_e}{T_t}=\frac{1}{1+\frac{\gamma-1}{2}M_e^2}, \qquad
\frac{p_e}{p_t}=\left(\frac{T_e}{T_t}\right)^{\gamma/(\gamma-1)}.$$

The wall temperature is set equal to total temperature. The geometry uses
the frozen reference $\gamma$, while viscosity, heat capacity and conductivity are reevaluated through `Fluid` at the
local states.

The laminar method applies the Cohen-Reshotko transformation and correlation tables to the momentum integral
equation. It predicts neutral instability, transition and laminar separation. The turbulent method marches
the two coupled Sasman-Cresci integral equations for transformed momentum thickness and form factor with SciPy's
adaptive RK45 Runge-Kutta scheme. At natural transition, or at laminar separation, the code follows the legacy
`CTHET=1` choice: momentum thickness is conserved and the turbulent march starts immediately.
If transition first occurs at the final surface station, the turbulent initial values are returned at that station
without integrating a zero-length interval. Earlier stations retain their laminar results.

Transition initialization follows each row's NASA listing. When no positive transition Reynolds number `RTRAN` is
available, the rotor sets the transformed turbulent starting form factor to 1.4 (NASA TM X-2434, printed p. 40).
The stator substitutes `RTRAN=1000` in the correlation (NASA TM X-2343, printed p. 39). Both use the common
correlation when a positive `RTRAN` has been calculated, including when separation subsequently triggers transition.


Two inlet modes are available for the rotor and MOC stator. Omission of `boundary_layer_mode` selects natural
transition for these designs; the conical stator instead sets it to `None` and skips BL calculations:

| `boundary_layer_mode` | Required initialization |
|---|---|
| `"laminar_then_turbulent"` | Starts with zero thickness and predicts transition. | 
| `"fully_turbulent"` | Requires positive inlet $\delta^{\ast}$ and $\theta$ in metres, with $\delta^{\ast}>\theta$. |

The initial thicknesses are in metres. Each geometry trial divides them by its own physical scale before marching.
Their ratio is transformed to the incompressible form factor required by the turbulent correlation. Both classes march
directly on the same fixed-node surface mesh used to store and correct their geometry.

Both designers accept `smooth_corrected_profile=True` by default. Geometry correction uses the running maximum of
calculated displacement thickness along each surface:

$$\delta^{\ast}_{\mathrm{profile},i}=\max_{j\leq i}\delta^{\ast}_{j}.$$

If the calculated thickness decreases, including at laminar-to-turbulent transition, the offset holds its previous
maximum until the calculation exceeds it. This produces nondecreasing displacement offsets; plateaus can still have
changes in slope, so it does not guarantee continuous tangent or curvature. Set `smooth_corrected_profile=False`
to apply the calculated thickness directly. The running maximum is applied before the rotor's tangent projection.
Stator outlet extensions also use the monotonic offsets. This option has no effect when BL correction is disabled,
including conical nozzles.

`BoundaryLayerResult` retains the calculated displacement thickness, momentum thickness and form factor. Aftermixing
uses those calculated integral thicknesses and the corrected geometry; for the stator, the calculated exit thicknesses
are extrapolated over the actual extended wall length. The monotonic offset is a geometry adjustment, not a change to
the laminar or turbulent equations.

The laminar correlation table is generated to the application limit used by the NASA code: `CORLN=0.50` for rotor
surfaces and `CORLN=0.16` for a stator nozzle. If the surface solution extends beyond the relevant limit, the code
issues a `RuntimeWarning` and linearly extrapolates the table rather than silently clipping the calculation.

Each `BoundaryLayerResult` contains:

- `s_over_chord` and explicitly framed `freestream_absolute_flow_mach` or `freestream_relative_flow_mach`;
- `displacement_thickness_over_chord` and `momentum_thickness_over_chord`;
- compressible `form_factor` ($\delta^{\ast}/\theta$) and the local `regime`
  (`"laminar"`, `"turbulent"`, or `"separated"`);
- `transition_index`, which marks natural transition or the assumed turbulent reattachment at imminent laminar
  separation;
- `separation_index`, which marks the last stored station at or before a turbulent separation event. `None` means
  that no turbulent separation was reported; the earlier laminar separation index is not retained after reattachment.

The turbulent separation criterion is a transformed incompressible form factor of 2.8. This is not the same as a
returned `form_factor`. An initial turbulent state at or above this limit raises `BoundaryLayerError` with the message
`initial turbulent state is already separated`. Downstream of turbulent separation, the solver labels stations
`"separated"` and holds the last calculated thicknesses and form factor constant for plotting. These downstream values do not model separated-flow
growth.

#### Stator boundary-layer correction

This section applies only to `contour_method="moc"`. The stator march starts at the sonic sharp throat.
In natural-transition mode the throat thickness is therefore zero;
in fully turbulent mode the two specified thicknesses are throat values.

For the symmetric unrotated nozzle, the class performs one march along the upper wall. The pressure-side result is the
boundary layer ending at the divergent-contour exit; the suction-side result continues along the downstream straight
wall.
This reproduces the code in NASA TM X-2343 and avoids two inconsistent solutions on what begins as the
same ideal contour.

The stator boundary-layer solver marches directly on the assembled nozzle surface. `number_of_nodes` sets the
resolution of each divergent and straight-wall segment and must be an integer of at least 20. Consequently, the BL
results, ideal geometry and displacement correction all share the same stations. Before up to two `AFMIX` exit stations
are added, a divergent wall contains $N$ nodes and the complete suction wall contains $2N-1$ nodes.

The boundary layer correction is applied in the nozzle transverse direction:

$$y_{\mathrm{pressure,corr}}=y_{\mathrm{pressure}}-\delta^{\ast}_{\mathrm{profile}}, \qquad
y_{\mathrm{suction,corr}}=y_{\mathrm{suction}}+\delta^{\ast}_{\mathrm{profile}}.$$

It is a vertical offset in nozzle-axis coordinates. The suction-side straight wall segment is
then extended in two steps: first by displacement thickness at the end of the symmetrical section,
and second to account for continued thickness growth along the newly created segment. The corrected circumferential nozzle width
and the exit BL thicknesses are retained for the final mixed-out calculation. Zero-length extension steps do not add 
duplicate surface stations.

Both MOC shapes use the scale established by the uncorrected reference length. The corrected widths are therefore
allowed to increase with displacement thickness rather than being rescaled to the input `reference_length`.
Within each geometry trial, the correction increases the nozzle width while total pitch remains fixed.
The remaining corrected trailing-edge metal is therefore

$$t^{\ast}_{\mathrm{TE},c}=\max\left[0,
S^{\ast}_{\mathrm{total}}-S^{\ast}_{N,c}\right].$$

Equivalently, the BL-induced nozzle-width increase is subtracted from the uncorrected trailing-edge thickness. If the
increase consumes all specified metal, the thickness is limited to zero and the class issues a `RuntimeWarning`. The
corrected pitch and corrected remaining thickness are the only geometry inputs used by final stator aftermixing.

Stator controls and outputs are:

| Input or property | Meaning                                                      |
|---|--------------------------------------------------------------|
| `number_of_nodes` | Nodes on each divergent and straight-wall segment; default 101. |
| `calculate_boundary_layer` | Calculate MOC BL correction; default `True`. Set `False` for ideal geometry only. |
| `calculate_aftermixing` | Calculate the MOC mixed-out outlet state; default `True`. Set `False` for BL correction only. |
| `smooth_corrected_profile` | Hold profile displacement offsets at their running maximum; default `True`. |
| `boundary_layer_mode` | Natural-transition or fully turbulent BL.                    |
| `initial_turbulent_displacement_thickness` | Input throat $\delta^{\ast}$ in fully turbulent mode, in metres.  |
| `initial_turbulent_momentum_thickness` | Input throat $\theta$ in fully turbulent mode, in metres. |
| `pressure_boundary_layer`, `suction_boundary_layer` | Results evaluated directly on the nozzle surfaces. |
| `nondimensional_shapes.corrected` | Displacement-corrected geometry in throat-based coordinates. |
| `dimensional_shapes.corrected` | The same displacement-corrected geometry in metres. |
| `dimensional_corrected_exit_displacement_thickness` | Final extrapolated suction-side $\delta^{\ast}$, m. |
| `dimensional_corrected_exit_momentum_thickness` | Final extrapolated suction-side $\theta$, m. |

`stator.plot(dimensional=True, show_two_nozzles=True)` rotates both the ideal and corrected shapes by
`outlet_metal_angle` and displays coordinates in millimetres. By default, an adjacent passage is shifted upward by
the total pitch. A vertical segment across the remaining gap shows the trailing-edge metal between the passages.
Use `show_two_nozzles=False` for the single-passage view. Stored dimensional arrays remain in metres.

#### Rotor boundary-layer correction

The rotor performs independent marches along the pressure and suction surfaces, both beginning at the passage-entry
state. Both marches use the stations as MOC for the rotor blade construction. 

The solver returns displacement thickness normal to the local flow. The NASA-style blade-coordinate correction uses
its vertical component:

$$\Delta y=\frac{\delta^{\ast}_{\mathrm{profile}}}{|\cos\eta|},$$

where $\eta$ is the local surface tangent angle. The pressure surface moves upward and the suction surface downward,
away from the open passage. Inlet and outlet open pitches are then recalculated from the displaced endpoints and their
uniform-flow directions.

Without thickness matching, the existing aftermixing model estimates the remaining trailing-edge metal thickness as

$$t^{\ast}_{\mathrm{TE}}=\max\left[0,
t^{\ast}_{\mathrm{LE}}-\left(|\Delta y_{p,\mathrm{TE}}|+|\Delta y_{s,\mathrm{TE}}|\right)\right].$$

With `match_LE_and_TE_thickness=True`, the uncorrected and corrected shapes each close their own inlet/outlet
passage pitch, making the actual LE and TE thicknesses equal within each shape. The selected method varies
`outlet_metal_angle` or the ideal outlet Mach. With thickness matching enabled, the rotor aftermixing calculation
uses the prescribed LE thickness as the corrected blade's TE metal thickness when calculating outlet blockage,
since the two thicknesses are equal within the matching tolerance. Both methods are explained in the iterative
schemes section below.

Rotor controls and outputs are:

| Input or property | Meaning                                                            |
|---|--------------------------------------------------------------------|
| `number_of_nodes` | Nodes per MOC transition and circular arc; default 101. |
| `max_flow_turning_increment` | Largest final turning increment between adjacent MOC nodes, in degrees. |
| `smooth_corrected_profile` | Hold profile displacement offsets at their running maximum; default `True`. |
| `boundary_layer_mode` | Natural-transition or fully turbulent BL.                          |
| `initial_turbulent_displacement_thickness` | Inlet $\delta^{\ast}$ applied to both surfaces, in metres.              |
| `initial_turbulent_momentum_thickness` | Inlet $\theta$ applied to both surfaces, in metres.                |
| `pressure_boundary_layer`, `suction_boundary_layer` | Results evaluated directly on the MOC surfaces. |
| `nondimensional_shapes.corrected`, `dimensional_shapes.corrected` | Corrected passage in $r^{\ast}$ units and m. |
| `trailing_edge_thickness`, `dimensional_trailing_edge_thickness` | Remaining trailing-edge metal. |
| `corrected_passage_pitch_residual` | Corrected outlet minus inlet passage pitch in $r^{\ast}$ units. |

`blade.plot(dimensional=True, corrected=True)` plots the corrected geometry in millimetres;
`corrected=False` selects the ideal shape. `show_two_blades=True` completes the two blades surrounding the stored
passage. `blade_profile_x_CAD` and `blade_profile_y_CAD` contain the corrected single-blade outline in millimetres.

### Aftermixing

Both `SupersonicRotorBlade` and the MOC `SupersonicStatorNozzle` accept `calculate_aftermixing=True` by default.
For BL calculation and corrected geometry without aftermixing, pass these options to either constructor:

```python
calculate_boundary_layer=True,
calculate_aftermixing=False,
```

In this mode, the BL solver, displacement correction, dimensional corrected shapes and geometry diagnostics remain
available. Rotor corrected CAD profiles, corrected pitch residuals and LE/TE thickness matching also remain available;
stator corrected exit area and thickness diagnostics remain available. `mixing_results`, `mixing_solution`,
`supersonic_mixing_available` and the real aftermixed outlet Mach/angle properties are `None`, including the rotor's
`real_outlet_relative_axial_flow_mach`. Ideal outlet quantities, including axial Mach, are still calculated. The rotor
flow-state table omits aftermixed outlet rows.

Disabling aftermixing automatically sets `iterate_outlet_metal_angle`, rotor `match_real_outlet_mach` and stator
`match_real_outlet_absolute_flow_mach` to `False`, and clears a supplied `mixing_solution` override. One `UserWarning`
lists any overridden options. BL mode and initial thickness inputs are still validated and used. With mixed-flow
matching disabled, the requested outlet Mach and angle specify the ideal state unless rotor thickness matching is
enabled. The ideal outlet Mach must exceed one.

Aftermixing requires BL calculation: `calculate_boundary_layer=False` also sets the stored `calculate_aftermixing`
attribute to `False`, even if the latter argument is `True`. Conical nozzles always disable both calculations.

The `AFMIX` models in NASA TM X-2434 and NASA TM X-2343 replace the nonuniform boundary-layer wakes and finite
trailing-edge blockage by a uniform downstream state. They apply continuity, axial momentum, tangential momentum and
energy across the mixing plane. The result is an engineering estimate of mixed Mach number and flow angle.

For premixing Mach $M_1$ and direction $\alpha_1$, define the critical velocity ratio

$$q_1=M_1^{\ast}=\sqrt{\frac{\frac{\gamma+1}{2}M_1^2}{1+\frac{\gamma-1}{2}M_1^2}}$$

and the exit pitch projected onto the axial-normal plane

$$X_{X}=S\cos\alpha_1.$$

The displacement, momentum and metal blockage ratios are

$$D_{\delta}=\frac{\delta_{p}^{\ast}+\delta_{s}^{\ast}}{X_{X}}, \qquad
D_{\theta}=\frac{\theta_{p}+\theta_{s}}{X_{X}}, \qquad
D_{\mathrm{TE}}=\frac{t_{\mathrm{TE}}}{X_{X}}.$$

Following the legacy notation, the effective momentum and flow areas are

$$A=1-D_{\delta}-D_{\mathrm{TE}}-D_{\theta}, \qquad
A_1=1-D_{\delta}-D_{\mathrm{TE}}.$$

The conservation equations reduce to

$$C=\frac{(1-F_s)\frac{\gamma+1}{2\gamma}+
\cos^2\alpha_1\,Aq_1^2}{\cos\alpha_1\,A_1q_1}, \qquad
D=q_1\sin\alpha_1\frac{A}{A_1},$$

where

$$F_s=\frac{\gamma-1}{\gamma+1}q_1^2.$$

The downstream axial critical velocity ratio has two mathematical solutions:

$$q_{x,2}=\frac{\gamma C}{\gamma+1}\pm
\sqrt{\left(\frac{\gamma C}{\gamma+1}\right)^2-1+
\frac{\gamma-1}{\gamma+1}D^2}.$$

The minus sign gives the subsonic-axial solution. The plus sign gives the shockless supersonic-axial solution and is
available only when the premixing axial Mach $M_1\cos\alpha_1$ is at least one. The total downstream critical velocity
ratio, ordinary Mach and direction are

$$q_2=\sqrt{q_{x,2}^2+D^2}, \qquad
M_2=\sqrt{\frac{\frac{2}{\gamma+1}q_2^2}
{1-\frac{\gamma-1}{\gamma+1}q_2^2}}, \qquad
\alpha_2=\tan^{-1}\left(\frac{D}{q_{x,2}}\right).$$

By default, `mixing_solution` is omitted and the solution is selected automatically. Premixing axial Mach below one
uses the subsonic solution. At axial Mach equal to or greater than one, the shockless supersonic solution is used when
available. Set `mixing_solution="subsonic"` to force the subsonic solution. No supersonic override is provided because
automatic selection already chooses that solution whenever it is physical.

#### Rotor aftermixing

Rotor `AFMIX` is evaluated in the rotating frame using the corrected outlet pitch, the two surface thickness results
and the calculated trailing-edge thickness.

`mixing_results["subsonic"]` and `mixing_results["supersonic"]` contain explicitly named fields for each available
solution. They include `real_outlet_relative_flow_mach`, `real_outlet_relative_axial_flow_mach` and
`real_outlet_relative_flow_angle`. The selected-solution properties are:

| Property | Meaning |
|---|---|
| `real_outlet_relative_flow_mach`, `real_outlet_relative_flow_angle` | Selected relative mixed state. |
| `ideal_outlet_relative_axial_flow_mach` | Relative axial Mach before mixing. |
| `supersonic_mixing_available` | Whether the shockless supersonic solution is physically available. |
| `mixing_solution` | Solution selected for the final design. |

#### Stator aftermixing

Stator aftermixing applies only to `contour_method="moc"`; it is disabled for conical de Laval nozzles.
The stator is stationary, so nozzle flow is already in the absolute frame. The input `trailing_edge_thickness`
specifies the uncorrected circumferential metal thickness in metres. Boundary-layer correction widens the
nozzle exit width and reduces the remaining metal as described above. Final `mixing_results` uses only the corrected pitch,
corrected remaining trailing-edge thickness and corrected or extrapolated BL thicknesses.

Both circumferential stator pitch and trailing-edge thickness are projected normal to the premixing flow. Their cosine
factors cancel, so the metal blockage contribution can also be written

$$D_{\mathrm{TE,stator}}=\frac{t_{\mathrm{TE},c}}{S_{N,c}}.$$

The selected flow solution is stored under `mixing_solution` as `supersonic` or `subsonic`.
The selected final values are available as `real_outlet_absolute_flow_mach` and `real_outlet_absolute_flow_angle`,
with `ideal_outlet_absolute_axial_flow_mach` and `supersonic_mixing_available` providing additional information.

### Iterative schemes

By default, the requested outlet flow angle and Mach define the ideal premixing state. The optional matching schemes
instead interpret one or both requested quantities as real aftermixed targets and vary the metal angle or passage outlet
flow Mach needed to reach them. A separate rotor thickness-matching scheme varies outlet metal angle or ideal outlet
Mach to match LE and TE thickness independently in each shape.

#### Rotor iterative schemes

Three rotor schemes are available.

Both mixed-flow matching schemes target rotor-relative aftermixed quantities.

##### Mixed-flow angle matching

Set

```python
iterate_outlet_metal_angle=True
```

to vary `outlet_metal_angle`, stored in the stationary frame, until the real aftermixed relative flow angle matches
the requested relative outlet flow angle:

$$\beta_{\mathrm{mixed}}-\beta_{\mathrm{requested}}=0.$$

The solver starts from the requested relative outlet direction. SciPy's bounded, derivative-based nonlinear
least-squares method minimizes the residual.

If `requested_outlet_relative_flow_mach` is supplied without Mach matching, it remains the specified ideal premixing
Mach throughout the angle iteration. If it is omitted, `ideal_outlet_relative_flow_mach` remains equal to
`ideal_inlet_relative_flow_mach`.

##### Coupled mixed-flow angle and Mach matching

Set all three controls

```python
iterate_outlet_metal_angle=True
match_real_outlet_mach=True
requested_outlet_relative_flow_mach=2.50  # desired rotor-relative mixed Mach
```

SciPy's bounded, derivative-based nonlinear least-squares method varies `ideal_outlet_relative_flow_mach` and
`outlet_metal_angle` until both relative residuals vanish:

$$M_{\mathrm{mixed,rel}}-M_{\mathrm{target,rel}}=0, \qquad
\beta_{\mathrm{mixed}}-\beta_{\mathrm{target}}=0.$$

The final premixing values remain available as `ideal_outlet_relative_flow_mach` and
`ideal_outlet_relative_flow_angle`. The Mach-target flag requires `iterate_outlet_metal_angle=True` and a supplied
`requested_outlet_relative_flow_mach`.

##### Matching leading- and trailing-edge thickness

`match_LE_and_TE_thickness` (default `False`) ensures that LE and TE thickness values are equal
Enable angle matching with:

```python
match_LE_and_TE_thickness=True,
match_thickness_with_angle=True,   # default
match_thickness_with_mach=False,   # default
```

This varies `outlet_metal_angle`, holding the ideal outlet Mach fixed at `requested_outlet_relative_flow_mach`
(or `ideal_inlet_relative_flow_mach` if omitted). The requested outlet angle is only the starting estimate.
Alternatively, select Mach matching with:

```python
match_LE_and_TE_thickness=True,
match_thickness_with_angle=False,
match_thickness_with_mach=True,
```

This holds `outlet_metal_angle` at `requested_outlet_relative_flow_angle` and varies the ideal outlet Mach.
The requested outlet Mach, or the inlet Mach when omitted, supplies the starting estimate. Exactly one method must
be true when the parent option is enabled; both method flags are inactive when the parent is false.

Each shape is solved independently with bounded nonlinear least squares, using its own residual:

$$G^{\ast}_{\mathrm{out,uncorr}}-G^{\ast}_{\mathrm{in,uncorr}}=0, \qquad
G^{\ast}_{\mathrm{out,corr}}-G^{\ast}_{\mathrm{in,corr}}=0.$$

Both residuals must satisfy a dimensional tolerance of $10^{-6}$ m. Thickness matching makes the LE and TE metal
thicknesses equal in the plotted and exported profiles. For the corrected shape, the matching accounts for BL
displacement at both the inlet and outlet. The two shapes generally require different final angles (angle mode) or Mach
numbers (Mach mode). `boundary_layer_reference_shape` stores the inviscid geometry used to generate the final BL-corrected shape.
Because thickness matching is performed separately for each shape, this reference geometry may differ from the stored
uncorrected shape.

The final values are stored on each shape:

```python
uncorrected = blade.nondimensional_shapes.uncorrected
uncorrected.ideal_outlet_relative_flow_mach
uncorrected.outlet_metal_angle
uncorrected.leading_edge_thickness
uncorrected.trailing_edge_thickness
uncorrected.thickness_matching_iteration_count

corrected = blade.nondimensional_shapes.corrected  # None when BL calculation is disabled
# The same fields are available on corrected and on both dimensional shapes.
```

`blade.ideal_outlet_relative_flow_mach` and `blade.outlet_metal_angle` report the final corrected design values when BL
is enabled, and the uncorrected state otherwise. `corrected_passage_pitch_residual` and `passage_pitch_residual`
report corrected outlet minus corrected inlet pitch. The residual for uncorrected shape is
`uncorrected.outlet_passage_pitch - uncorrected.inlet_passage_pitch`.

Thickness matching is incompatible with `iterate_outlet_metal_angle=True` or `match_real_outlet_mach=True`.
With `calculate_boundary_layer=False`, only the uncorrected shape is matched; no BL or aftermixing trials are run.
A design without a feasible matching solution raises `DesignConvergenceError`.

#### Stator iterative schemes

The MOC stator provides two mixed-out closure levels. These are disabled for conical de Laval nozzles.

##### Mixed-flow angle matching

Set

```python
iterate_outlet_metal_angle=True
```

to vary `outlet_metal_angle` until `real_outlet_absolute_flow_angle` reaches the requested value:

$$\alpha_{\mathrm{mixed}}-\alpha_{\mathrm{requested}}=0.$$

SciPy's bounded, derivative-based nonlinear least-squares method varies the metal angle from the requested direction.
The ideal construction flow Mach remains `requested_outlet_absolute_flow_mach`; the converged metal angle is stored as
`outlet_metal_angle`.

##### Coupled mixed-flow angle and Mach matching

Set

```python
iterate_outlet_metal_angle=True
match_real_outlet_absolute_flow_mach=True
```

to reinterpret `requested_outlet_absolute_flow_mach` as the requested real aftermixed flow Mach. SciPy's bounded,
derivative-based nonlinear least-squares method varies `outlet_metal_angle` and
`ideal_outlet_absolute_flow_mach` until

$$M_{\mathrm{mixed}}-M_{\mathrm{requested}}=0, \qquad
\alpha_{\mathrm{mixed}}-\alpha_{\mathrm{requested}}=0.$$

These matching schemes are available only for MOC nozzles; both iteration flags must remain false for conical nozzles.
For every MOC trial, the nozzle contour is rebuilt for the new ideal (premixed flow) exit Mach. The converged premixing value is
stored as `ideal_outlet_absolute_flow_mach`, while `requested_outlet_absolute_flow_mach` retains the target. The
corresponding aftermixed value is `real_outlet_absolute_flow_mach`.
`match_real_outlet_absolute_flow_mach=True` requires
`iterate_outlet_metal_angle=True`.

By default, each stator iteration trial selects its mixing solution based on that trial's
`ideal_outlet_absolute_axial_flow_mach`. The user can apply `mixing_solution="subsonic"` to every trial to force
subsonic mixing solution.

## License

SupersonicTurbineBlading is licensed under the GNU General Public License, version 3 only (`GPL-3.0-only`). See
[LICENSE](LICENSE) for the complete terms.
