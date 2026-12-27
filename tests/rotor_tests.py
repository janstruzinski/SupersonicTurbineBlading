import math
from dataclasses import replace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from SupersonicTurbineBlading import Fluid, SupersonicRotorBlade
from SupersonicTurbineBlading.gas_dynamics import isentropic_area_ratio, mach_from_prandtl_meyer, prandtl_meyer_angle
from SupersonicTurbineBlading.rotor import rotor_blade as rotor_blade_module
from SupersonicTurbineBlading.rotor.rotor_geometry import design_ideal_geometry
from SupersonicTurbineBlading.rotor.rotor_starting import calculate_starting_limit


def make_blade(**overrides):
    inputs = dict(
        ideal_inlet_relative_flow_mach=2.504360667997334,
        ideal_inlet_relative_flow_angle=67.51785165579383,
        requested_outlet_relative_flow_angle=-64.51952926654342,
        lower_surface_relative_flow_mach=1.75,
        upper_surface_relative_flow_mach=2.95,
        blade_count=36,
        mean_radius=0.20,
        rotational_speed_rpm=6000.0,
        fluid=Fluid(["Air"], [1.0]),
        inlet_total_temperature=1000.0,
        inlet_total_pressure=1.0e6,
        number_of_nodes=31,
        iterate_outlet_metal_angle=False,
        calculate_starting=False,
        boundary_layer_mode="fully_turbulent",
        initial_turbulent_displacement_thickness=2.4e-4,
        initial_turbulent_momentum_thickness=6.0e-5,
    )
    inputs.update(overrides)
    return SupersonicRotorBlade(**inputs)


@pytest.mark.parametrize("smoothing", [None, True, False])
def test_rotor_profile_holds_previous_thickness_until_recovery(monkeypatch, smoothing):
    original_solver = rotor_blade_module.solve_boundary_layer
    calculated = []

    def solver_with_thickness_drops(**kwargs):
        result = original_solver(**kwargs)
        # Recover past two local peaks, then finish below the last maximum.
        factor = 1.0 + len(calculated)
        displacement = np.full_like(result.displacement_thickness_over_chord, 5.0e-4)
        displacement[:7] = np.array([1.0, 3.0, 2.0, 2.5, 4.0, 3.5, 6.0]) * 1.0e-4
        displacement *= factor
        result = replace(result, displacement_thickness_over_chord=displacement,
                         form_factor=displacement / result.momentum_thickness_over_chord)
        calculated.append((displacement.copy(), result.momentum_thickness_over_chord.copy()))
        return result

    monkeypatch.setattr(rotor_blade_module, "solve_boundary_layer", solver_with_thickness_drops)
    options = {} if smoothing is None else {"smooth_corrected_profile": smoothing}
    blade = make_blade(calculate_aftermixing=False, **options)
    assert blade.smooth_corrected_profile is (smoothing is not False)
    ideal = blade.boundary_layer_reference_shape
    corrected = blade.nondimensional_shapes.corrected
    for index, (name, sign) in enumerate((("pressure_surface", 1.0), ("suction_surface", -1.0))):
        ideal_surface = getattr(ideal, name)
        corrected_surface = getattr(corrected, name)
        normal_offset = (sign * (corrected_surface.y - ideal_surface.y)
                         * np.abs(np.cos(np.radians(ideal_surface.metal_angle))) / ideal.chord)
        raw_displacement, raw_momentum = calculated[index]
        expected = raw_displacement.copy()
        if smoothing is not False:
            expected[:] = 6.0e-4 * (index + 1)
            expected[:7] = np.array([1.0, 3.0, 3.0, 3.0, 4.0, 4.0, 6.0]) * 1.0e-4 * (index + 1)
        np.testing.assert_allclose(normal_offset, expected, atol=1.0e-14)
        boundary_layer = (blade.pressure_boundary_layer, blade.suction_boundary_layer)[index]
        np.testing.assert_array_equal(boundary_layer.displacement_thickness_over_chord, raw_displacement)
        np.testing.assert_array_equal(boundary_layer.momentum_thickness_over_chord, raw_momentum)


def test_fluid_uses_explicit_ideal_gas_mixing_rules():
    fluid = Fluid(["Nitrogen", "Oxygen"], [0.75, 0.25])
    state = fluid.properties(500.0, 2.0e5)

    expected_density = state.pressure / (fluid.specific_gas_constant * state.temperature)
    expected_cp = sum(
        fraction * component_cp
        for fraction, component_cp in zip(fluid.mass_fractions, state.component_specific_heats_cp)
    )
    expected_viscosity = sum(
        fraction * component_viscosity
        for fraction, component_viscosity in zip(fluid.mass_fractions, state.component_dynamic_viscosities)
    )

    assert math.isclose(sum(fluid.mole_fractions), 1.0, rel_tol=1.0e-14)
    assert math.isclose(state.density, expected_density, rel_tol=1.0e-14)
    assert math.isclose(state.specific_heat_cp, expected_cp, rel_tol=1.0e-14)
    assert math.isclose(state.dynamic_viscosity, expected_viscosity, rel_tol=1.0e-14)
    assert math.isclose(state.specific_heat_cv, state.specific_heat_cp - fluid.specific_gas_constant, rel_tol=1.0e-14)


def test_fluid_rejects_invalid_composition():
    try:
        Fluid(["Nitrogen", "Oxygen"], [0.7, 0.2])
    except ValueError as error:
        assert "sum to one" in str(error)
    else:
        raise AssertionError("invalid mass fractions were accepted")


def test_rotor_uses_rocket_turbines_gas():
    IdealGas = pytest.importorskip("IdealGas").IdealGas
    gas = IdealGas(T_min=300.0, T_max=1100.0, species=["Nitrogen", "Oxygen"],
                   mass_fractions=[0.767, 0.233], cea_species=["N2", "O2"])
    blade = make_blade(fluid=Fluid(ideal_gas=gas))
    assert blade.gamma == gas.gamma
    assert blade.inlet_total_fluid_state.specific_heat_cp == gas.Cp
    assert blade.inlet_total_fluid_state.dynamic_viscosity == gas.calculate_dynamic_viscosity(1000.0)
    assert blade.inlet_total_fluid_state.thermal_conductivity == gas.calculate_thermal_conductivity(1000.0)
    assert np.all(np.isfinite(blade.suction_boundary_layer.displacement_thickness_over_chord))


def test_prandtl_meyer_round_trip():
    for mach in (1.01, 1.5, 2.5, 5.0):
        recovered = mach_from_prandtl_meyer(prandtl_meyer_angle(mach, 1.4), 1.4)
        assert math.isclose(recovered, mach, rel_tol=1.0e-10)


def test_nasa_tm_x_2434_example_geometry_regression():
    # Table II input: nu_in=nu_out=39.1203 deg, nu_low=19.1203 deg,
    # nu_up=49.1203 deg, beta_in=70 deg.  The listed final beta_out is
    # approximately -61.13 deg.
    gamma = 1.4
    shape = design_ideal_geometry(
        real_inlet_relative_flow_mach=mach_from_prandtl_meyer(math.radians(39.1203), gamma),
        ideal_outlet_relative_flow_mach=mach_from_prandtl_meyer(math.radians(39.1203), gamma),
        lower_surface_relative_flow_mach=mach_from_prandtl_meyer(math.radians(19.1203), gamma),
        upper_surface_relative_flow_mach=mach_from_prandtl_meyer(math.radians(49.1203), gamma),
        real_inlet_relative_flow_angle=70.0,
        ideal_outlet_relative_flow_angle=-61.13,
        inlet_metal_angle=70.0,
        outlet_metal_angle=-61.13,
        number_of_nodes=201,
        gamma=gamma,
    )
    assert math.isclose(shape.inlet_passage_pitch, 0.59436, rel_tol=4.0e-4)
    assert math.isclose(shape.chord / shape.inlet_passage_pitch, 2.7603, rel_tol=4.0e-4)
    assert math.isclose(shape.chord / shape.outlet_passage_pitch, 3.8966, rel_tol=4.0e-4)


@pytest.mark.parametrize(
    (
        "case_name",
        "gamma",
        "inlet_prandtl_meyer_angle",
        "lower_prandtl_meyer_angle",
        "upper_prandtl_meyer_angle",
        "total_flow_turning_angle",
        "reported_solidity",
    ),
    [
        ("8a", 1.4, 12.0, 0.0, 26.0, 130.0, 2.26),
        ("8b", 1.4, 12.0, 4.0, 26.0, 130.0, 3.06),
        ("8c", 1.4, 12.0, 8.0, 26.0, 130.0, 4.02),
        ("8d", 1.4, 12.0, 0.0, 77.0, 130.0, 1.96),
        ("8e", 1.4, 12.0, 0.0, 26.0, 110.0, 2.96),
        ("8f", 1.4, 12.0, 0.0, 26.0, 150.0, 1.39),
        ("9a", 1.4, 39.0, 0.0, 59.0, 130.0, 1.92),
        ("9b", 1.4, 39.0, 12.0, 59.0, 130.0, 2.56),
        ("9c", 1.4, 39.0, 18.0, 59.0, 130.0, 3.07),
        ("9d", 1.4, 39.0, 18.0, 104.0, 130.0, 2.95),
        ("9e", 1.4, 39.0, 21.0, 59.0, 120.0, 4.05),
        ("9f", 1.4, 39.0, 21.0, 59.0, 140.0, 2.76),
        ("10a", 1.4, 59.0, 12.0, 100.0, 130.0, 2.30),
        ("10b", 1.4, 59.0, 34.0, 100.0, 130.0, 3.49),
        ("10c", 1.4, 59.0, 45.0, 100.0, 130.0, 5.56),
        ("10d", 1.4, 59.0, 34.0, 59.0, 130.0, 3.97),
        ("10e", 1.4, 59.0, 40.0, 77.0, 130.0, 4.48),
        ("10f", 1.4, 59.0, 40.0, 77.0, 150.0, 2.65),
        ("11a", 1.4, 77.0, 39.0, 110.0, 130.0, 3.11),
        ("11b", 1.4, 77.0, 45.0, 110.0, 130.0, 3.48),
        ("11c", 1.4, 77.0, 58.0, 110.0, 130.0, 5.57),
        ("11d", 1.4, 77.0, 58.0, 77.0, 130.0, 6.32),
        ("11e", 1.4, 77.0, 62.0, 91.0, 140.0, 5.78),
        ("11f", 1.4, 77.0, 62.0, 91.0, 160.0, 2.81),
        ("12a", 1.3, 43.0, 0.0, 68.0, 130.0, 1.85),
        ("12b", 1.3, 43.0, 13.0, 68.0, 130.0, 2.38),
        ("12c", 1.3, 43.0, 19.0, 68.0, 130.0, 2.77),
        ("12d", 1.3, 43.0, 19.0, 108.0, 130.0, 2.70),
        ("12e", 1.3, 43.0, 25.0, 59.0, 120.0, 4.16),
        ("12f", 1.3, 43.0, 25.0, 59.0, 140.0, 2.85),
        ("13a", 1.66, 32.0, 0.0, 45.0, 130.0, 2.11),
        ("13b", 1.66, 32.0, 10.0, 45.0, 130.0, 3.01),
        ("13c", 1.66, 32.0, 15.0, 45.0, 130.0, 3.72),
        ("13d", 1.66, 32.0, 15.0, 89.0, 130.0, 3.47),
        ("13e", 1.66, 32.0, 15.0, 45.0, 120.0, 4.39),
        ("13f", 1.66, 32.0, 15.0, 45.0, 140.0, 3.00),
    ],
    ids=lambda value: str(value),
)
def test_nasa_tn_d_4422_impulse_blade_solidities(
    case_name,
    gamma,
    inlet_prandtl_meyer_angle,
    lower_prandtl_meyer_angle,
    upper_prandtl_meyer_angle,
    total_flow_turning_angle,
    reported_solidity,
):
    """Reproduce the ideal zero-edge-thickness cases in NASA TN D-4422, figures 8--13."""

    mach = lambda angle: mach_from_prandtl_meyer(math.radians(angle), gamma)
    inlet_flow_angle = 0.5 * total_flow_turning_angle
    shape = design_ideal_geometry(
        real_inlet_relative_flow_mach=mach(inlet_prandtl_meyer_angle),
        ideal_outlet_relative_flow_mach=mach(inlet_prandtl_meyer_angle),
        lower_surface_relative_flow_mach=mach(lower_prandtl_meyer_angle),
        upper_surface_relative_flow_mach=mach(upper_prandtl_meyer_angle),
        real_inlet_relative_flow_angle=inlet_flow_angle,
        ideal_outlet_relative_flow_angle=-inlet_flow_angle,
        inlet_metal_angle=inlet_flow_angle,
        outlet_metal_angle=-inlet_flow_angle,
        number_of_nodes=201,
        gamma=gamma,
    )

    assert case_name
    # NASA TN D-4422 reports solidity to two decimal places. The fixed-node
    # integration also differs slightly from the legacy variable-increment mesh.
    assert abs(shape.chord / shape.inlet_passage_pitch - reported_solidity) <= 2.0e-2
    assert np.all(np.isfinite(shape.pressure_surface.x))
    assert np.all(np.isfinite(shape.pressure_surface.y))
    assert np.all(np.isfinite(shape.suction_surface.x))
    assert np.all(np.isfinite(shape.suction_surface.y))


def test_object_stores_ideal_and_corrected_shapes():
    blade = make_blade()
    assert blade.calculate_boundary_layer is True
    assert blade.calculate_aftermixing is True
    uncorrected = blade.nondimensional_shapes.uncorrected
    corrected = blade.nondimensional_shapes.corrected
    assert uncorrected.coordinate_scale == "vortex sonic radius r*"
    assert corrected.coordinate_scale == "vortex sonic radius r*"
    assert len(blade.pressure_boundary_layer.s_over_chord) == len(uncorrected.pressure_surface.x)
    assert len(blade.suction_boundary_layer.s_over_chord) == len(uncorrected.suction_surface.x)
    assert np.allclose(uncorrected.pressure_surface.x, corrected.pressure_surface.x)
    assert not np.allclose(uncorrected.pressure_surface.y, corrected.pressure_surface.y)
    assert blade.pressure_boundary_layer.regime[0] == "turbulent"
    assert blade.gamma == blade.inlet_static_fluid_state.gamma
    assert not math.isclose(blade.gamma, blade.inlet_total_fluid_state.gamma, rel_tol=1.0e-4)
    assert blade.prandtl_number == blade.inlet_static_fluid_state.prandtl_number
    assert blade.inlet_metal_angle == blade.real_inlet_relative_flow_angle
    assert blade.outlet_metal_angle == blade.ideal_outlet_relative_flow_angle
    assert uncorrected.pressure_surface.absolute_flow_mach is None
    assert uncorrected.pressure_surface.relative_flow_mach is not None
    assert blade.pressure_boundary_layer.freestream_absolute_flow_mach is None
    assert blade.pressure_boundary_layer.freestream_relative_flow_mach is not None
    assert not hasattr(blade, "pressure_boundary_layer_marching")
    assert not hasattr(blade, "suction_boundary_layer_marching")
    assert not hasattr(blade, "boundary_layer_pressure_station_count")
    assert not hasattr(blade, "boundary_layer_suction_station_count")
    inlet_speed_of_sound = blade.inlet_static_fluid_state.speed_of_sound
    relative_inlet_speed = blade.ideal_inlet_relative_flow_mach * inlet_speed_of_sound
    relative_inlet_flow_angle = math.radians(blade.ideal_inlet_relative_flow_angle)
    absolute_inlet_axial_velocity = relative_inlet_speed * math.cos(relative_inlet_flow_angle)
    absolute_inlet_tangential_velocity = (
        relative_inlet_speed * math.sin(relative_inlet_flow_angle) + blade.wheel_speed)
    absolute_inlet_flow_mach = math.hypot(
        absolute_inlet_axial_velocity, absolute_inlet_tangential_velocity) / inlet_speed_of_sound
    expected_static_temperature = blade.inlet_total_temperature / (
        1.0 + 0.5 * (blade.gamma - 1.0) * absolute_inlet_flow_mach**2)
    assert math.isclose(blade.inlet_static_temperature, expected_static_temperature, rel_tol=1.0e-10)
    assert math.isclose(
        blade.pressure_boundary_layer.displacement_thickness_over_chord[0],
        2.4e-4 / blade.dimensional_chord,
        rel_tol=1.0e-12,
    )
    assert math.isclose(
        blade.pressure_boundary_layer.momentum_thickness_over_chord[0], 6.0e-5 / blade.dimensional_chord,
        rel_tol=1.0e-12
    )


@pytest.mark.parametrize("thickness_ratio", [0.0, 0.20])
def test_rotor_without_boundary_layer_keeps_only_ideal_geometry(monkeypatch, thickness_ratio):
    import matplotlib.pyplot as plt

    reference = make_blade(leading_edge_thickness_over_total_pitch=thickness_ratio)

    def unexpected_call(*args, **kwargs):
        pytest.fail("disabled BL must skip the BL solver, correction, aftermixing and outlet iterations")

    monkeypatch.setattr(rotor_blade_module, "solve_boundary_layer", unexpected_call)
    for name in ("_correct_shape", "_aftermixing", "_select_mixing_result",
                 "_solve_outlet_metal_angle_for_target_flow", "_solve_outlet_metal_angle_and_flow_mach_targets",
                 "_solve_thickness_match"):
        monkeypatch.setattr(SupersonicRotorBlade, name, unexpected_call)
    blade = make_blade(calculate_boundary_layer=False, leading_edge_thickness_over_total_pitch=thickness_ratio,
                       initial_turbulent_displacement_thickness=None, initial_turbulent_momentum_thickness=None,
                       calculate_starting=True)

    assert blade.calculate_boundary_layer is False
    assert blade.calculate_aftermixing is False
    for name in ("boundary_layer_mode", "initial_turbulent_displacement_thickness",
                 "initial_turbulent_momentum_thickness", "pressure_boundary_layer", "suction_boundary_layer",
                 "mixing_results", "mixing_solution", "real_outlet_relative_flow_mach",
                 "real_outlet_relative_flow_angle", "real_outlet_relative_axial_flow_mach",
                 "supersonic_mixing_available", "corrected_passage_pitch_residual", "passage_pitch_residual",
                 "trailing_edge_thickness", "dimensional_trailing_edge_thickness",
                 "trailing_edge_vertical_boundary_layer_height", "blade_profile_x_CAD", "blade_profile_y_CAD"):
        assert getattr(blade, name) is None
    assert blade.nondimensional_shapes.corrected is None
    assert blade.dimensionalize().corrected is None
    assert blade.starting_result is not None
    assert blade.outlet_metal_angle == blade.requested_outlet_relative_flow_angle
    assert blade.ideal_outlet_relative_flow_mach == blade.ideal_inlet_relative_flow_mach
    assert blade.dimensional_chord == reference.dimensional_chord
    assert blade.dimensional_leading_edge_thickness == reference.dimensional_leading_edge_thickness
    assert np.array_equal(blade.uncorrected_blade_profile_x_CAD, reference.uncorrected_blade_profile_x_CAD)
    assert np.array_equal(blade.uncorrected_blade_profile_y_CAD, reference.uncorrected_blade_profile_y_CAD)
    for name in ("pressure_surface", "suction_surface"):
        surface = getattr(blade.nondimensional_shapes.uncorrected, name)
        expected = getattr(reference.nondimensional_shapes.uncorrected, name)
        assert np.array_equal(surface.x, expected.x)
        assert np.array_equal(surface.y, expected.y)
    assert len(blade.flow_state_table.rows) == 6
    assert "Real Mach number at the blade outlet" not in str(blade.flow_state_table)
    assert math.isfinite(blade.ideal_outlet_relative_axial_flow_mach)
    for dimensional in (False, True):
        for corrected in (False, True):
            figure, axes = blade.plot(dimensional=dimensional, corrected=corrected, show=False)
            assert axes.get_legend_handles_labels()[1] == ["uncorrected"]
            assert len(axes.lines) == 8
            plt.close(figure)


def test_rotor_without_aftermixing_preserves_boundary_layers_and_corrected_geometry(monkeypatch):
    import matplotlib.pyplot as plt

    reference = make_blade()

    def unexpected_call(*args, **kwargs):
        pytest.fail("disabled aftermixing must skip mixing calculations and solution selection")

    monkeypatch.setattr(SupersonicRotorBlade, "_aftermixing", unexpected_call)
    monkeypatch.setattr(SupersonicRotorBlade, "_select_mixing_result", unexpected_call)
    blade = make_blade(calculate_aftermixing=False, calculate_starting=True)
    blade.dimensionalize()
    reference.dimensionalize()

    assert blade.calculate_boundary_layer is True
    assert blade.calculate_aftermixing is False
    assert blade.starting_result is not None
    for name in ("mixing_results", "mixing_solution", "real_outlet_relative_flow_mach",
                 "real_outlet_relative_flow_angle", "real_outlet_relative_axial_flow_mach",
                 "supersonic_mixing_available"):
        assert getattr(blade, name) is None
    for name in ("pressure_boundary_layer", "suction_boundary_layer"):
        result = getattr(blade, name)
        expected = getattr(reference, name)
        np.testing.assert_array_equal(result.displacement_thickness_over_chord,
                                      expected.displacement_thickness_over_chord)
        np.testing.assert_array_equal(result.momentum_thickness_over_chord,
                                      expected.momentum_thickness_over_chord)
    for shapes in ("nondimensional_shapes", "dimensional_shapes"):
        for surface in ("pressure_surface", "suction_surface"):
            result = getattr(getattr(blade, shapes).corrected, surface)
            expected = getattr(getattr(reference, shapes).corrected, surface)
            np.testing.assert_array_equal(result.x, expected.x)
            np.testing.assert_array_equal(result.y, expected.y)
    for name in ("trailing_edge_thickness", "dimensional_trailing_edge_thickness",
                 "trailing_edge_vertical_boundary_layer_height", "corrected_passage_pitch_residual",
                 "passage_pitch_residual", "ideal_outlet_relative_axial_flow_mach"):
        assert getattr(blade, name) == getattr(reference, name)
    np.testing.assert_array_equal(blade.blade_profile_x_CAD, reference.blade_profile_x_CAD)
    np.testing.assert_array_equal(blade.blade_profile_y_CAD, reference.blade_profile_y_CAD)
    assert blade.boundary_layer_reference_shape is not None
    assert len(blade.flow_state_table.rows) == 6
    assert "Real Mach number at the blade outlet" not in str(blade.flow_state_table)
    figure, axes = blade.plot(show=False)
    assert "BL corrected" in axes.get_legend_handles_labels()[1]
    plt.close(figure)


@pytest.mark.parametrize("disabled_setting", ["calculate_boundary_layer", "calculate_aftermixing"])
@pytest.mark.parametrize("options", [
    {"iterate_outlet_metal_angle": True},
    {"match_real_outlet_mach": True},
    {"mixing_solution": "subsonic"},
    {"mixing_solution": "invalid"},
    {"iterate_outlet_metal_angle": True, "match_real_outlet_mach": True,
     "mixing_solution": "subsonic"},
])
def test_rotor_disabled_calculations_override_dependent_controls_with_warning(monkeypatch, disabled_setting, options):
    def unexpected_call(*args, **kwargs):
        pytest.fail("disabled mixed-flow controls must never run outlet iterations")

    for name in ("_solve_outlet_metal_angle_for_target_flow", "_solve_outlet_metal_angle_and_flow_mach_targets",
                 "_solve_thickness_match"):
        monkeypatch.setattr(SupersonicRotorBlade, name, unexpected_call)
    with pytest.warns(UserWarning, match=f"{disabled_setting}=False disables") as captured:
        blade = make_blade(**{disabled_setting: False}, **options)
    assert len(captured) == 1
    for name in options:
        assert name in str(captured[0].message)
    assert blade.iterate_outlet_metal_angle is False
    assert blade.match_real_outlet_mach is False
    assert blade.match_LE_and_TE_thickness is False
    assert blade.mixing_solution is None
    assert blade._mixing_solution_override is None
    assert blade.calculate_aftermixing is False
    assert blade.calculate_boundary_layer is (disabled_setting != "calculate_boundary_layer")
    assert blade.outlet_metal_angle == blade.requested_outlet_relative_flow_angle


@pytest.mark.parametrize("setting", ["calculate_boundary_layer", "calculate_aftermixing", "smooth_corrected_profile"])
@pytest.mark.parametrize("value", [None, 0, "False"])
def test_rotor_requires_boolean_calculation_settings(setting, value):
    with pytest.raises(TypeError, match=f"{setting} must be a bool"):
        make_blade(**{setting: value})


@pytest.mark.parametrize("options, message", [
    ({"boundary_layer_mode": "invalid"}, "invalid boundary_layer_mode"),
    ({"initial_turbulent_momentum_thickness": None}, "fully_turbulent mode requires"),
])
def test_rotor_without_aftermixing_still_validates_boundary_layer_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        make_blade(calculate_aftermixing=False, **options)


def test_rotor_scalar_flow_results_use_the_relative_frame():
    with pytest.warns(RuntimeWarning, match="limited to zero"):
        blade = make_blade(leading_edge_thickness_over_total_pitch=0.05)

    for station in ("ideal_inlet", "real_inlet", "ideal_outlet", "real_outlet"):
        for quantity in ("flow_angle", "flow_mach"):
            assert hasattr(blade, f"{station}_relative_{quantity}")
    assert hasattr(blade, "ideal_outlet_relative_axial_flow_mach")
    assert hasattr(blade, "real_outlet_relative_axial_flow_mach")


def test_flow_state_table_is_ordered_from_upstream_inlet_to_aftermixed_outlet():
    blade = make_blade()
    labels = tuple(row[0] for row in blade.flow_state_table.rows)

    assert labels == (
        "Ideal flow angle at the inlet upstream",
        "Ideal Mach number at the inlet upstream",
        "Real flow angle at the blade inlet",
        "Real Mach number at the blade inlet",
        "Ideal flow angle at the blade outlet",
        "Ideal Mach number at the blade outlet",
        "Real flow angle at the blade outlet",
        "Real Mach number at the blade outlet",
    )
    expected_values = (
        blade.ideal_inlet_relative_flow_angle,
        blade.ideal_inlet_relative_flow_mach,
        blade.real_inlet_relative_flow_angle,
        blade.real_inlet_relative_flow_mach,
        blade.ideal_outlet_relative_flow_angle,
        blade.ideal_outlet_relative_flow_mach,
        blade.real_outlet_relative_flow_angle,
        blade.real_outlet_relative_flow_mach,
    )
    assert tuple(row[1] for row in blade.flow_state_table.rows) == expected_values
    printed = str(blade.flow_state_table)
    assert "Flow quantity" in printed
    assert "Relative frame" in printed
    assert printed.splitlines()[2].startswith(labels[0])


def test_rotor_passes_nasa_tm_x_2434_boundary_layer_procedure(monkeypatch):
    observed_settings = []
    original_solver = rotor_blade_module.solve_boundary_layer

    def recording_solver(**kwargs):
        observed_settings.append((kwargs["laminar_correlation_limit"], kwargs["transition_model"]))
        return original_solver(**kwargs)

    monkeypatch.setattr(rotor_blade_module, "solve_boundary_layer", recording_solver)
    make_blade()

    assert observed_settings == [(0.50, "rotor"), (0.50, "rotor")]


def test_fully_turbulent_mode_requires_both_inlet_thicknesses():
    with pytest.raises(ValueError, match="requires initial"):
        make_blade(initial_turbulent_displacement_thickness=None, initial_turbulent_momentum_thickness=None)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"lower_surface_relative_flow_mach": math.nan}, "finite"),
     ({"upper_surface_relative_flow_mach": math.inf}, "finite")],
)
def test_surface_mach_inputs_must_be_finite(overrides, message):
    with pytest.raises(ValueError, match=message):
        make_blade(**overrides)


def test_surface_mach_inputs_obey_nasa_tn_d_4421_transition_ranges():
    # With this relatively axial inlet, dropping the pressure-side Mach too
    # far would require a Prandtl--Meyer transition turn larger than beta_in.
    with pytest.raises(ValueError, match="lower_surface_relative_flow_mach.*NASA TN D-4421 range"):
        make_blade(ideal_inlet_relative_flow_angle=20.0, lower_surface_relative_flow_mach=1.50)

    # This value satisfies M_upper > M_in but violates the upper transition
    # turning limit for the specified inlet/outlet angles.
    with pytest.raises(ValueError, match="upper_surface_relative_flow_mach.*NASA TN D-4421 range"):
        make_blade(upper_surface_relative_flow_mach=12.0)


def test_relative_flow_input_accepts_an_explicit_outlet_mach():
    impulse = make_blade()
    asymmetric = make_blade(requested_outlet_relative_flow_mach=2.30, mixing_solution="subsonic")

    assert asymmetric.requested_outlet_relative_flow_mach == 2.30
    assert asymmetric.ideal_outlet_relative_flow_mach == 2.30
    assert math.isclose(
        asymmetric.nondimensional_shapes.uncorrected.pressure_surface.relative_flow_mach[-1],
        2.30,
        rel_tol=1.0e-12,
    )
    assert not math.isclose(
        asymmetric.nondimensional_shapes.uncorrected.chord,
        impulse.nondimensional_shapes.uncorrected.chord,
        rel_tol=1.0e-3,
    )


@pytest.mark.parametrize("number_of_nodes", [19, 20.5, True])
def test_number_of_nodes_must_be_an_integer_at_least_twenty(number_of_nodes):
    with pytest.raises(ValueError, match="number_of_nodes"):
        make_blade(number_of_nodes=number_of_nodes)


def test_relative_flow_inputs_support_real_outlet_flow_angle_matching():
    reference = make_blade()
    matched = make_blade(
        ideal_inlet_relative_flow_mach=reference.ideal_inlet_relative_flow_mach,
        ideal_inlet_relative_flow_angle=reference.ideal_inlet_relative_flow_angle,
        requested_outlet_relative_flow_angle=reference.real_outlet_relative_flow_angle,
        iterate_outlet_metal_angle=True,
    )

    assert abs(
        matched.real_outlet_relative_flow_angle - matched.requested_outlet_relative_flow_angle
    ) < 2.0e-3
    assert math.isclose(
        matched.ideal_outlet_relative_flow_mach,
        matched.ideal_inlet_relative_flow_mach,
        rel_tol=1.0e-12,
    )


def test_zero_leading_edge_thickness_preserves_passage_entry_state():
    blade = make_blade()

    assert blade.leading_edge_thickness_over_total_pitch == 0.0
    assert blade.use_leading_edge_entry_correction
    assert blade.real_inlet_relative_flow_mach == blade.ideal_inlet_relative_flow_mach
    assert blade.real_inlet_relative_flow_angle == blade.ideal_inlet_relative_flow_angle
    assert blade.leading_edge_thickness == 0.0
    assert blade.trailing_edge_thickness == 0.0
    assert blade.dimensional_leading_edge_thickness == 0.0
    assert blade.dimensional_trailing_edge_thickness == 0.0
    assert blade.inlet_passage_pitch == blade.inlet_total_pitch
    uncorrected = blade.nondimensional_shapes.uncorrected
    assert uncorrected.inlet_passage_pitch == blade.inlet_passage_pitch
    assert uncorrected.outlet_passage_pitch > 0.0


def test_external_wave_entry_correction_satisfies_naca_rm_l52b06_equations():
    ratio = 0.05
    with pytest.warns(RuntimeWarning, match="limited to zero"):
        blade = make_blade(leading_edge_thickness_over_total_pitch=ratio)

    mach_i = blade.ideal_inlet_relative_flow_mach
    mach_e = blade.real_inlet_relative_flow_mach
    beta_i = math.radians(blade.ideal_inlet_relative_flow_angle)
    beta_e = math.radians(blade.real_inlet_relative_flow_angle)
    nu_i = prandtl_meyer_angle(mach_i, blade.gamma)
    nu_e = prandtl_meyer_angle(mach_e, blade.gamma)
    geometric_area_ratio = (1.0 - ratio) * math.cos(beta_e) / math.cos(beta_i)
    isentropic_ratio = isentropic_area_ratio(mach_e, blade.gamma) / isentropic_area_ratio(mach_i, blade.gamma)

    # The library's positive inlet angle is the negative of the signed NACA RM L52B06
    # direction, hence beta_e-beta_i = nu_e-nu_i in this API convention.
    assert math.isclose(beta_e - beta_i, nu_e - nu_i, abs_tol=1.0e-12)
    assert math.isclose(geometric_area_ratio, isentropic_ratio, rel_tol=1.0e-12)
    assert mach_e < mach_i
    assert beta_e < beta_i


def test_leading_edge_entry_correction_can_be_disabled():
    baseline = make_blade()
    with pytest.warns(RuntimeWarning, match="limited to zero"):
        finite = make_blade(leading_edge_thickness_over_total_pitch=0.05, use_leading_edge_entry_correction=False)

    assert finite.real_inlet_relative_flow_mach == finite.ideal_inlet_relative_flow_mach
    assert finite.real_inlet_relative_flow_angle == finite.ideal_inlet_relative_flow_angle
    assert np.array_equal(finite.nondimensional_shapes.uncorrected.pressure_surface.x,
                          baseline.nondimensional_shapes.uncorrected.pressure_surface.x)
    assert np.array_equal(finite.nondimensional_shapes.uncorrected.pressure_surface.y,
                          baseline.nondimensional_shapes.uncorrected.pressure_surface.y)


@pytest.mark.parametrize("ratio", [-0.01, 1.0, math.inf])
def test_leading_edge_thickness_ratio_is_bounded(ratio):
    with pytest.raises(ValueError, match="thickness_over_total_pitch"):
        make_blade(leading_edge_thickness_over_total_pitch=ratio)


def test_external_wave_correction_warns_for_supersonic_axial_inflow():
    with pytest.warns(RuntimeWarning, match="supersonic rotor-relative axial Mach"):
        blade = make_blade(ideal_inlet_relative_flow_angle=60.0, upper_surface_relative_flow_mach=3.2,
                           leading_edge_thickness_over_total_pitch=0.20)

    assert blade.ideal_inlet_relative_flow_mach * math.cos(math.radians(blade.ideal_inlet_relative_flow_angle)) > 1.0


def test_external_wave_entry_failure_preserves_design_convergence_error():
    with pytest.raises(rotor_blade_module.DesignConvergenceError, match="no physical weak-wave passage-entry solution"):
        make_blade(leading_edge_thickness_over_total_pitch=0.95)


def test_rotor_default_mixing_solution_follows_premixing_axial_mach():
    blade = make_blade()

    assert blade.ideal_outlet_relative_axial_flow_mach >= 1.0
    assert blade.mixing_results["supersonic"]["available"]
    assert blade.mixing_solution == "supersonic"
    assert blade.real_outlet_relative_flow_mach == blade.mixing_results["supersonic"][
        "real_outlet_relative_flow_mach"]


def test_rotor_subsonic_mixing_solution_overrides_automatic_selection():
    blade = make_blade(mixing_solution="subsonic")

    assert blade.ideal_outlet_relative_axial_flow_mach >= 1.0
    assert blade.mixing_results["supersonic"]["available"]
    assert blade.mixing_solution == "subsonic"
    assert blade.real_outlet_relative_flow_mach == blade.mixing_results["subsonic"][
        "real_outlet_relative_flow_mach"]


def test_rotor_boundary_layer_uses_the_fixed_moc_mesh():
    coarse = make_blade(number_of_nodes=25)
    fine = make_blade(number_of_nodes=51)
    coarse_uncorrected = coarse.nondimensional_shapes.uncorrected
    fine_uncorrected = fine.nondimensional_shapes.uncorrected

    assert len(coarse.pressure_boundary_layer.s_over_chord) == len(coarse_uncorrected.pressure_surface.x)
    assert len(coarse.suction_boundary_layer.s_over_chord) == len(coarse_uncorrected.suction_surface.x)
    assert len(fine.pressure_boundary_layer.s_over_chord) == len(fine_uncorrected.pressure_surface.x)
    assert len(fine.suction_boundary_layer.s_over_chord) == len(fine_uncorrected.suction_surface.x)
    assert len(coarse_uncorrected.pressure_surface.x) == 3 * coarse.number_of_nodes - 2
    assert len(coarse_uncorrected.suction_surface.x) == 3 * coarse.number_of_nodes + 18
    assert len(fine_uncorrected.pressure_surface.x) > len(coarse_uncorrected.pressure_surface.x)
    assert fine.max_flow_turning_increment < coarse.max_flow_turning_increment
    assert math.isclose(
        coarse.max_flow_turning_increment * (coarse.number_of_nodes - 1),
        fine.max_flow_turning_increment * (fine.number_of_nodes - 1),
        rel_tol=1.0e-12,
    )


def test_fixed_moc_mesh_removes_the_former_outlet_mach_count_jump():
    blade = make_blade(number_of_nodes=31)
    former_boundary = mach_from_prandtl_meyer(
        prandtl_meyer_angle(blade.upper_surface_relative_flow_mach, blade.gamma) - math.radians(10.0),
        blade.gamma,
    )
    below = blade._evaluate(former_boundary - 1.0e-8, -64.93412551)
    above = blade._evaluate(former_boundary + 1.0e-8, -64.93412551)
    _, below_mixing = blade._select_mixing_result(below.mixing)
    _, above_mixing = blade._select_mixing_result(above.mixing)

    assert len(below.ideal.pressure_surface.x) == len(above.ideal.pressure_surface.x)
    assert len(below.ideal.suction_surface.x) == len(above.ideal.suction_surface.x)
    assert abs(
        above_mixing["real_outlet_relative_flow_angle"]
        - below_mixing["real_outlet_relative_flow_angle"]
    ) < 1.0e-5
    assert abs(
        above_mixing["real_outlet_relative_flow_mach"]
        - below_mixing["real_outlet_relative_flow_mach"]
    ) < 1.0e-6


def test_iterated_outlet_metal_angle_keeps_specified_ideal_relative_flow_mach():
    reference = make_blade(requested_outlet_relative_flow_mach=2.30, mixing_solution="subsonic")
    blade = make_blade(
        requested_outlet_relative_flow_mach=2.30,
        requested_outlet_relative_flow_angle=reference.real_outlet_relative_flow_angle,
        iterate_outlet_metal_angle=True,
        mixing_solution="subsonic",
    )

    assert blade.ideal_outlet_relative_flow_mach == 2.30
    assert abs(blade.real_outlet_relative_flow_angle - reference.real_outlet_relative_flow_angle) < 2.0e-3


def test_coupled_iteration_flag_requires_metal_angle_iteration_and_flow_mach():
    with pytest.raises(ValueError, match="iterate_outlet_metal_angle"):
        make_blade(requested_outlet_relative_flow_mach=2.1, match_real_outlet_mach=True)


def test_coupled_iteration_matches_real_relative_flow_mach_and_angle():
    reference = make_blade()
    matched = make_blade(
        ideal_inlet_relative_flow_mach=reference.ideal_inlet_relative_flow_mach,
        ideal_inlet_relative_flow_angle=reference.ideal_inlet_relative_flow_angle,
        requested_outlet_relative_flow_angle=reference.real_outlet_relative_flow_angle,
        requested_outlet_relative_flow_mach=reference.real_outlet_relative_flow_mach,
        iterate_outlet_metal_angle=True,
        match_real_outlet_mach=True,
    )

    assert abs(
        matched.real_outlet_relative_flow_angle - matched.requested_outlet_relative_flow_angle
    ) < 2.0e-3
    assert abs(
        matched.real_outlet_relative_flow_mach - matched.requested_outlet_relative_flow_mach
    ) < 1.0e-4
    assert not math.isclose(
        matched.ideal_outlet_relative_flow_mach,
        matched.requested_outlet_relative_flow_mach,
        rel_tol=1.0e-3,
    )


@pytest.mark.parametrize("method", ["angle", "mach"])
@pytest.mark.parametrize("thickness_ratio", [0.0, 0.05])
@pytest.mark.parametrize("calculate_aftermixing", [True, False])
def test_thickness_matching_closes_both_shapes_and_their_cad_profiles(monkeypatch, method, thickness_ratio,
                                                                    calculate_aftermixing):
    if not calculate_aftermixing:
        def unexpected_call(*args, **kwargs):
            pytest.fail("thickness matching must honor disabled aftermixing for every trial")

        monkeypatch.setattr(SupersonicRotorBlade, "_aftermixing", unexpected_call)
        monkeypatch.setattr(SupersonicRotorBlade, "_select_mixing_result", unexpected_call)
    blade = make_blade(match_LE_and_TE_thickness=True, calculate_aftermixing=calculate_aftermixing,
                       match_thickness_with_angle=method == "angle", match_thickness_with_mach=method == "mach",
                       leading_edge_thickness_over_total_pitch=thickness_ratio)
    dimensional = blade.dimensionalize()
    for name, x, y in (
        ("uncorrected", blade.uncorrected_blade_profile_x_CAD, blade.uncorrected_blade_profile_y_CAD),
        ("corrected", blade.blade_profile_x_CAD, blade.blade_profile_y_CAD),
    ):
        shape = getattr(blade.nondimensional_shapes, name)
        scaled = getattr(dimensional, name)
        residual_m = (shape.outlet_passage_pitch - shape.inlet_passage_pitch) * blade.sonic_radius_scale
        assert abs(residual_m) <= 1.0e-6
        assert shape.thickness_matching_iteration_count > 0
        assert math.isclose(shape.leading_edge_thickness, shape.trailing_edge_thickness, abs_tol=1.0e-8)
        assert scaled.ideal_outlet_relative_flow_mach == shape.ideal_outlet_relative_flow_mach
        assert scaled.outlet_metal_angle == shape.outlet_metal_angle
        assert scaled.thickness_matching_iteration_count == shape.thickness_matching_iteration_count
        assert math.isclose(scaled.leading_edge_thickness, scaled.trailing_edge_thickness, abs_tol=1.0e-6)
        # Measure the exported coordinates, independently of the reported thickness diagnostics.
        trailing_index = len(shape.pressure_surface.x) - 1
        assert math.isclose(x[trailing_index], x[trailing_index + 1], abs_tol=1.0e-10)
        te_mm = y[trailing_index + 1] - y[trailing_index]
        le_mm = scaled.leading_edge_thickness * 1000.0
        assert math.isclose(te_mm, le_mm, abs_tol=1.0e-3)
        if thickness_ratio > 0.0:
            assert math.isclose(y[-1] - y[0], le_mm, abs_tol=1.0e-10)
        for surface in (shape.pressure_surface, shape.suction_surface):
            assert math.isclose(surface.relative_flow_mach[-1], shape.ideal_outlet_relative_flow_mach, rel_tol=1.0e-12)
        if method == "angle":
            assert shape.ideal_outlet_relative_flow_mach == blade.ideal_inlet_relative_flow_mach
        else:
            assert shape.outlet_metal_angle == blade.requested_outlet_relative_flow_angle
    uncorrected, corrected = blade.nondimensional_shapes.uncorrected, blade.nondimensional_shapes.corrected
    assert blade.ideal_outlet_relative_flow_mach == corrected.ideal_outlet_relative_flow_mach
    assert blade.outlet_metal_angle == corrected.outlet_metal_angle
    assert abs(blade.passage_pitch_residual * blade.sonic_radius_scale) <= 1.0e-6
    # Nonzero inlet BL makes closing corrected out vs. ideal in the wrong constraint.
    reference = blade.boundary_layer_reference_shape
    assert not math.isclose(corrected.outlet_passage_pitch, reference.inlet_passage_pitch, abs_tol=1.0e-4)
    variable = "outlet_metal_angle" if method == "angle" else "ideal_outlet_relative_flow_mach"
    assert not math.isclose(getattr(uncorrected, variable), getattr(corrected, variable), rel_tol=1.0e-5)


@pytest.mark.parametrize("method", ["angle", "mach"])
def test_thickness_matching_without_boundary_layers_matches_only_uncorrected_shape(monkeypatch, method):
    def unexpected_call(*args, **kwargs):
        pytest.fail("uncorrected thickness matching must not calculate boundary layers or aftermixing")

    monkeypatch.setattr(rotor_blade_module, "solve_boundary_layer", unexpected_call)
    monkeypatch.setattr(SupersonicRotorBlade, "_aftermixing", unexpected_call)
    blade = make_blade(calculate_boundary_layer=False, match_LE_and_TE_thickness=True,
                       match_thickness_with_angle=method == "angle", match_thickness_with_mach=method == "mach",
                       leading_edge_thickness_over_total_pitch=0.05)
    shape = blade.nondimensional_shapes.uncorrected
    assert blade.match_LE_and_TE_thickness
    assert blade.nondimensional_shapes.corrected is None
    assert blade.boundary_layer_reference_shape is None
    assert abs((shape.outlet_passage_pitch - shape.inlet_passage_pitch) * blade.sonic_radius_scale) <= 1.0e-6
    assert blade.ideal_outlet_relative_flow_mach == shape.ideal_outlet_relative_flow_mach
    assert blade.outlet_metal_angle == shape.outlet_metal_angle


def test_thickness_matching_defaults_to_angle_and_keeps_explicit_ideal_mach():
    blade = make_blade(match_LE_and_TE_thickness=True, requested_outlet_relative_flow_mach=2.4)
    assert blade.match_thickness_with_angle is True
    assert blade.match_thickness_with_mach is False
    for shape in (blade.nondimensional_shapes.uncorrected, blade.nondimensional_shapes.corrected):
        assert shape.ideal_outlet_relative_flow_mach == 2.4


@pytest.mark.parametrize("angle,mach", [(False, False), (True, True)])
def test_thickness_matching_requires_exactly_one_method(angle, mach):
    with pytest.raises(ValueError, match="exactly one"):
        make_blade(match_LE_and_TE_thickness=True, match_thickness_with_angle=angle, match_thickness_with_mach=mach)


@pytest.mark.parametrize("name", ["match_LE_and_TE_thickness", "match_thickness_with_angle", "match_thickness_with_mach"])
@pytest.mark.parametrize("value", [None, 0, "False"])
def test_thickness_matching_controls_require_booleans(name, value):
    with pytest.raises(TypeError, match=name):
        make_blade(**{name: value})


@pytest.mark.parametrize("matching_flags", [
    {"iterate_outlet_metal_angle": True},
    {"iterate_outlet_metal_angle": True, "match_real_outlet_mach": True,
     "requested_outlet_relative_flow_mach": 2.1},
])
def test_thickness_matching_rejects_mixed_flow_matching(matching_flags):
    with pytest.raises(ValueError, match="incompatible"):
        make_blade(match_LE_and_TE_thickness=True, **matching_flags)


def test_old_passage_pitch_closure_keyword_has_been_replaced():
    with pytest.raises(TypeError, match="iterate_passage_pitch_closure"):
        make_blade(iterate_passage_pitch_closure=True)


@pytest.mark.parametrize("method", ["angle", "mach"])
def test_thickness_matching_natural_transition_and_plotted_edges(method):
    import matplotlib.pyplot as plt

    blade = make_blade(match_LE_and_TE_thickness=True,
                       match_thickness_with_angle=method == "angle", match_thickness_with_mach=method == "mach",
                       leading_edge_thickness_over_total_pitch=0.05, boundary_layer_mode="laminar_then_turbulent",
                       initial_turbulent_displacement_thickness=None, initial_turbulent_momentum_thickness=None)
    for dimensional in (False, True):
        for corrected in (False, True):
            figure, axes = blade.plot(dimensional=dimensional, corrected=corrected, show=False)
            le = axes.lines[4].get_ydata()
            te = axes.lines[6].get_ydata()
            tolerance = 1.0e-3 if dimensional else 1.0e-6 / blade.sonic_radius_scale
            assert math.isclose(abs(le[1] - le[0]), abs(te[1] - te[0]), abs_tol=tolerance)
            plt.close(figure)


def test_unattainable_mach_thickness_match_raises_instead_of_returning_unmatched_shape():
    with pytest.raises(rotor_blade_module.DesignConvergenceError, match="uncorrected LE/TE thickness matching"):
        make_blade(calculate_boundary_layer=False, match_LE_and_TE_thickness=True,
                   match_thickness_with_angle=False, match_thickness_with_mach=True,
                   requested_outlet_relative_flow_angle=-20.0)


def test_subsonic_premixing_axial_mach_selects_subsonic_solution():
    blade = make_blade(requested_outlet_relative_flow_angle=-70.0)

    assert blade.ideal_outlet_relative_axial_flow_mach < 1.0
    assert blade.mixing_solution == "subsonic"
    assert blade.mixing_results["subsonic"]["available"]
    assert not blade.mixing_results["supersonic"]["available"]
    assert not blade.supersonic_mixing_available
    assert math.isnan(blade.mixing_results["supersonic"]["real_outlet_relative_flow_mach"])

def test_coupled_iteration_requires_relative_flow_mach_target():
    with pytest.raises(ValueError, match="requested_outlet_relative_flow_mach target"):
        make_blade(
            ideal_inlet_relative_flow_mach=2.5,
            ideal_inlet_relative_flow_angle=67.0,
            requested_outlet_relative_flow_angle=-64.0,
            iterate_outlet_metal_angle=True,
            match_real_outlet_mach=True,
        )


def test_supersonic_mixing_solution_override_is_rejected():
    with pytest.raises(ValueError, match="mixing_solution"):
        make_blade(mixing_solution="supersonic")


def test_dimensionalization_uses_mean_radius_and_blade_count():
    blade = make_blade()
    result = blade.dimensionalize()
    expected_total_pitch = 2.0 * math.pi * 0.20 / 36
    scaled_total_pitch = blade.inlet_total_pitch * result.sonic_radius_scale
    assert math.isclose(scaled_total_pitch, expected_total_pitch, rel_tol=1.0e-12)
    assert math.isclose(
        result.corrected.chord,
        blade.nondimensional_shapes.corrected.chord * result.sonic_radius_scale,
        rel_tol=1.0e-12,
    )


@pytest.mark.parametrize("calculate_boundary_layer", [False, True])
def test_rotor_shapes_store_and_scale_vortex_arc_radii(calculate_boundary_layer):
    blade = make_blade(calculate_boundary_layer=calculate_boundary_layer)
    ideal = blade.nondimensional_shapes.uncorrected
    for surface_name, radius_name, mach in (
        ("pressure_surface", "lower_surface_radius", blade.lower_surface_relative_flow_mach),
        ("suction_surface", "upper_surface_radius", blade.upper_surface_relative_flow_mach),
    ):
        surface = getattr(ideal, surface_name)
        arc = np.isclose(surface.relative_flow_mach, mach, rtol=0.0, atol=1.0e-12)
        assert np.count_nonzero(arc) >= 3
        assert np.allclose(np.hypot(surface.x[arc], surface.y[arc]), getattr(ideal, radius_name),
                           rtol=1.0e-12, atol=0.0)
    assert ideal.lower_surface_radius > ideal.upper_surface_radius > 0.0

    dimensional = blade.dimensionalize()
    for name in ("uncorrected", "corrected"):
        shape = getattr(blade.nondimensional_shapes, name)
        scaled = getattr(dimensional, name)
        if shape is None:
            assert scaled is None
            continue
        for radius_name in ("lower_surface_radius", "upper_surface_radius"):
            assert getattr(shape, radius_name) == getattr(ideal, radius_name)
            assert math.isclose(getattr(scaled, radius_name),
                                getattr(shape, radius_name) * blade.sonic_radius_scale, rel_tol=1.0e-12)


def test_finite_leading_edge_separates_total_and_passage_pitch():
    ratio = 0.20
    blade = make_blade(leading_edge_thickness_over_total_pitch=ratio)
    result = blade.dimensionalize()
    expected_total_pitch = 2.0 * math.pi * 0.20 / 36

    assert math.isclose(
        blade.inlet_total_pitch, blade.inlet_passage_pitch + blade.leading_edge_thickness, rel_tol=1.0e-12
    )
    assert math.isclose(blade.leading_edge_thickness / blade.inlet_total_pitch, ratio, rel_tol=1.0e-12)
    assert math.isclose(blade.dimensional_total_pitch, expected_total_pitch, rel_tol=1.0e-12)
    assert math.isclose(
        blade.dimensional_passage_pitch + blade.dimensional_leading_edge_thickness, expected_total_pitch,
        rel_tol=1.0e-12
    )
    assert math.isclose(
        result.uncorrected.inlet_passage_pitch, blade.dimensional_passage_pitch, rel_tol=1.0e-12)


def test_nonclosure_trailing_edge_and_aftermixing_include_metal_blockage():
    blade = make_blade(leading_edge_thickness_over_total_pitch=0.20)
    expected_trailing_edge = max(0.0, blade.leading_edge_thickness - blade.trailing_edge_vertical_boundary_layer_height)
    projected_outlet_passage_pitch = (
        blade.nondimensional_shapes.corrected.outlet_passage_pitch
        * math.cos(math.radians(blade.outlet_metal_angle)))
    expected_blockage = blade.trailing_edge_thickness / projected_outlet_passage_pitch

    assert math.isclose(blade.trailing_edge_thickness, expected_trailing_edge, rel_tol=1.0e-12)
    assert blade.trailing_edge_thickness > 0.0
    for solution in ("subsonic", "supersonic"):
        assert math.isclose(
            blade.mixing_results[solution]["trailing_edge_blockage_ratio"], expected_blockage, rel_tol=1.0e-12
        )


def test_chord_reynolds_number_is_derived_from_dimensional_ideal_chord():
    blade = make_blade()
    expected_velocity = blade.ideal_inlet_relative_flow_mach * blade.inlet_static_fluid_state.speed_of_sound
    expected_reynolds_number = (
        expected_velocity * blade.dimensional_chord / blade.inlet_static_fluid_state.kinematic_viscosity
    )

    assert math.isclose(blade.chord_reynolds_number, expected_reynolds_number, rel_tol=1.0e-12)
    assert math.isclose(blade.dimensional_chord,
                        blade.nondimensional_shapes.uncorrected.chord * blade.sonic_radius_scale,
                        rel_tol=1.0e-12)


def test_reynolds_number_scales_with_initialized_mean_radius():
    reference = make_blade(mean_radius=0.20)
    # Keep wheel speed, and therefore the inlet velocity triangle, fixed while
    # doubling radius by halving RPM.
    doubled = make_blade(mean_radius=0.40, rotational_speed_rpm=3000.0)

    assert math.isclose(doubled.dimensional_chord, 2.0 * reference.dimensional_chord, rel_tol=1.0e-12)
    assert math.isclose(doubled.chord_reynolds_number, 2.0 * reference.chord_reynolds_number, rel_tol=1.0e-12)


def test_starting_flag():
    skipped = make_blade(calculate_starting=False)
    calculated = make_blade(calculate_starting=True)
    assert skipped.starting_result is None
    assert calculated.starting_result is not None
    assert calculated.starting_result.maximum_starting_inlet_relative_flow_mach > 1.0
    assert (calculated.starting_result.reference_inlet_relative_flow_mach
            == calculated.real_inlet_relative_flow_mach)
    assert calculated.starting_result.starts_supersonically == (
        calculated.real_inlet_relative_flow_mach
        <= calculated.starting_result.maximum_starting_inlet_relative_flow_mach)


@pytest.mark.parametrize("correction, starts", [(False, False), (True, True)])
def test_starting_reference_follows_leading_edge_correction(correction, starts):
    blade = make_blade(calculate_boundary_layer=False, calculate_starting=True,
                       leading_edge_thickness_over_total_pitch=0.10,
                       use_leading_edge_entry_correction=correction)
    result = blade.starting_result
    selected_mach = (blade.real_inlet_relative_flow_mach if correction else blade.ideal_inlet_relative_flow_mach)
    standalone = calculate_starting_limit(selected_mach, blade.lower_surface_relative_flow_mach,
                                         blade.upper_surface_relative_flow_mach, blade.gamma)

    assert result.reference_inlet_relative_flow_mach == selected_mach
    assert result == standalone
    assert result.starts_supersonically is starts
    assert blade.ideal_inlet_relative_flow_mach > result.maximum_starting_inlet_relative_flow_mach
    if correction:
        assert blade.real_inlet_relative_flow_mach < result.maximum_starting_inlet_relative_flow_mach
    else:
        assert blade.real_inlet_relative_flow_mach == blade.ideal_inlet_relative_flow_mach


@pytest.mark.parametrize("offset, starts", [(-0.01, True), (0.0, True), (0.01, False)])
def test_starting_result_returns_limit_and_flag_on_both_sides(offset, starts):
    reference = calculate_starting_limit(2.5, 1.75, 2.95, 1.4)
    maximum_mach = reference.maximum_starting_inlet_relative_flow_mach
    specified_mach = maximum_mach + offset
    result = calculate_starting_limit(inlet_relative_flow_mach=specified_mach,
                                      lower_surface_relative_flow_mach=1.75,
                                      upper_surface_relative_flow_mach=2.95, gamma=1.4)

    assert result.maximum_starting_inlet_relative_flow_mach == maximum_mach
    assert result.reference_inlet_relative_flow_mach == specified_mach
    assert result.starts_supersonically is starts


def test_starting_weight_flow_matches_nasa_tn_d_4421():
    # START uses CINTGR (OFACT), not BINTGR (CFACT), for WSTAR.
    # Evaluate the documented 18/59-degree surface case at full precision;
    # its published weight-flow parameter rounds to 0.0516.
    gamma = 1.4
    lower = mach_from_prandtl_meyer(math.radians(18.0), gamma)
    upper = mach_from_prandtl_meyer(math.radians(59.0), gamma)
    result = calculate_starting_limit(2.5, lower, upper, gamma)
    assert math.isclose(result.weight_flow_parameter, 0.05159687410257242, rel_tol=1.0e-9)
    assert math.isclose(result.maximum_starting_inlet_relative_prandtl_meyer_angle,
                        40.516074519798764, rel_tol=1.0e-9)


def test_starting_weight_flow_is_zero_for_equal_surface_mach():
    result = calculate_starting_limit(2.5, 2.0, 2.0, 1.4)
    assert result.weight_flow_parameter == 0.0
    assert result.two_dimensional_flow_reduction == 0.0
    assert math.isfinite(result.maximum_starting_inlet_relative_flow_mach)


def test_plot_pairs_opposite_surfaces_at_common_leading_edges():
    blade = make_blade()

    # The corrected flag selects exactly one geometry. Each one contributes
    # four surface lines in physical top-to-bottom order: upper-blade
    # suction/pressure, then lower-blade suction/pressure. Four additional
    # lines close the upper and lower leading and trailing edges independently.
    for corrected, shape in ((True, blade.nondimensional_shapes.corrected),
                             (False, blade.nondimensional_shapes.uncorrected)):
        figure, axes = blade.plot(corrected=corrected, show=False)
        assert figure is axes.figure
        assert len(axes.lines) == 8
        upper_suction = axes.lines[0]
        upper_pressure = axes.lines[1]
        lower_suction = axes.lines[2]
        lower_pressure = axes.lines[3]
        upper_leading_edge = axes.lines[4]
        lower_leading_edge = axes.lines[5]
        upper_trailing_edge = axes.lines[6]
        lower_trailing_edge = axes.lines[7]

        assert math.isclose(upper_suction.get_xdata()[0], upper_pressure.get_xdata()[0], abs_tol=1.0e-14)
        assert math.isclose(upper_suction.get_ydata()[0], upper_pressure.get_ydata()[0], abs_tol=1.0e-14)
        assert math.isclose(lower_suction.get_xdata()[0], lower_pressure.get_xdata()[0], abs_tol=1.0e-14)
        assert math.isclose(lower_suction.get_ydata()[0], lower_pressure.get_ydata()[0], abs_tol=1.0e-14)

        translation_x = shape.pressure_surface.x[0] - shape.suction_surface.x[0]
        translation_y = shape.pressure_surface.y[0] - shape.suction_surface.y[0]
        assert np.allclose(upper_suction.get_xdata(), shape.suction_surface.x + translation_x)
        assert np.allclose(upper_suction.get_ydata(), shape.suction_surface.y + translation_y)
        assert np.array_equal(upper_pressure.get_xdata(), shape.pressure_surface.x)
        assert np.array_equal(lower_suction.get_xdata(), shape.suction_surface.x)
        assert np.allclose(lower_pressure.get_xdata(), shape.pressure_surface.x - translation_x)
        assert np.allclose(lower_pressure.get_ydata(), shape.pressure_surface.y - translation_y)
        assert np.allclose(
            upper_leading_edge.get_xdata(), [upper_suction.get_xdata()[0], upper_pressure.get_xdata()[0]]
        )
        assert np.allclose(
            upper_leading_edge.get_ydata(), [upper_suction.get_ydata()[0], upper_pressure.get_ydata()[0]]
        )
        assert np.allclose(
            lower_leading_edge.get_xdata(), [lower_suction.get_xdata()[0], lower_pressure.get_xdata()[0]]
        )
        assert np.allclose(
            lower_leading_edge.get_ydata(), [lower_suction.get_ydata()[0], lower_pressure.get_ydata()[0]]
        )
        assert np.allclose(
            upper_trailing_edge.get_xdata(), [upper_suction.get_xdata()[-1], upper_pressure.get_xdata()[-1]]
        )
        assert np.allclose(
            upper_trailing_edge.get_ydata(), [upper_suction.get_ydata()[-1], upper_pressure.get_ydata()[-1]]
        )
        assert np.allclose(
            lower_trailing_edge.get_xdata(), [lower_suction.get_xdata()[-1], lower_pressure.get_xdata()[-1]]
        )
        assert np.allclose(
            lower_trailing_edge.get_ydata(), [lower_suction.get_ydata()[-1], lower_pressure.get_ydata()[-1]]
        )

    passage_figure, passage_axes = blade.plot(corrected=False, show_two_blades=False, show=False)
    assert passage_figure is passage_axes.figure
    assert len(passage_axes.lines) == 2


def test_plot_adds_leading_edge_thickness_only_to_outer_surfaces():
    blade = make_blade(leading_edge_thickness_over_total_pitch=0.20)
    shape = blade.nondimensional_shapes.corrected
    figure, axes = blade.plot(corrected=True, show=False)
    upper_suction, upper_pressure, lower_suction, lower_pressure, upper_leading_edge, lower_leading_edge = axes.lines[
        :6
    ]
    translation_x = shape.pressure_surface.x[0] - shape.suction_surface.x[0]
    translation_y = shape.pressure_surface.y[0] - shape.suction_surface.y[0]

    assert np.array_equal(upper_pressure.get_ydata(), shape.pressure_surface.y)
    assert np.array_equal(lower_suction.get_ydata(), shape.suction_surface.y)
    assert np.allclose(upper_suction.get_xdata(), shape.suction_surface.x + translation_x)
    assert np.allclose(upper_suction.get_ydata(),
                       shape.suction_surface.y + translation_y + blade.leading_edge_thickness)
    assert np.allclose(lower_pressure.get_xdata(), shape.pressure_surface.x - translation_x)
    assert np.allclose(lower_pressure.get_ydata(),
                       shape.pressure_surface.y - translation_y - blade.leading_edge_thickness)
    assert np.allclose(
        upper_leading_edge.get_ydata(),
        [shape.pressure_surface.y[0] + blade.leading_edge_thickness, shape.pressure_surface.y[0]])
    assert np.allclose(
        lower_leading_edge.get_ydata(),
        [shape.suction_surface.y[0], shape.suction_surface.y[0] - blade.leading_edge_thickness])

    dimensional_figure, dimensional_axes = blade.plot(dimensional=True, corrected=True, show=False)
    dimensional_shape = blade.dimensional_shapes.corrected
    dimensional_upper_suction = dimensional_axes.lines[0]
    dimensional_upper_leading_edge = dimensional_axes.lines[4]
    dimensional_translation_y = dimensional_shape.pressure_surface.y[0] - dimensional_shape.suction_surface.y[0]
    assert np.allclose(
        dimensional_upper_suction.get_ydata(),
        1000.0 * (dimensional_shape.suction_surface.y + dimensional_translation_y
                  + blade.dimensional_leading_edge_thickness))
    assert math.isclose(
        abs(float(np.diff(dimensional_upper_leading_edge.get_ydata())[0])),
        1000.0 * blade.dimensional_leading_edge_thickness,
    )
    assert dimensional_axes.get_xlabel() == "length [mm]"
    assert dimensional_axes.get_ylabel() == "length [mm]"


@pytest.mark.parametrize("thickness_ratio", [0.0, 0.20])
def test_cad_profiles_store_corrected_and_uncorrected_geometry_in_millimetres(thickness_ratio):
    blade = make_blade(leading_edge_thickness_over_total_pitch=thickness_ratio)

    profiles = (
        (blade.nondimensional_shapes.corrected, blade.blade_profile_x_CAD, blade.blade_profile_y_CAD),
        (blade.nondimensional_shapes.uncorrected,
         blade.uncorrected_blade_profile_x_CAD,
         blade.uncorrected_blade_profile_y_CAD),
    )
    for nondimensional_shape, profile_x_CAD, profile_y_CAD in profiles:
        shape = nondimensional_shape.scaled(blade.sonic_radius_scale, "dimensional [m]")
        translation_x = shape.pressure_surface.x[0] - shape.suction_surface.x[0]
        translation_y = shape.pressure_surface.y[0] - shape.suction_surface.y[0]

        lower_x = shape.pressure_surface.x - shape.pressure_surface.x[0]
        lower_y = shape.pressure_surface.y - shape.pressure_surface.y[0]
        upper_x = shape.suction_surface.x + translation_x - shape.pressure_surface.x[0]
        upper_y = (shape.suction_surface.y + translation_y + blade.dimensional_leading_edge_thickness
                   - shape.pressure_surface.y[0])
        upper_x_reversed = upper_x[::-1]
        upper_y_reversed = upper_y[::-1]
        if thickness_ratio == 0.0:
            upper_x_reversed = upper_x_reversed[:-1]
            upper_y_reversed = upper_y_reversed[:-1]
        expected_x = np.concatenate((lower_x, upper_x_reversed))
        expected_y = np.concatenate((lower_y, upper_y_reversed))

        assert isinstance(profile_x_CAD, np.ndarray)
        assert isinstance(profile_y_CAD, np.ndarray)
        assert np.array_equal(profile_x_CAD[:1], [0.0])
        assert np.array_equal(profile_y_CAD[:1], [0.0])
        origin_count = np.count_nonzero(
            np.logical_and(
                np.isclose(profile_x_CAD, 0.0, rtol=0.0, atol=1.0e-12),
                np.isclose(profile_y_CAD, 0.0, rtol=0.0, atol=1.0e-12),
            )
        )
        assert origin_count == 1
        assert np.allclose(profile_x_CAD, 1000.0 * expected_x)
        assert np.allclose(profile_y_CAD, 1000.0 * expected_y)
        if thickness_ratio > 0.0:
            assert math.isclose(profile_x_CAD[-1], 0.0, abs_tol=1.0e-12)
            assert math.isclose(
                profile_y_CAD[-1], 1000.0 * blade.dimensional_leading_edge_thickness, rel_tol=1.0e-12)


def test_plot_connectors_follow_corrected_or_uncorrected_line_style_without_thickness_matching():
    blade = make_blade(match_LE_and_TE_thickness=False, leading_edge_thickness_over_total_pitch=0.20)

    for corrected in (True, False):
        figure, axes = blade.plot(corrected=corrected, show=False)
        assert figure is axes.figure
        assert len(axes.lines) == 8
        upper_suction, upper_pressure, lower_suction, lower_pressure = axes.lines[:4]
        upper_leading_edge, lower_leading_edge = axes.lines[4:6]
        upper_trailing_edge, lower_trailing_edge = axes.lines[6:]

        expected_linestyle = "-" if corrected else "--"
        for closure in (upper_leading_edge, lower_leading_edge, upper_trailing_edge, lower_trailing_edge):
            assert closure.get_linestyle() == expected_linestyle
        assert np.allclose(
            upper_trailing_edge.get_xdata(), [upper_suction.get_xdata()[-1], upper_pressure.get_xdata()[-1]]
        )
        assert np.allclose(
            upper_trailing_edge.get_ydata(), [upper_suction.get_ydata()[-1], upper_pressure.get_ydata()[-1]]
        )
        assert np.allclose(
            lower_trailing_edge.get_xdata(), [lower_suction.get_xdata()[-1], lower_pressure.get_xdata()[-1]]
        )
        assert np.allclose(
            lower_trailing_edge.get_ydata(), [lower_suction.get_ydata()[-1], lower_pressure.get_ydata()[-1]]
        )


def test_plot_rejects_non_boolean_corrected_flag():
    blade = make_blade()
    with pytest.raises(TypeError, match="corrected"):
        blade.plot(corrected="yes", show=False)
