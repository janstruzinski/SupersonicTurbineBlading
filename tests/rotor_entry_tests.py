import math

import pytest

from SupersonicTurbineBlading import calculate_leading_edge_entry_conditions
from SupersonicTurbineBlading.gas_dynamics import isentropic_area_ratio, prandtl_meyer_angle
from SupersonicTurbineBlading.rotor.rotor_starting import calculate_starting_limit


@pytest.mark.parametrize("gamma, thickness_ratio, expected_mach, expected_angle", [
    (1.2, 0.05, 2.4817971437599096, 69.41053144190752),
    (1.4, 0.05, 2.4748402388538095, 69.41007631327933),
    (5.0 / 3.0, 0.05, 2.4656022467826553, 69.40946941175093),
    (1.4, 0.10, 2.4479510800591178, 68.77356887866226),
])
def test_standalone_entry_preserves_rotor_reference_results(gamma, thickness_ratio, expected_mach, expected_angle):
    # Preserve the entry states recorded before extracting the rotor calculation.
    entry_mach, entry_angle = calculate_leading_edge_entry_conditions(2.5, 70.0, thickness_ratio, gamma)

    assert entry_mach == pytest.approx(expected_mach, rel=0.0, abs=1.0e-12)
    assert entry_angle == pytest.approx(expected_angle, rel=0.0, abs=1.0e-12)


@pytest.mark.parametrize("gamma", [1.2, 1.4, 5.0 / 3.0])
@pytest.mark.parametrize("thickness_ratio", [0.01, 0.05, 0.20, 0.60])
def test_standalone_entry_satisfies_continuity_and_turning(gamma, thickness_ratio):
    inlet_mach = 2.5
    inlet_angle = math.radians(70.0)
    entry_mach, entry_angle_deg = calculate_leading_edge_entry_conditions(2.5, 70.0, thickness_ratio, gamma)
    entry_angle = math.radians(entry_angle_deg)

    assert 1.0 < entry_mach < inlet_mach
    assert 0.0 < entry_angle < inlet_angle
    assert entry_angle - inlet_angle == pytest.approx(
        prandtl_meyer_angle(entry_mach, gamma) - prandtl_meyer_angle(inlet_mach, gamma), abs=1.0e-12)
    assert isentropic_area_ratio(entry_mach, gamma) / isentropic_area_ratio(inlet_mach, gamma) == pytest.approx(
        (1.0 - thickness_ratio) * math.cos(entry_angle) / math.cos(inlet_angle), rel=1.0e-12)


def test_standalone_entry_zero_thickness_returns_upstream_state_without_warning(recwarn):
    assert calculate_leading_edge_entry_conditions(2.5, 60.0, 0.0, 1.4) == (2.5, 60.0)
    assert not recwarn


def test_standalone_entry_warns_for_supersonic_axial_inflow():
    with pytest.warns(RuntimeWarning, match="supersonic rotor-relative axial Mach"):
        entry_mach, entry_angle = calculate_leading_edge_entry_conditions(2.5, 60.0, 0.20, 1.4)

    assert entry_mach == pytest.approx(2.360830051177017, rel=0.0, abs=1.0e-12)
    assert entry_angle == pytest.approx(56.668268947884094, rel=0.0, abs=1.0e-12)


def test_standalone_entry_reports_unavailable_physical_solution():
    with pytest.raises(ValueError, match="no physical weak-wave passage-entry solution"):
        calculate_leading_edge_entry_conditions(2.5, 70.0, 0.95, 1.4)


def test_standalone_entry_supplies_reference_mach_to_starting_check():
    entry_mach, _ = calculate_leading_edge_entry_conditions(2.5, 70.0, 0.10, 1.4)
    result = calculate_starting_limit(entry_mach, 1.75, 2.95, 1.4)

    assert result.reference_inlet_relative_flow_mach == entry_mach
    assert entry_mach < result.maximum_starting_inlet_relative_flow_mach < 2.5
    assert result.starts_supersonically


@pytest.mark.parametrize("name, value", [
    ("inlet_relative_flow_mach", 1.0),
    ("inlet_relative_flow_mach", 0.5),
    ("inlet_relative_flow_mach", math.nan),
    ("inlet_relative_flow_mach", math.inf),
    ("inlet_relative_flow_angle", 0.0),
    ("inlet_relative_flow_angle", -70.0),
    ("inlet_relative_flow_angle", 90.0),
    ("inlet_relative_flow_angle", math.nan),
    ("inlet_relative_flow_angle", math.inf),
    ("leading_edge_thickness_over_total_pitch", -0.01),
    ("leading_edge_thickness_over_total_pitch", 1.0),
    ("leading_edge_thickness_over_total_pitch", math.nan),
    ("leading_edge_thickness_over_total_pitch", math.inf),
    ("gamma", 1.0),
    ("gamma", 0.9),
    ("gamma", math.nan),
    ("gamma", math.inf),
])
def test_standalone_entry_rejects_invalid_inputs(name, value):
    inputs = dict(inlet_relative_flow_mach=2.5, inlet_relative_flow_angle=70.0,
                  leading_edge_thickness_over_total_pitch=0.05, gamma=1.4)
    inputs[name] = value

    with pytest.raises(ValueError, match=name):
        calculate_leading_edge_entry_conditions(**inputs)
