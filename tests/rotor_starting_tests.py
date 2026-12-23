import math

import pytest

from SupersonicTurbineBlading import calculate_starting_flow_reduction
from SupersonicTurbineBlading.gas_dynamics import critical_velocity_ratio
from SupersonicTurbineBlading.rotor.rotor_starting import calculate_starting_limit


@pytest.mark.parametrize("gamma, expected_reduction, expected_vortex_constant, expected_maximum_mach", [
    (1.2, 0.01065521190102869, 0.2535572517256339, 2.458962356224228),
    (1.4, 0.006567269651259644, 0.3582377503865506, 2.477120555165537),
    (5.0 / 3.0, 0.00414028981990866, 0.4529871004646822, 2.491165461232914),
])
def test_standalone_flow_reduction_preserves_starting_reference_results(
        gamma, expected_reduction, expected_vortex_constant, expected_maximum_mach):
    # Preserve the NASA START results before extracting the radius-ratio calculation.
    lower_mach, upper_mach = 1.75, 2.95
    radius_ratio = critical_velocity_ratio(lower_mach, gamma) / critical_velocity_ratio(upper_mach, gamma)
    reduction = calculate_starting_flow_reduction(radius_ratio, gamma)
    result = calculate_starting_limit(2.5, lower_mach, upper_mach, gamma)

    assert reduction == pytest.approx(expected_reduction, rel=0.0, abs=1.0e-12)
    assert result.two_dimensional_flow_reduction == pytest.approx(expected_reduction, rel=0.0, abs=1.0e-12)
    assert result.critical_vortex_constant == pytest.approx(expected_vortex_constant, rel=1.0e-7)
    assert result.maximum_starting_inlet_relative_flow_mach == pytest.approx(expected_maximum_mach, rel=1.0e-9)


def test_standalone_flow_reduction_radius_ratio_example():
    assert calculate_starting_flow_reduction(0.8, 1.4) == pytest.approx(0.00495754884402, rel=0.0, abs=1.0e-12)


@pytest.mark.parametrize("gamma", [1.01, 1.2, 1.4, 5.0 / 3.0])
def test_standalone_flow_reduction_equal_radii(gamma):
    assert calculate_starting_flow_reduction(1.0, gamma) == 0.0


@pytest.mark.parametrize("radius_ratio", [1.0 - 1.0e-8, 1.0 - 1.0e-12])
@pytest.mark.parametrize("gamma", [1.01, 1.4])
def test_standalone_flow_reduction_approaches_equal_radius_limit(radius_ratio, gamma):
    reduction = calculate_starting_flow_reduction(radius_ratio, gamma)

    assert 0.0 <= reduction < 1.0e-12


@pytest.mark.parametrize("radius_ratio", [0.0, -0.8, 1.1, math.nan, math.inf, -math.inf])
def test_standalone_flow_reduction_rejects_invalid_radius_ratio(radius_ratio):
    with pytest.raises(ValueError, match="radius_ratio"):
        calculate_starting_flow_reduction(radius_ratio, 1.4)


@pytest.mark.parametrize("gamma", [1.0, 0.9, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("radius_ratio", [0.8, 1.0])
def test_standalone_flow_reduction_rejects_invalid_gamma(radius_ratio, gamma):
    with pytest.raises(ValueError, match="gamma"):
        calculate_starting_flow_reduction(radius_ratio, gamma)
