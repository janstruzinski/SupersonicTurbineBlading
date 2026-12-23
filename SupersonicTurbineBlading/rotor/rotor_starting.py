"""Rotor-only supersonic-starting feasibility calculation."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import bisect, minimize_scalar

from ..gas_dynamics import critical_velocity_ratio, mach_from_critical_velocity_ratio, prandtl_meyer_angle
from .rotor_results import StartingResult


def calculate_starting_flow_reduction(radius_ratio: float, gamma: float) -> float:
    """Calculate the NASA TN D-4421 two-dimensional starting-flow reduction ``C``.

    Only the ratio of the upper- and lower-surface vortex radii and the frozen
    specific-heat ratio enter this calculation. The maximum swallowed flow is
    multiplied by ``1 - C``; equal radii give ``C = 0``.

    :param float radius_ratio: Upper-surface radius divided by lower-surface radius, ``R_u/R_l``, in ``(0, 1]``.
    :param float gamma: Frozen specific-heat ratio, greater than one, -.
    :return: Fractional reduction in maximum swallowed flow from NASA TN D-4421 equation (34b), -.
    :rtype: float
    :raises ValueError: If either input is nonfinite or outside its allowed range.
    :raises RuntimeError: If maximization of swallowed flow fails.
    """

    _, flow_reduction = _calculate_starting_vortex_limit(radius_ratio, gamma)
    return flow_reduction


def _calculate_starting_vortex_limit(radius_ratio: float, gamma: float) -> tuple[float, float]:
    """Return the critical vortex constant and flow reduction for one radius ratio."""

    radius_ratio = float(radius_ratio)
    gamma = float(gamma)
    if not math.isfinite(radius_ratio) or not 0.0 < radius_ratio <= 1.0:
        raise ValueError("radius_ratio must satisfy 0 < R_u/R_l <= 1")
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be finite and greater than 1")

    exponent = 1.0 / (gamma - 1.0)
    sonic_ratio = math.sqrt((gamma - 1.0) / (gamma + 1.0))
    if radius_ratio == 1.0:
        return sonic_ratio, 0.0

    # Integrate across the passage using radius normalized by R_l.
    def flow(k_value: float) -> float:
        def integrand(coordinate: float) -> float:
            radius = radius_ratio + (1.0 - radius_ratio) * coordinate
            return (1.0 - (k_value / radius)**2)**exponent / radius

        return k_value * float(quad(integrand, 0.0, 1.0, epsabs=1.0e-10, epsrel=1.0e-10)[0])

    # Bound the optimum by the vortex constants that make either wall sonic.
    result = minimize_scalar(lambda value: -flow(value),
                             bounds=(radius_ratio * sonic_ratio, min(radius_ratio, sonic_ratio)),
                             method="bounded", options={"xatol": 1.0e-12})
    if not result.success:
        raise RuntimeError("could not maximize the swallowed flow")

    k_max = float(result.x)
    multiplier = ((gamma + 1.0) / 2.0)**exponent / sonic_ratio
    flow_reduction = max(0.0, 1.0 - multiplier * flow(k_max))
    return k_max, flow_reduction


def calculate_starting_limit(inlet_relative_flow_mach: float, lower_surface_relative_flow_mach: float,
                             upper_surface_relative_flow_mach: float, gamma: float) -> StartingResult:
    """Port the ``START`` calculation in NASA TN D-4421.

    The result is the largest relative inlet Mach number that can swallow the
    assumed passage-spanning normal shock for the selected vortex radii.

    The reference Mach and returned maximum refer to the same inlet state. The
    rotor supplies the passage-entry Mach after LE correction when that correction
    is enabled, and the upstream Mach before correction otherwise. Standalone
    callers supply the Mach at their chosen inlet state; this function does not
    apply the LE correction itself.

    :param float inlet_relative_flow_mach: Rotor-relative Mach before or after LE correction, as selected by the caller, -.
    :param float lower_surface_relative_flow_mach: Constant pressure-side vortex flow Mach, -.
    :param float upper_surface_relative_flow_mach: Constant suction-side vortex flow Mach, -.
    :param float gamma: Frozen specific-heat ratio, -.
    :return: Maximum starting relative inlet Mach, the ``starts_supersonically`` flag for the reference Mach number given,
        and the intermediate NASA TN D-4421 diagnostics.
    :rtype: StartingResult
    :raises ValueError: If a required integral leaves its real domain or a starting root cannot be bracketed.
    :raises RuntimeError: If maximization of swallowed flow fails.
    """

    # NASA TN D-4421 performs most of the starting analysis in critical velocity
    # ratio M*=V/Vcr. The two surface Mach numbers therefore enter through
    # their corresponding vortex radii.
    gamma_minus = 0.5 * (gamma - 1.0)
    gamma_plus = 0.5 * (gamma + 1.0)
    exponent = 1.0 / (gamma - 1.0)
    limiting_ratio = math.sqrt(gamma_plus / gamma_minus)
    lower_mach_star = critical_velocity_ratio(lower_surface_relative_flow_mach, gamma)
    upper_mach_star = critical_velocity_ratio(upper_surface_relative_flow_mach, gamma)

    def alfunc(a: float, b: float, argument: float) -> float:
        """Evaluate the repeated algebraic factor in the starting integrals.

        :param float a: Constant term in the algebraic base.
        :param float b: Multiplier on the squared integration argument.
        :param float argument: Integration coordinate.
        :return: Algebraic factor raised to the NASA TN D-4421 exponent.
        :rtype: float
        """

        base = a - b * argument * argument
        if base < -1.0e-12:
            raise ValueError("starting integral left its real-valued domain")
        return max(base, 0.0) ** exponent / argument

    def ofact(argument: float) -> float:
        """Evaluate the NASA TN D-4421 ``OFACT`` integrand factor.

        :param float argument: Critical velocity ratio.
        :return: ``OFACT`` value.
        :rtype: float
        """

        return alfunc(gamma_plus, gamma_minus, argument)

    if abs(upper_mach_star - lower_mach_star) <= 1.0e-10:
        # Equal surface Mach numbers collapse the vortex interval. Use the
        # analytic limiting form instead of dividing by a vanishing width.
        k_max = 1.0 / limiting_ratio
        flow_reduction = 0.0
        q_value = upper_mach_star**2 * ofact(upper_mach_star)
        q_integral = 0.0
    else:
        radius_ratio = lower_mach_star / upper_mach_star
        k_max, flow_reduction = _calculate_starting_vortex_limit(radius_ratio, gamma)
        q_integral = float(quad(ofact, lower_mach_star, upper_mach_star, epsabs=1.0e-9, epsrel=1.0e-9)[0])
        q_value = lower_mach_star * upper_mach_star / (upper_mach_star - lower_mach_star) * q_integral
        q_value /= 1.0 - flow_reduction

    def frat(argument: float) -> float:
        """Evaluate the mass-flow ratio used to recover maximum inlet Mach.

        :param float argument: Critical velocity ratio.
        :return: Final NASA TN D-4421 mass-flow ratio.
        :rtype: float
        """

        return argument ** (gamma / gamma_minus) * ofact(argument) / alfunc(-gamma_minus, -gamma_plus, argument)

    # The final root lies on the supersonic critical-velocity branch between
    # M*=1 and its infinite-Mach limit.
    grid = np.linspace(1.0 + 1.0e-9, limiting_ratio - 1.0e-9, 600)
    values = [(float(argument), frat(float(argument)) - q_value) for argument in grid]
    bracket = next(((values[index][0], values[index + 1][0])
                    for index in range(len(values) - 1)
                    if values[index][1] * values[index + 1][1] <= 0.0), None)
    if bracket is None:
        raise ValueError("could not bracket maximum starting inlet Mach")
    maximum_mach_star = bisect(lambda value: frat(value) - q_value, *bracket, xtol=1.0e-10, maxiter=150)
    maximum_mach = mach_from_critical_velocity_ratio(maximum_mach_star, gamma)
    maximum_prandtl_meyer_angle = math.degrees(prandtl_meyer_angle(maximum_mach, gamma))
    # Calculate WSTAR from NASA START's CINTGR (OFACT), independent of the flow-reduction integral.
    weight_flow_parameter = (1.0 / gamma_plus) ** (gamma_plus / (2.0 * gamma_minus)) * q_integral
    return StartingResult(maximum_starting_inlet_relative_flow_mach=maximum_mach,
        maximum_starting_inlet_relative_prandtl_meyer_angle=maximum_prandtl_meyer_angle,
        reference_inlet_relative_flow_mach=inlet_relative_flow_mach,
        starts_supersonically=bool(inlet_relative_flow_mach <= maximum_mach),
        critical_vortex_constant=k_max, two_dimensional_flow_reduction=flow_reduction,
        weight_flow_parameter=weight_flow_parameter)
