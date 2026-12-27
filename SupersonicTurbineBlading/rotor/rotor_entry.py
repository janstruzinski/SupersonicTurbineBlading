"""Finite leading-edge thickness correction for rotor passage-entry flow."""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.optimize import toms748

from ..gas_dynamics import isentropic_area_ratio, prandtl_meyer_angle


def calculate_leading_edge_entry_conditions(inlet_relative_flow_mach: float, inlet_relative_flow_angle: float,
        leading_edge_thickness_over_total_pitch: float, gamma: float) -> tuple[float, float]:
    """Calculate passage-entry Mach and angle for finite leading-edge thickness.

    Apply the external-wave construction already used by the rotor design in
    NACA RM L52B06, p. 11. The upstream relative state and thickness ratio satisfy

    ``Ae/Ai = (1 - t_LE/G_total)*cos(beta_e)/cos(beta_i)``

    and ``beta_e = beta_i + nu_e - nu_i`` in this API's positive rotor-inlet
    angle convention. Select the physical weak-wave root closest to the
    upstream Mach. Zero thickness returns the upstream state unchanged.

    :param float inlet_relative_flow_mach: Upstream rotor-relative Mach, finite and greater than one, -.
    :param float inlet_relative_flow_angle: Upstream rotor-relative angle from the axial direction, in (0, 90), degrees.
    :param float leading_edge_thickness_over_total_pitch: Circumferential metal thickness divided by total blade pitch,
        ``t_LE/G_total``, finite and in [0, 1), -.
    :param float gamma: Frozen specific-heat ratio, finite and greater than one, -.
    :return: Passage-entry rotor-relative Mach and flow angle in degrees.
    :rtype: tuple[float, float]
    :raises ValueError: If an input is outside its allowed range or no physical weak-wave solution exists.
    :raises RuntimeError: If root refinement fails to converge.
    :warns RuntimeWarning: For positive thickness with supersonic relative axial inflow, outside the derivation's domain.
    """

    inlet_relative_flow_mach = float(inlet_relative_flow_mach)
    inlet_relative_flow_angle = float(inlet_relative_flow_angle)
    thickness_ratio = float(leading_edge_thickness_over_total_pitch)
    gamma = float(gamma)
    if not math.isfinite(inlet_relative_flow_mach) or inlet_relative_flow_mach <= 1.0:
        raise ValueError("inlet_relative_flow_mach must be finite and greater than 1")
    if not math.isfinite(inlet_relative_flow_angle) or not 0.0 < inlet_relative_flow_angle < 90.0:
        raise ValueError("inlet_relative_flow_angle must be finite and between 0 and 90 degrees")
    if not math.isfinite(thickness_ratio) or not 0.0 <= thickness_ratio < 1.0:
        raise ValueError("leading_edge_thickness_over_total_pitch must be finite and in [0, 1)")
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be finite and greater than 1")
    if thickness_ratio == 0.0:
        return inlet_relative_flow_mach, inlet_relative_flow_angle

    inlet_angle_rad = math.radians(inlet_relative_flow_angle)
    inlet_relative_axial_flow_mach = inlet_relative_flow_mach * math.cos(inlet_angle_rad)
    if inlet_relative_axial_flow_mach >= 1.0:
        warnings.warn("the finite-leading-edge external-wave entry correction "
            "is being used with supersonic rotor-relative axial Mach "
            f"({inlet_relative_axial_flow_mach:.6g}); NACA RM L52B06 derives this method for "
            "subsonic axial inflow",
            RuntimeWarning,
            stacklevel=2)

    inlet_prandtl_meyer_angle = float(prandtl_meyer_angle(inlet_relative_flow_mach, gamma))
    inlet_area_ratio = float(isentropic_area_ratio(inlet_relative_flow_mach, gamma))

    def state(entry_mach: float) -> tuple[float, float]:
        """Return the continuity residual and entry angle in radians for one Mach trial."""

        entry_angle_rad = inlet_angle_rad + float(prandtl_meyer_angle(entry_mach, gamma)) - inlet_prandtl_meyer_angle
        if not 0.0 < entry_angle_rad < 0.5 * math.pi:
            return math.nan, entry_angle_rad
        area_ratio = float(isentropic_area_ratio(entry_mach, gamma)) / inlet_area_ratio
        geometric_ratio = (1.0 - thickness_ratio) * math.cos(entry_angle_rad) / math.cos(inlet_angle_rad)
        return area_ratio - geometric_ratio, entry_angle_rad

    # Locate physical sign changes and select the weak-wave root closest to the upstream Mach.
    samples = np.linspace(math.nextafter(1.0, math.inf), inlet_relative_flow_mach, 600)
    brackets: list[tuple[float, float]] = []
    previous_mach: float | None = None
    previous_residual: float | None = None
    for sample in samples:
        residual, _ = state(float(sample))
        if not math.isfinite(residual):
            continue
        if previous_residual is not None:
            if residual == 0.0:
                brackets.append((float(sample), float(sample)))
            elif previous_residual * residual < 0.0:
                brackets.append((previous_mach, float(sample)))
        previous_mach = float(sample)
        previous_residual = residual

    if not brackets:
        raise ValueError(
            "the finite-leading-edge external-wave equations have no "
            "physical weak-wave passage-entry solution for the supplied "
            "t_LE/G_total and far-field rotor-relative inlet state")

    lower_mach, upper_mach = brackets[-1]
    if lower_mach == upper_mach:
        entry_mach = lower_mach
    else:
        # Refine only the physical intersection selected by the scan.
        entry_mach = float(toms748(lambda mach: state(mach)[0], lower_mach, upper_mach,
                                  xtol=1.0e-13 * inlet_relative_flow_mach, rtol=1.0e-14, maxiter=100))
    residual, entry_angle_rad = state(entry_mach)
    if not math.isfinite(residual):
        raise ValueError("finite-leading-edge entry solution left the physical flow-angle domain")
    return entry_mach, math.degrees(entry_angle_rad)
