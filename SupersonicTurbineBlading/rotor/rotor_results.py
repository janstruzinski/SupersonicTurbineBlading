"""Result containers used only by the supersonic rotor designer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from ..common_results import SurfaceCoordinates


@dataclass(frozen=True)
class FlowStateTable:
    """Printable rotor-relative flow-state summary.

    :ivar rows: Flow-quantity label and rotor-relative value for each row.
    """

    rows: tuple[tuple[str, float], ...]
    headers: ClassVar[tuple[str, str]] = ("Flow quantity", "Relative frame")

    def __str__(self) -> str:
        """Format the flow states as an aligned plain-text table.

        :return: Table ready to pass to :func:`print`.
        :rtype: str
        """

        formatted_rows = tuple((label, f"{relative:.6g}") for label, relative in self.rows)
        columns = (self.headers,) + formatted_rows
        widths = tuple(max(len(row[index]) for row in columns) for index in range(2))

        def format_row(row: tuple[str, str]) -> str:
            return " | ".join(value.ljust(width) for value, width in zip(row, widths))

        separator = "-+-".join("-" * width for width in widths)
        return "\n".join((format_row(self.headers), separator, *(format_row(row) for row in formatted_rows)))


@dataclass(frozen=True)
class BladeShape:
    """A pressure/suction-side rotor passage in one length scale.

    ``inlet_passage_pitch`` and ``outlet_passage_pitch`` are open passage widths; they do not
    include leading- or trailing-edge blade metal thickness.

    :ivar pressure_surface: Pressure-side surface forming the upper boundary of the stored passage.
    :ivar suction_surface: Suction-side surface forming the lower boundary of the stored passage.
    :ivar float | None lower_surface_radius: Ideal lower (pressure) blade-surface arc radius in the active length scale.
    :ivar float | None upper_surface_radius: Ideal upper (suction) blade-surface arc radius in the active length scale.
    :ivar float chord: Axial blade chord in the active length scale.
    :ivar float inlet_passage_pitch: Open inlet passage width in the active length scale.
    :ivar float outlet_passage_pitch: Open outlet passage width in the active length scale.
    :ivar float max_flow_turning_increment: Largest flow-turning increment between adjacent MOC nodes, deg.
    :ivar str coordinate_scale: Human-readable description of the active length scale.
    :ivar float ideal_outlet_relative_flow_mach: Ideal outlet Mach used to construct this shape.
    :ivar float outlet_metal_angle: Signed outlet metal angle used to construct this shape, deg.
    :ivar float leading_edge_thickness: Circumferential LE metal thickness in the active length scale.
    :ivar float trailing_edge_thickness: Actual circumferential TE separation of the assembled profile; may be
        negative for an unmatched geometry whose two surfaces cross.
    :ivar int | None thickness_matching_iteration_count: Number of trials in this shape's thickness solve.
    """

    pressure_surface: SurfaceCoordinates
    suction_surface: SurfaceCoordinates
    chord: float
    inlet_passage_pitch: float
    outlet_passage_pitch: float
    max_flow_turning_increment: float
    coordinate_scale: str
    ideal_outlet_relative_flow_mach: float | None = None
    outlet_metal_angle: float | None = None
    leading_edge_thickness: float = 0.0
    trailing_edge_thickness: float = 0.0
    thickness_matching_iteration_count: int | None = None
    lower_surface_radius: float | None = None
    upper_surface_radius: float | None = None

    def scaled(self, factor: float, scale_name: str) -> BladeShape:
        """Return a geometrically scaled copy.

        :param float factor: Length multiplier, for example the vortex sonic radius in metres.
        :param str scale_name: Description assigned to the returned coordinate scale.
        :return: New blade shape with all lengths scaled and flow variables unchanged.
        :rtype: BladeShape
        """

        return replace(self, pressure_surface=self.pressure_surface.scaled(factor),
                          suction_surface=self.suction_surface.scaled(factor),
                          lower_surface_radius=(None if self.lower_surface_radius is None
                                                else self.lower_surface_radius * factor),
                          upper_surface_radius=(None if self.upper_surface_radius is None
                                                else self.upper_surface_radius * factor),
                          chord=self.chord * factor,
                          inlet_passage_pitch=self.inlet_passage_pitch * factor,
                          outlet_passage_pitch=self.outlet_passage_pitch * factor,
                          leading_edge_thickness=self.leading_edge_thickness * factor,
                          trailing_edge_thickness=self.trailing_edge_thickness * factor,
                          coordinate_scale=scale_name)


@dataclass(frozen=True)
class BladeShapes:
    """Store uncorrected and BL-corrected rotor geometries in one coordinate scale.

    :ivar BladeShape uncorrected: Inviscid rotor geometry.
    :ivar corrected: Boundary-layer-corrected rotor geometry, or ``None`` when BL calculation is disabled.
    """

    uncorrected: BladeShape
    corrected: BladeShape | None


@dataclass(frozen=True)
class StartingResult:
    """Store the supersonic-starting result calculated by NASA TN D-4421.

    On a rotor, the maximum and reference inlet Mach refer to the passage-entry
    state after LE correction when enabled, or the upstream state before
    correction when disabled. Standalone results use the inlet state supplied by
    the caller.

    :ivar float maximum_starting_inlet_relative_flow_mach: Maximum starting Mach at the selected inlet state, -.
    :ivar float maximum_starting_inlet_relative_prandtl_meyer_angle: Corresponding Prandtl--Meyer angle, deg.
    :ivar float reference_inlet_relative_flow_mach: Rotor-relative Mach at the selected inlet state, -.
    :ivar bool starts_supersonically: Whether the reference inlet Mach is at or below the calculated starting limit.
    :ivar float critical_vortex_constant: Vortex constant at maximum swallowed flow.
    :ivar float two_dimensional_flow_reduction: NASA TN D-4421 flow-reduction factor, -.
    :ivar float weight_flow_parameter: NASA TN D-4421 weight-flow parameter, -.
    """

    maximum_starting_inlet_relative_flow_mach: float
    maximum_starting_inlet_relative_prandtl_meyer_angle: float
    reference_inlet_relative_flow_mach: float
    starts_supersonically: bool
    critical_vortex_constant: float
    two_dimensional_flow_reduction: float
    weight_flow_parameter: float


@dataclass(frozen=True)
class DimensionalBladeShapes:
    """Store ideal and boundary-layer-corrected rotor sections in metres.

    :ivar float mean_radius: Turbine mean radius, m.
    :ivar int blade_count: Number of equally spaced rotor blades.
    :ivar float sonic_radius_scale: Dimensional vortex sonic radius ``r*``, m.
    :ivar BladeShape uncorrected: Ideal MOC blade coordinates in metres.
    :ivar corrected: Boundary-layer-corrected blade coordinates in metres, or ``None`` when BL calculation is disabled.
    """

    mean_radius: float
    blade_count: int
    sonic_radius_scale: float
    uncorrected: BladeShape
    corrected: BladeShape | None
