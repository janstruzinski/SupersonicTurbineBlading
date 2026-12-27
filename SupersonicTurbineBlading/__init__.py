"""Supersonic turbine design from NASA TN D-4421, TN D-4422, TM X-2434, TM X-1502, and TM X-2343."""

from .boundary_layer.boundary_layer_solver import BoundaryLayerError, BoundaryLayerMode
from .common_results import BoundaryLayerResult, SurfaceCoordinates
from .fluid import Fluid, FluidPropertyError, FluidState
from .rotor.rotor_blade import SupersonicRotorBlade
from .rotor.rotor_entry import calculate_leading_edge_entry_conditions
from .rotor.rotor_results import BladeShape, BladeShapes, DimensionalBladeShapes, FlowStateTable, StartingResult
from .rotor.rotor_starting import calculate_starting_flow_reduction
from .stator.stator_geometry import ContourMethod
from .stator.stator_results import DimensionalNozzleShapes, NozzleShape, NozzleShapes
from .stator.stator_nozzle import StatorDesignConvergenceError, SupersonicStatorNozzle

__all__ = [
    "BladeShape",
    "BladeShapes",
    "BoundaryLayerError",
    "BoundaryLayerMode",
    "BoundaryLayerResult",
    "ContourMethod",
    "DimensionalBladeShapes",
    "DimensionalNozzleShapes",
    "Fluid",
    "FluidPropertyError",
    "FluidState",
    "FlowStateTable",
    "NozzleShape",
    "NozzleShapes",
    "StartingResult",
    "StatorDesignConvergenceError",
    "SupersonicRotorBlade",
    "SupersonicStatorNozzle",
    "SurfaceCoordinates",
    "calculate_leading_edge_entry_conditions",
    "calculate_starting_flow_reduction",
]
