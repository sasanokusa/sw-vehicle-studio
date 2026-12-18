"""Stormworks Vehicle Studio — AI-friendly vehicle builder, multiblock validator, XML compiler, and 2D/3D previewer.

Strictly requires a local Stormworks installation (zero bundled game files).
"""
from .compiler import compile_to_xml, export_to_swvs_dict, import_from_xml, load_swvs
from .definitions import DefinitionCatalog, PartDefinition
from .locator import StormworksNotFoundError, StormworksPaths, locate_stormworks
from .model import BodyData, LogicLink, MCPortSpec, MicroprocessorData, PlacedPart, VehicleModel
from .preview2d import render_2d_blueprint, render_cross_section
from .preview3d import export_3d_html, render_3d_multiview
from .validator import Diagnostic, ValidationReport, validate_vehicle

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "StormworksNotFoundError",
    "StormworksPaths",
    "locate_stormworks",
    "DefinitionCatalog",
    "PartDefinition",
    "VehicleModel",
    "BodyData",
    "PlacedPart",
    "LogicLink",
    "MicroprocessorData",
    "MCPortSpec",
    "load_swvs",
    "compile_to_xml",
    "import_from_xml",
    "export_to_swvs_dict",
    "Diagnostic",
    "ValidationReport",
    "validate_vehicle",
    "render_2d_blueprint",
    "render_cross_section",
    "render_3d_multiview",
    "export_3d_html",
]
