"""Unified intermediate representation (IR) for Stormworks vehicles."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .orientation import IDENTITY_R, Mat3i, Vec3i


@dataclass
class MCPortSpec:
    port_id: int
    component_id: int
    label: str
    mode: int           # 0=output, 1=input
    node_type: int      # 0=bool,1=num,5=comp,6=video,7=audio
    x: int
    z: int
    description: str = ""


@dataclass
class MicroprocessorData:
    """Either a raw XML <microprocessor_definition> element or a declarative spec built into one."""
    name: str
    width: int
    length: int
    description: str = ""
    ports: List[MCPortSpec] = field(default_factory=list)
    xml_element: Optional[ET.Element] = None
    lua_scripts: List[Tuple[str, str]] = field(default_factory=list)  # (cid, code)


@dataclass
class PlacedPart:
    part_id: str                    # Unique logical ID within the vehicle
    def_id: str                     # Stormworks definition stem (e.g. '01_block', 'modular_engine_crankshaft')
    body_id: str                    # Logical body id (e.g. 'main', 'turret', or XML unique_id)
    pos: Vec3i                      # Base voxel position (x, y, z)
    r: Mat3i = IDENTITY_R           # Column-major right-handed 3x3 integer rotation matrix
    t: int = 0                      # Mirror bitmask (0..7)
    color: Optional[str] = None     # Optional hex RGB (e.g. '344936')
    props: Dict[str, Any] = field(default_factory=dict)  # XML attributes / child property overrides
    mc: Optional[MicroprocessorData] = None
    source_tag: str = ""            # Origin macro/line tag for clear diagnostics


@dataclass
class LogicLink:
    link_type: int                  # 0=bool,1=num,4=elec,5=comp,6=video,7=audio,8=ammo/rope
    pos0: Vec3i                     # Source voxel pos
    pos1: Vec3i                     # Destination voxel pos
    label: str = ""                 # Optional human-readable description (e.g. 'seat.trigger -> starter.starter')


@dataclass
class BodyData:
    body_id: str
    unique_id: int
    parent_body_id: Optional[str] = None
    parts: List[PlacedPart] = field(default_factory=list)


@dataclass
class VehicleModel:
    name: str = "Untitled Vehicle"
    description: str = ""
    bodies: List[BodyData] = field(default_factory=list)
    links: List[LogicLink] = field(default_factory=list)
    editor_offset_y: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def all_parts(self) -> List[PlacedPart]:
        out: List[PlacedPart] = []
        for b in self.bodies:
            out.extend(b.parts)
        return out

    def part_by_id(self, part_id: str) -> Optional[PlacedPart]:
        for b in self.bodies:
            for p in b.parts:
                if p.part_id == part_id:
                    return p
        return None
