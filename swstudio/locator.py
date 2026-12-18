"""Locate the local Stormworks installation and user data directories.

No Stormworks assets are bundled with this toolkit. Execution strictly requires
a valid local Stormworks installation containing `rom/data/definitions`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


class StormworksNotFoundError(FileNotFoundError):
    """Raised when no local Stormworks installation can be found on this PC."""


@dataclass(frozen=True)
class StormworksPaths:
    install_dir: Path
    rom_dir: Path
    definitions_dir: Path
    meshes_dir: Path
    appdata_dir: Optional[Path]
    vehicles_dir: Optional[Path]
    microprocessors_dir: Optional[Path]


def _is_valid_install(path: Path) -> bool:
    return (path / "rom" / "data" / "definitions").is_dir()


def _parse_steam_library_folders(vdf_path: Path) -> List[Path]:
    out: List[Path] = []
    if not vdf_path.is_file():
        return out
    try:
        text = vdf_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for m in re.finditer(r'"path"\s+"([^"]+)"', text):
        raw = m.group(1).replace("\\\\", "\\")
        out.append(Path(raw))
    return out


def _candidate_install_dirs() -> List[Path]:
    cands: List[Path] = []

    # 1. Explicit environment variable override
    for env_key in ("STORMWORKS_DIR", "STORMWORKS_INSTALL_DIR"):
        val = os.environ.get(env_key)
        if val:
            cands.append(Path(val))

    # 2. Windows Steam registry & libraryfolders.vdf
    steam_roots: List[Path] = []
    if os.name == "nt":
        try:
            import winreg  # type: ignore

            for hive, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam"),
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as k:
                        for name in ("SteamPath", "InstallPath"):
                            try:
                                v, _ = winreg.QueryValueEx(k, name)
                                if v:
                                    steam_roots.append(Path(v))
                            except OSError:
                                pass
                except OSError:
                    pass
        except ImportError:
            pass

        # Common drive letters
        for drive in ("C", "D", "E", "F", "G", "H", "I", "J"):
            steam_roots.append(Path(f"{drive}:/SteamLibrary"))
            steam_roots.append(Path(f"{drive}:/Program Files (x86)/Steam"))
            steam_roots.append(Path(f"{drive}:/Program Files/Steam"))
            steam_roots.append(Path(f"{drive}:/Steam"))
    else:
        home = Path.home()
        steam_roots.extend([
            home / ".steam" / "steam",
            home / ".local" / "share" / "Steam",
            home / "Library" / "Application Support" / "Steam",
        ])

    # Expand Steam library folders via libraryfolders.vdf
    expanded_roots: List[Path] = []
    seen = set()
    for sr in steam_roots:
        for lib in [sr] + _parse_steam_library_folders(sr / "steamapps" / "libraryfolders.vdf"):
            key = str(lib).lower()
            if key not in seen:
                seen.add(key)
                expanded_roots.append(lib)

    for root in expanded_roots:
        cands.append(root / "steamapps" / "common" / "Stormworks")
        cands.append(root / "Stormworks")

    return cands


def _locate_appdata() -> Optional[Path]:
    if os.name == "nt":
        ad = os.environ.get("APPDATA")
        if ad:
            p = Path(ad) / "Stormworks"
            if p.is_dir():
                return p
    else:
        for p in (
            Path.home() / ".local" / "share" / "Stormworks",
            Path.home() / "Library" / "Application Support" / "Stormworks",
        ):
            if p.is_dir():
                return p
    return None


def locate_stormworks(install_override: Optional[str | Path] = None) -> StormworksPaths:
    """Discover the local Stormworks installation or raise StormworksNotFoundError."""
    candidates: List[Path] = []
    if install_override is not None:
        candidates.append(Path(install_override))
    candidates.extend(_candidate_install_dirs())

    found: Optional[Path] = None
    for cand in candidates:
        if _is_valid_install(cand):
            found = cand.resolve()
            break

    if found is None:
        raise StormworksNotFoundError(
            "Local Stormworks installation not found (missing 'rom/data/definitions'). "
            "This tool does not bundle Stormworks data and only runs on a PC with Stormworks installed. "
            "If Stormworks is installed in a custom location, set the STORMWORKS_DIR environment variable "
            "or pass --sw-dir <path>."
        )

    rom = found / "rom"
    appdata = _locate_appdata()
    veh_dir = (appdata / "data" / "vehicles") if appdata else None
    mp_dir = (appdata / "data" / "microprocessors") if appdata else None
    return StormworksPaths(
        install_dir=found,
        rom_dir=rom,
        definitions_dir=rom / "data" / "definitions",
        meshes_dir=rom / "meshes",
        appdata_dir=appdata,
        vehicles_dir=veh_dir if (veh_dir and veh_dir.is_dir()) else None,
        microprocessors_dir=mp_dir if (mp_dir and mp_dir.is_dir()) else None,
    )
