"""Read-only build fingerprint and physics type evidence. Run with -m."""
import hashlib
import json
import struct

from ..locator import locate_stormworks


def inspect_install():
    root = locate_stormworks().install_dir
    result = {}
    for name in ("stormworks64.exe", "server64.exe"):
        path = root / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        types = ("btRigidBody", "btDiscreteDynamicsWorld",
                 "btSequentialImpulseConstraintSolver", "btBoxShape")
        result[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "rtti_names": [t for t in types if f".?AV{t}@@".encode() in data],
            # Occurrences are candidates only. They do not prove runtime use.
            "float32_1_over_60_occurrences": data.count(struct.pack("<f", 1 / 60)),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(inspect_install(), indent=2))
