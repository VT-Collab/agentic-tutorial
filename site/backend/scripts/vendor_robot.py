"""Copy a URDF and its meshes into assets/robots/<name>/, decimating meshes for the browser.

    python scripts/vendor_robot.py NAME path/to/robot.urdf [--package-root DIR] [--license FILE] [--faces 4000]
        [--detail torso=12000 --detail head=12000]   # larger budget for meshes whose name contains the key
        [--add-collision tip]                        # links named like this, with no collision: use the visual mesh

Needs: pip install trimesh fast-simplification (not part of the backend image).
Mesh paths may be relative or package://<pkg>/...; package paths resolve against --package-root.
"""

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import trimesh

OUT = Path(__file__).resolve().parent.parent / "assets" / "robots"


def resolve(fn: str, urdf_dir: Path, pkg_root: Path | None) -> Path:
    if fn.startswith("package://"):
        rel = fn[len("package://"):].split("/", 1)[1]
        return (pkg_root or urdf_dir.parent) / rel
    if fn.startswith("file://"):
        return Path(fn[len("file://"):])
    return (urdf_dir / fn).resolve()


def decimate(src: Path, dst: Path, faces: int) -> None:
    m = trimesh.load(src, force="mesh")
    if len(m.faces) > faces:
        v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - faces / len(m.faces))
        m = trimesh.Trimesh(v, f)
    m.export(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("urdf", type=Path)
    ap.add_argument("--package-root", type=Path)
    ap.add_argument("--license", type=Path)
    ap.add_argument("--faces", type=int, default=4000)
    ap.add_argument("--detail", action="append", default=[], metavar="KEY=FACES")
    ap.add_argument("--add-collision", action="append", default=[], metavar="LINK_SUBSTRING")
    a = ap.parse_args()
    detail = {k: int(v) for k, v in (d.split("=") for d in a.detail)}
    out = OUT / a.name
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    tree = ET.parse(a.urdf)
    for link in tree.getroot().iter("link"):   # e.g. fingertips shipped without collision geometry
        if any(k in link.get("name", "") for k in a.add_collision) and link.find("collision") is None:
            vis = link.find("visual")
            if vis is not None:
                col = ET.SubElement(link, "collision")
                for child in vis:
                    if child.tag in ("origin", "geometry"):
                        col.append(ET.fromstring(ET.tostring(child)))
    done = {}
    for mesh in tree.iter("mesh"):
        src = resolve(mesh.get("filename"), a.urdf.parent.resolve(), a.package_root)
        if src not in done:
            name = re.sub(r"[^a-z0-9_]+", "_", src.stem.lower()) + ".stl"
            faces = max([f for k, f in detail.items() if k in src.stem.lower()], default=a.faces)
            decimate(src, out / "meshes" / name, faces)
            done[src] = name
        mesh.set("filename", f"meshes/{done[src]}")
    tree.write(out / f"{a.name}.urdf")
    if a.license:
        shutil.copy(a.license, out / "LICENSE")
    kb = sum(p.stat().st_size for p in (out / "meshes").iterdir()) // 1024
    print(f"{a.name}: {len(done)} meshes, {kb} KB")


if __name__ == "__main__":
    main()
