"""Copy a MuJoCo Menagerie robot into public/mujoco/<robot>/ with meshes decimated for the browser.

    python scripts/vendor_menagerie.py franka_emika_panda panda.xml [--faces 2000] [--commit SHA]

Downloads the robot's folder at a pinned Menagerie commit, keeps the given XML files (and any they include),
decimates every mesh to at most --faces triangles and saves it as binary STL (MuJoCo loads STL directly),
and copies LICENSE and README.md. Needs: pip install trimesh fast-simplification.
"""

import argparse
import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import trimesh

COMMIT = "370c43965323"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/{path}"
OUT = Path(__file__).resolve().parent.parent / "public" / "mujoco"


def fetch(commit: str, path: str) -> bytes:
    with urllib.request.urlopen(RAW.format(commit=commit, path=path), timeout=60) as r:
        return r.read()


def shrink(data: bytes, ext: str, faces: int) -> bytes:
    m = trimesh.load(io.BytesIO(data), file_type=ext, force="mesh", process=False)
    m.merge_vertices()      # OBJ splits vertices at UV/normal seams; unmerged, simplification deletes whole triangles
    if len(m.faces) > faces:
        v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - faces / len(m.faces))
        m = trimesh.Trimesh(v, f, process=False)
    return m.export(file_type="stl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("robot")
    ap.add_argument("xml", nargs="+")
    ap.add_argument("--faces", type=int, default=2000)
    ap.add_argument("--commit", default=COMMIT)
    a = ap.parse_args()
    out = OUT / a.robot
    (out / "assets").mkdir(parents=True, exist_ok=True)
    for f in ("LICENSE", "README.md"):
        (out / f).write_bytes(fetch(a.commit, f"{a.robot}/{f}"))

    todo, done, meshes = list(a.xml), set(), {}
    while todo:
        name = todo.pop()
        if name in done:
            continue
        done.add(name)
        root = ET.fromstring(fetch(a.commit, f"{a.robot}/{name}"))
        meshdir = (root.find("compiler").get("meshdir", "") if root.find("compiler") is not None else "") or ""
        todo += [inc.get("file") for inc in root.iter("include")]
        for mesh in root.iter("mesh"):
            src = mesh.get("file")
            if not src:
                continue
            key = f"{meshdir}/{src}".lstrip("/")
            stem = re.sub(r"\.(obj|stl)$", "", src, flags=re.I)
            if not mesh.get("name"):
                mesh.set("name", Path(stem).name)           # MuJoCo names a mesh after its file; keep that name
            if key not in meshes and f"{meshdir}/{stem}.stl".lstrip("/") in meshes.values():
                stem += "_" + src.rsplit(".", 1)[-1].lower()       # x.obj and x.stl would clash
            meshes.setdefault(key, f"{meshdir}/{stem}.stl".lstrip("/"))
            mesh.set("file", meshes[key].removeprefix(meshdir).lstrip("/"))
        (out / name).write_bytes(ET.tostring(root, encoding="unicode").encode())

    total = 0
    for src, dst in meshes.items():
        data = shrink(fetch(a.commit, f"{a.robot}/{src}"), src.rsplit(".", 1)[-1].lower(), a.faces)
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        (out / dst).write_bytes(data)
        total += len(data)
    files = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file() and f.name != "SOURCE.json")
    (out / "SOURCE.json").write_text(json.dumps({"menagerie_commit": a.commit, "xml": sorted(done), "faces": a.faces,
                                                 "files": files}, indent=1))
    print(f"{a.robot}: {len(meshes)} meshes, {total / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
