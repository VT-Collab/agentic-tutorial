"""Copy kitchen objects from a YCB URDF checkout into assets/objects/ycb/<name>/.

    python scripts/vendor_ycb.py path/to/ycb_urdfs/ycb_assets

Per object: model.glb (textured, for the browser), collision.obj (convex parts, for physics),
visual.obj + .mtl + texture.png (for the simulator's own camera). Texture downscaled to 512 px.
YCB object set: https://www.ycbbenchmarks.com (CC BY 4.0).
Needs: pip install trimesh pillow scipy fast-simplification
"""

import shutil
import sys
from pathlib import Path

import io

import fast_simplification
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

FACES = 4000

OUT = Path(__file__).resolve().parent.parent / "assets" / "objects" / "ycb"
OBJECTS = {
    "apple": "013_apple", "banana": "011_banana", "lemon": "014_lemon", "orange": "017_orange",
    "pear": "016_pear", "peach": "015_peach", "strawberry": "012_strawberry",
    "bowl": "024_bowl", "mug": "025_mug", "plate": "029_plate",
    "spoon": "031_spoon", "fork": "030_fork", "knife": "032_knife",
    "coffee can": "002_master_chef_can", "cracker box": "003_cracker_box", "sugar box": "004_sugar_box",
    "soup can": "005_tomato_soup_can", "tuna can": "007_tuna_fish_can", "gelatin box": "009_gelatin_box",
    "pudding box": "008_pudding_box", "mustard bottle": "006_mustard_bottle", "pitcher": "019_pitcher_base",
    "sponge": "026_sponge",
}


def main():
    src_root = Path(sys.argv[1])
    for name, ycb in OBJECTS.items():
        src = src_root / ycb / "google_16k"
        out = OUT / name.replace(" ", "_")
        out.mkdir(parents=True, exist_ok=True)
        tex = Image.open(src / "texture_map.png").convert("RGB")
        tex.thumbnail((512, 512))
        tex.save(out / "texture.png", optimize=True)
        mesh = trimesh.load(src / "textured.obj", force="mesh", process=False)
        uv = np.asarray(mesh.visual.uv)
        if len(mesh.faces) > FACES:   # decimate; each new vertex takes the UV of the nearest original vertex
            v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_reduction=1 - FACES / len(mesh.faces))
            uv = uv[cKDTree(mesh.vertices).query(v)[1]]
            mesh = trimesh.Trimesh(v, f, process=False)
        buf = io.BytesIO()
        tex.save(buf, format="JPEG", quality=82)
        jpeg = Image.open(io.BytesIO(buf.getvalue()))     # keeps format=JPEG, so the GLB embeds a JPEG
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.SimpleMaterial(image=jpeg))
        mesh.export(out / "model.glb")
        shutil.copy(src / "textured_vhacd.obj", out / "collision.obj")
        # simulator copy: same decimated geometry, small texture
        lines = ["mtllib visual.mtl", "usemtl material_0"]
        lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in mesh.vertices]
        lines += [f"vt {u:.5f} {t:.5f}" for u, t in uv]
        lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in mesh.faces]
        (out / "visual.obj").write_text("\n".join(lines) + "\n")
        (out / "visual.mtl").write_text("newmtl material_0\nKd 1 1 1\nmap_Kd texture.png\n")
        kb = (out / "model.glb").stat().st_size // 1024
        print(f"{name}: {ycb}, browser {kb} KB")
    (OUT / "LICENSE").write_text("YCB Object and Model Set, https://www.ycbbenchmarks.com, CC BY 4.0.\n")


if __name__ == "__main__":
    main()
