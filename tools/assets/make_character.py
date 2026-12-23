#!/usr/bin/env python3
"""Generate apps/sandbox/assets/character.glb, a small robot that exercises glTF animations.

One skinned mesh (boxes, each bound to one of 11 joints), a head node with two primitives and
two morph targets ("blink", "smile"), and these animations:
  idle   breathing: cubic spline keys on joints, a STEP scale on the antenna's bulb
  walk   1 s cycle, linear keys on every joint and the hips' height
  run    0.7 s cycle, the same joints further
  wave   the right arm only, cubic spline (to play on top of another)
  face   blinking and smiling: morph weights
"""
import math
import pathlib

import numpy as np

from make_test_scene import GltfBuilder

OUT = pathlib.Path(__file__).resolve().parents[2] / "apps/sandbox/assets/character.glb"

# Joint: (parent, position in the parent). The robot stands on y = 0 and faces +Z.
JOINTS = {
    "hips": (None, (0.0, 0.86, 0.0)),
    "spine": ("hips", (0.0, 0.12, 0.0)),
    "neck": ("spine", (0.0, 0.46, 0.0)),
    "arm.L": ("spine", (0.25, 0.38, 0.0)),
    "forearm.L": ("arm.L", (0.0, -0.28, 0.0)),
    "arm.R": ("spine", (-0.25, 0.38, 0.0)),
    "forearm.R": ("arm.R", (0.0, -0.28, 0.0)),
    "thigh.L": ("hips", (0.11, -0.04, 0.0)),
    "shin.L": ("thigh.L", (0.0, -0.4, 0.0)),
    "thigh.R": ("hips", (-0.11, -0.04, 0.0)),
    "shin.R": ("thigh.R", (0.0, -0.4, 0.0)),
}
# Boxes: joint, center relative to it, size.
BOXES = [
    ("hips", (0.0, 0.02, 0.0), (0.34, 0.16, 0.2)),
    ("spine", (0.0, 0.2, 0.0), (0.38, 0.4, 0.24)),
    ("neck", (0.0, -0.01, 0.0), (0.1, 0.1, 0.1)),
    ("arm.L", (0.0, -0.13, 0.0), (0.1, 0.28, 0.12)),
    ("arm.R", (0.0, -0.13, 0.0), (0.1, 0.28, 0.12)),
    ("forearm.L", (0.0, -0.14, 0.0), (0.085, 0.27, 0.1)),
    ("forearm.R", (0.0, -0.14, 0.0), (0.085, 0.27, 0.1)),
    ("thigh.L", (0.0, -0.19, 0.0), (0.13, 0.38, 0.15)),
    ("thigh.R", (0.0, -0.19, 0.0), (0.13, 0.38, 0.15)),
    ("shin.L", (0.0, -0.19, 0.0), (0.11, 0.38, 0.13)),
    ("shin.R", (0.0, -0.19, 0.0), (0.11, 0.38, 0.13)),
    ("shin.L", (0.0, -0.39, 0.05), (0.12, 0.06, 0.24)),
    ("shin.R", (0.0, -0.39, 0.05), (0.12, 0.06, 0.24)),
]


def box(center, size):
    pos, nrm, idx = [], [], []
    for axis in range(3):
        for side in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = side
            u, v = np.roll(np.eye(3), 0, 0)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
            base = len(pos)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pos.append(np.array(center) + 0.5 * np.array(size) * (n + a * u + b * v))
                nrm.append(n)
            idx += [base + k for k in ((0, 1, 2, 0, 2, 3) if side > 0 else (0, 2, 1, 0, 3, 2))]
    return np.array(pos, np.float32), np.array(nrm, np.float32), np.array(idx, np.uint32)


def merge(parts):
    pos, nrm, idx, base = [], [], [], 0
    for p, n, i in parts:
        pos.append(p)
        nrm.append(n)
        idx.append(i + base)
        base += len(p)
    p = np.concatenate(pos)
    return {"pos": p, "nrm": np.concatenate(nrm), "uv": np.zeros((len(p), 2), np.float32), "idx": np.concatenate(idx)}


def turn(axis, degrees):
    h = math.radians(degrees) / 2
    q = [0.0, 0.0, 0.0, math.cos(h)]
    q["xyz".index(axis)] = math.sin(h)
    return q


def mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


class Clip:
    def __init__(self, g, name):
        self.g, self.doc = g, {"name": name, "channels": [], "samplers": []}
        g.doc.setdefault("animations", []).append(self.doc)

    def add(self, node, path, times, values, mode="LINEAR"):
        """`values`: one per key; CUBICSPLINE gets Catmull-Rom tangents (the ends flat)."""
        t = np.array(times, np.float32)
        v = np.array(values, np.float32)
        if v.ndim == 1:
            v = v[:, None]
        if mode == "CUBICSPLINE":
            tangents = np.zeros_like(v)
            tangents[1:-1] = (v[2:] - v[:-2]) / (t[2:] - t[:-2])[:, None]
            v = np.stack([tangents, v, tangents], axis=1).reshape(-1, v.shape[1])
        time = self.g.accessor(t, "SCALAR", target=False)
        self.g.doc["accessors"][time].update(min=[float(t.min())], max=[float(t.max())])
        if path == "weights":
            out = self.g.accessor(v.reshape(-1), "SCALAR", target=False)
        else:
            out = self.g.accessor(v, "VEC4" if path == "rotation" else "VEC3", target=False)
        self.doc["samplers"].append({"input": time, "output": out, "interpolation": mode})
        self.doc["channels"].append({"sampler": len(self.doc["samplers"]) - 1, "target": {"node": node, "path": path}})


def gait(g, joint, name, seconds, stride, knee, swing, elbow, lean, bounce):
    clip = Clip(g, name)
    phases = np.linspace(0.0, 1.0, 13)
    times = phases * seconds
    angle = phases * 2 * math.pi
    for side, shift in (("L", 0.0), ("R", math.pi)):
        a = angle + shift
        clip.add(joint["thigh." + side], "rotation", times, [turn("x", -stride * math.sin(x)) for x in a])
        # The knee bends while the leg comes forward.
        clip.add(joint["shin." + side], "rotation", times, [turn("x", 5 + knee * max(0.0, math.cos(x)) ** 1.5) for x in a])
        clip.add(joint["arm." + side], "rotation", times, [turn("x", swing * math.sin(x)) for x in a])
        clip.add(joint["forearm." + side], "rotation", times, [turn("x", -elbow - 8 * math.sin(x)) for x in a])
    clip.add(joint["spine"], "rotation", times, [mul(turn("x", lean), turn("y", 5 * math.sin(x))) for x in angle])
    clip.add(joint["hips"], "translation", times,
             [(0.0, 0.86 - bounce * (0.5 + 0.5 * math.cos(2 * x + math.pi)), 0.0) for x in angle])


def main():
    g = GltfBuilder()
    paint = g.material(name="robot", pbrMetallicRoughness={"baseColorFactor": [0.85, 0.45, 0.12, 1.0],
                       "metallicFactor": 0.1, "roughnessFactor": 0.4})
    head_mat = g.material(name="robot head", pbrMetallicRoughness={"baseColorFactor": [0.85, 0.83, 0.78, 1.0],
                          "metallicFactor": 0.0, "roughnessFactor": 0.35})
    eye_mat = g.material(name="robot face", pbrMetallicRoughness={"baseColorFactor": [0.03, 0.05, 0.08, 1.0],
                         "metallicFactor": 0.0, "roughnessFactor": 0.2})
    bulb_mat = g.material(name="robot bulb", pbrMetallicRoughness={"baseColorFactor": [0.8, 0.05, 0.05, 1.0],
                          "metallicFactor": 0.0, "roughnessFactor": 0.3})

    names = list(JOINTS)
    world = {}
    for n, (parent, at) in JOINTS.items():
        world[n] = np.array(at) + (world[parent] if parent else 0.0)

    # Head: a box, and a face of two eyes and a mouth, morphed by the same two targets.
    head = merge([box((0.0, 0.17, 0.0), (0.27, 0.25, 0.25))])
    eyes = [box((x, 0.2, 0.128), (0.05, 0.06, 0.012)) for x in (-0.065, 0.065)]
    face = merge(eyes + [box((0.0, 0.1, 0.128), (0.1, 0.016, 0.012))])
    blink, smile = np.zeros_like(face["pos"]), np.zeros_like(face["pos"])
    blink[:48, 1] = -(face["pos"][:48, 1] - 0.2) * 0.9
    smile[48:, 0] = face["pos"][48:, 0] * 0.6
    smile[48:, 1] = (face["pos"][48:, 1] - 0.1) * 1.5
    nothing = np.zeros_like(head["pos"])
    hprim, fprim = g.primitive(head, head_mat), g.primitive(face, eye_mat)
    hprim["targets"] = [{"POSITION": g.accessor(nothing, "VEC3")}, {"POSITION": g.accessor(nothing, "VEC3")}]
    fprim["targets"] = [{"POSITION": g.accessor(blink, "VEC3")}, {"POSITION": g.accessor(smile, "VEC3")}]
    head_mesh = g.mesh("robot head", [hprim, fprim])
    g.doc["meshes"][head_mesh]["weights"] = [0.0, 0.0]
    g.doc["meshes"][head_mesh]["extras"] = {"targetNames": ["blink", "smile"]}
    bulb = g.node(name="bulb", translation=[0.0, 0.37, 0.0],
                  mesh=g.mesh("robot bulb", [g.primitive(merge([box((0, 0, 0), (0.05, 0.05, 0.05))]), bulb_mat)]))
    antenna = g.node(name="antenna", mesh=g.mesh("antenna", [g.primitive(merge([box((0, 0.32, 0), (0.015, 0.08, 0.015))]), eye_mat)]))
    head_node = g.node(name="head", mesh=head_mesh, children=[bulb, antenna])

    # Joints, children first.
    joint = {}
    for n in reversed(names):
        kids = [joint[c] for c in names if JOINTS[c][0] == n]
        if n == "neck":
            kids.append(head_node)
        node = {"name": n, "translation": list(JOINTS[n][1])}
        if kids:
            node["children"] = kids
        joint[n] = g.node(**node)

    body = merge([box(np.array(c) + world[j], s) for j, c, s in BOXES])
    of = np.repeat([names.index(j) for j, _, _ in BOXES], 24)
    joints = np.zeros((len(of), 4), np.uint8)
    joints[:, 0] = of
    weights = np.zeros((len(of), 4), np.float32)
    weights[:, 0] = 1.0
    prim = g.primitive(body, paint)
    prim["attributes"]["JOINTS_0"] = g.accessor(joints, "VEC4")
    prim["attributes"]["WEIGHTS_0"] = g.accessor(weights, "VEC4")
    ibm = np.zeros((len(names), 16), np.float32)
    for i, n in enumerate(names):
        ibm[i] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, *(-world[n]), 1]
    g.doc["skins"] = [{"name": "robot", "joints": [joint[n] for n in names], "skeleton": joint["hips"],
                       "inverseBindMatrices": g.accessor(ibm, "MAT4", target=False)}]
    body_node = g.node(name="robot body", mesh=g.mesh("robot", [prim]), skin=0)

    idle = Clip(g, "idle")
    t = [0.0, 1.0, 2.0]
    idle.add(joint["spine"], "rotation", t, [turn("x", 0), turn("x", 3), turn("x", 0)], "CUBICSPLINE")
    idle.add(joint["hips"], "translation", t, [(0, 0.86, 0), (0, 0.85, 0), (0, 0.86, 0)], "CUBICSPLINE")
    for side, s in (("L", 1), ("R", -1)):
        idle.add(joint["arm." + side], "rotation", t, [turn("z", s * a) for a in (4, 7, 4)], "CUBICSPLINE")
    idle.add(bulb, "scale", [0.0, 0.5, 1.0, 1.5, 2.0], [(k, k, k) for k in (1, 1.6, 1, 1.6, 1)], "STEP")
    gait(g, joint, "walk", 1.0, stride=28, knee=45, swing=24, elbow=12, lean=2, bounce=0.03)
    gait(g, joint, "run", 0.7, stride=48, knee=85, swing=45, elbow=75, lean=14, bounce=0.07)
    wave = Clip(g, "wave")
    t = [0.0, 0.4, 0.7, 1.0, 1.3, 1.7]
    wave.add(joint["arm.R"], "rotation", t, [turn("z", a) for a in (0, -150, -150, -150, -150, 0)], "CUBICSPLINE")
    wave.add(joint["forearm.R"], "rotation", t, [turn("z", a) for a in (0, 25, -35, 25, -35, 0)], "CUBICSPLINE")
    blinking = Clip(g, "face")
    blinking.add(head_node, "weights", [0.0, 1.0, 1.08, 1.16, 2.0, 2.4, 3.0],
                 [(0, 0), (0, 0), (1, 0), (0, 0), (0, 1), (0, 1), (0, 0)])

    g.doc["scenes"].append({"name": "character", "nodes": [body_node, joint["hips"]]})
    g.doc["scene"] = 0
    g.doc["extensionsUsed"] = []
    del g.doc["extensionsUsed"], g.doc["extensions"]
    for key in [k for k, v in g.doc.items() if v == []]:
        del g.doc[key]
    g.write(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
