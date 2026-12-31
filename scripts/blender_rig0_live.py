# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the game's own RIG0 programs on helper bones, live, inside Blender.

    blender --background --python scripts/blender_rig0_live.py -- \\
        model.glb --rigs <folder> [--bake] [--save out.blend]

Or install this file as an add-on (Preferences > Add-ons > Install from Disk):
3D View > Sidebar > RIG0 > choose the folder > Turn on. Move a `SKEL_*` bone,
by hand, clip or IK, and the `BM_*`/`MH_*`/`RB_*` muscles and `GM_*` garment
bones follow.

`blender_helper_constraints.py` reproduces these bones with native constraints
and needs no game data. This script runs the original programs instead, so the
result is the game's, but it needs them extracted:

    cargo run --release -p sixng-core --example rig0_chain -- \\
        <game> <work> <folder> set:<body rig set> <garment> ...

Use one or the other on an armature, not both. The folder holds game data: keep
it local. It has the blobs plus `chain.json`, in the order the game runs them
(rig group, then priority): {"rigs": [{"file": "1a2b3c4d.rig", "name": "..."}]}

Notes
- Model: exported with the full rig (`--rig native`), imported with the glTF
  importer's default bone direction ("Blender").
- Axes: glTF bones are Y up, the programs Z up: (x, y, z) -> (x, -z, y).
- Scale: the game multiplies scale down the chain per axis, without shear, so
  computed bones get `inherit_scale = NONE` and their final scale.
- Speed: each program is translated once to straight-line Python (one variable
  per register, dead code removed).
- Blocks up to 0x86 follow `bodyshape.rs`, plus four it does not run yet:
  0x23 copies a scalar, 0x44 a - b, 0x47 scalar * vec3, 0x57 distance between
  two points.
- Float inputs (body shape, breathing, contact compression) are left at 0.
- Not covered: simulated cloth, and the programs outside `deformation*`
  (facial, pose fix-ups, secondary motion).
"""
bl_info = {
    "name": "RIG0 live helper bones", "author": "SixNG contributors", "version": (1, 0, 0),
    "blender": (4, 2, 0), "location": "3D View > Sidebar > RIG0", "category": "Rigging",
    "description": "Muscle and garment helper bones computed live by the game's own RIG0 programs",
}
import json, math, os, struct, time

SEC_BLOCKS, SEC_INPUTS, SEC_OUTPUTS, SEC_PROGRAM = 0xE636C3E9, 0x2316833F, 0x7224F987, 0xB00F0959


def joaat(s):
    h = 0
    for c in s.lower().encode():
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


# --------------------------------------------------------------------- RIG0

class Rig:
    """Parsed RIG0: inputs/outputs as (channel, kind, register, hash); blocks as (type, start)."""

    def __init__(self, data, name=""):
        if data[:4] not in (b"RIG0", b"0GIR"):
            raise ValueError(f"{name}: not a RIG0 blob")
        u = lambda o: struct.unpack_from("<I", data, o)[0]
        sec = {u(u(0x14 + 4 * i)): u(0x14 + 4 * i) for i in range(u(0x10))}

        def channels(k):
            if k not in sec:
                return []
            o = sec[k]
            return [struct.unpack_from("<BBHI", data, o + 12 + 8 * i) for i in range(u(o + 8))]

        self.name, self.inputs, self.outputs = name, channels(SEC_INPUTS), channels(SEC_OUTPUTS)
        o = sec[SEC_BLOCKS]
        self.blocks = []
        for i in range(u(o + 8)):
            e = u(o + 16 + 4 * i)
            if e >> 24 == 0xFF:
                break
            self.blocks.append((e >> 24, e & 0xFFFFFF))
        o = sec[SEC_PROGRAM]
        self.prog = data[o + 8:min(o + u(o + 4), len(data))]


# Fixed-size blocks: operand widths in floats -> result width
_SIG = {0x40: ("11", 1), 0x44: ("11", 1), 0x46: ("11", 1), 0x42: ("111", 1), 0x41: ("33", 3), 0x45: ("33", 3),
        0x47: ("13", 3), 0x48: ("33", 3), 0x4B: ("33", 3), 0x43: ("331", 3), 0x55: ("331", 3), 0x50: ("43", 3),
        0x53: ("43", 3), 0x51: ("44", 4), 0x54: ("44", 4), 0x52: ("441", 4), 0x56: ("441", 4), 0x57: ("33", 1),
        0x60: ("33", 3), 0x61: ("33", 4), 0x62: ("333", 4)}


def decode(rig):
    """Blocks as flat instructions: (type, [(reg, width)...], (dst, width), constants)."""
    p = rig.prog
    H = lambda o: struct.unpack_from("<H", p, o)[0]
    W = lambda o: struct.unpack_from("<I", p, o)[0]
    F = lambda o, n: struct.unpack_from("<%df" % n, p, o)
    out = []
    for t, o in rig.blocks:
        if t in (0x20, 0x21, 0x22):
            n = {0x20: 1, 0x21: 3, 0x22: 4}[t]
            out.append(("const", [], (H(o), n), F(o + 2, n)))
        elif t == 0x85:
            n = H(o + 2)
            out.append(("const", [], (H(o), n), F(o + 4, n)))
        elif t in (0x23, 0x24, 0x25):
            n = {0x23: 1, 0x24: 3, 0x25: 4}[t]
            out.append(("copy", [(H(o), n)], (H(o + 2), n), None))
        elif t in (0x70, 0x71):
            for i in range(W(o + 0x12)):
                e = o + 0x16 + 0x12 * i
                out.append((t, [(H(o), 3)], (H(e), 1), F(e + 2, 4)))
        elif t in (0x81, 0x82, 0x83):
            n, m = W(o + 8), {0x81: 1, 0x82: 3, 0x83: 4}[t]
            if n:
                regs = struct.unpack_from("<%dH" % n, p, o + 12 + 4 * n)
                out.append((t, [(H(o + 2), 1)] + [(r, m) for r in regs], (H(o), m), (p[o + 4] & 1, F(o + 12, n))))
        elif t == 0x84:
            n = W(o)
            ix, wt = o + 4, o + 4 + 48 * n
            of, qq = wt + 32 * n, wt + 128 * n
            ds = qq + 128 * n
            for i in range(n):
                src, k8 = [], []
                for k in range(8):
                    w = F(wt + 4 * (8 * i + k), 1)[0]
                    if w:
                        src += [(H(ix + 2 * (24 * i + 3 * k)), 3), (H(ix + 2 * (24 * i + 3 * k + 1)), 4), (H(ix + 2 * (24 * i + 3 * k + 2)), 3)]
                        k8.append((w, [F(of + 4 * (24 * i + 8 * c + k), 1)[0] for c in range(3)], [F(qq + 4 * (32 * i + 8 * c + k), 1)[0] for c in range(4)]))
                # all sources are read before either result is written
                out.append(("skin", src, (H(ds + 4 * i), 3), (k8, H(ds + 4 * i + 2))))
        elif t == 0x86:
            nt, ns, nq = H(o), H(o + 2), H(o + 4)
            d = o + 8 + 6 * (nt + ns + nq)
            for i in range(nt + ns + nq):
                m = 4 if i >= nt + ns else 3
                a, w, b = (H(o + 8 + 6 * i + 2 * z) for z in range(3))
                out.append((t, [(a, m), (w, 1)], (b, m), F(d, m)))
                d += 4 * m
        elif t in _SIG:
            a, m = _SIG[t]
            out.append((t, [(H(o + 2 * i), int(x)) for i, x in enumerate(a)], (H(o + 2 * len(a)), m), None))
        else:
            raise ValueError(f"{rig.name}: unknown block 0x{t:02x}")
    return out


def _writes(ins):
    r = [ins[2]]
    if ins[0] == "skin":
        r.append((ins[3][1], 4))
    return r


# ---- helpers called by the generated code

def _qpow(x, y, z, w, k):
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    a = math.acos(min(1.0, w))
    s = math.sin(a)
    f = math.sin(a * k) / s if s > 1e-6 else k
    return x * f, y * f, z * f, math.cos(a * k)


def _norm3(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n) if n else (x, y, z)


def _norm4(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / n, y / n, z / n, w / n) if n else (x, y, z, w)


def _arc(ax, ay, az, bx, by, bz):
    ax, ay, az = _norm3(ax, ay, az)
    bx, by, bz = _norm3(bx, by, bz)
    d = ax * bx + ay * by + az * bz
    if abs(d + 1) < 1e-6:
        x, y, z = _norm3(ay, -ax, 0.0) if abs(ax) < 0.9 else _norm3(-az, 0.0, ax)
        return x, y, z, 0.0
    return _norm4(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx, 1 + d)


def _frame(ax, ay, az, bx, by, bz, cx, cy, cz):
    x = _norm3(bx - ax, by - ay, bz - az)
    v = (cx - ax, cy - ay, cz - az)
    d = x[0] * v[0] + x[1] * v[1] + x[2] * v[2]
    y = _norm3(v[0] - d * x[0], v[1] - d * x[1], v[2] - d * x[2])
    z = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
    m = ((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))
    t = m[0][0] + m[1][1] + m[2][2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return _norm4((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, s / 4)
    i = max(range(3), key=lambda k: m[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1 + m[i][i] - m[j][j] - m[k][k], 1e-12)) * 2
    q = [0.0] * 4
    q[i], q[j], q[k], q[3] = s / 4, (m[j][i] + m[i][j]) / s, (m[k][i] + m[i][k]) / s, (m[k][j] - m[j][k]) / s
    return _norm4(*q)


def _curve(x, wrap, knots, vals, quat):
    if wrap:
        x -= math.floor(x)
    n = len(knots)
    if n == 1:
        return vals[0]
    j = 0
    while j + 2 < n and knots[j + 1] < x:
        j += 1
    s = min(1.0, max(0.0, (x - knots[j]) / max(knots[j + 1] - knots[j], 1e-10)))
    a, b = vals[j], vals[j + 1]
    if quat and sum(p * q for p, q in zip(a, b)) < 0:
        b = [-v for v in b]
    r = [p + s * (q - p) for p, q in zip(a, b)]
    return _norm4(*r) if quat else r


def _blendq(rows):
    x, y, z, w = rows[0]
    for q in rows[1:]:
        if x * q[0] + y * q[1] + z * q[2] + w * q[3] < 0:
            x, y, z, w = x - q[0], y - q[1], z - q[2], w - q[3]
        else:
            x, y, z, w = x + q[0], y + q[1], z + q[2], w + q[3]
    n = x * x + y * y + z * z + w * w
    if n <= 1e-5:
        return 0.0, 0.0, 0.0, 0.0
    n = math.sqrt(n)
    return x / n, y / n, z / n, w / n


def _rot(q, v):
    """Expressions of v rotated by unit quaternion q (temporaries first)."""
    x, y, z, w = q
    a, b, c = v
    pre = f"tx=2*({y}*{c}-{z}*{b});ty=2*({z}*{a}-{x}*{c});tz=2*({x}*{b}-{y}*{a})"
    return pre, [f"{a}+{w}*tx+({y}*tz-{z}*ty)", f"{b}+{w}*ty+({z}*tx-{x}*tz)", f"{c}+{w}*tz+({x}*ty-{y}*tx)"]


def _mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [f"{aw}*{bx}+{ax}*{bw}+{ay}*{bz}-{az}*{by}", f"{aw}*{by}-{ax}*{bz}+{ay}*{bw}+{az}*{bx}",
            f"{aw}*{bz}+{ax}*{by}-{ay}*{bx}+{az}*{bw}", f"{aw}*{bw}-{ax}*{bx}-{ay}*{by}-{az}*{bz}"]


def compile_rig(rig, bones):
    """Translate to a Python function f(L, floats): reads and updates L, a dict
    bone hash -> [translation, rotation (x, y, z, w), scale]."""
    ins = decode(rig)
    outs = [(t, r, h) for t, k, r, h in rig.outputs if k == 3 and t <= 2 and h in bones]
    if not outs:
        return None
    live = {x for t, r, _ in outs for x in range(r, r + (4 if t == 1 else 3))}
    keep = []
    for i in reversed(ins):
        d = {x for r, n in _writes(i) for x in range(r, r + n)}
        if d & live:
            keep.append(i)
            live -= d
            live |= {x for r, n in i[1] for x in range(r, r + n)}
    keep.reverse()
    # registers are single-assignment here: every write gets a fresh name
    name, code, count = {}, [], 0
    for t, k, r, h in rig.inputs:
        n = 4 if t == 1 and k == 3 else 3 if k == 3 and t <= 2 else 1
        if not live & set(range(r, r + n)):
            continue
        for x in range(n):
            name[r + x] = f"i{r + x}"
        lhs = ",".join(f"i{r + x}" for x in range(n)) + ("," if n == 1 else "")
        if k == 3 and t <= 2:
            code.append(f"{lhs}=L[{h}][{t}]" if h in bones else f"{lhs}={(0.0,) * n}")
        else:
            code.append(f"i{r}=V.get({h},0.0)")

    def get(r, n):
        return [name.get(x, "0.0") for x in range(r, r + n)]

    def put(r, exprs):
        nonlocal count
        count += 1
        v = [f"v{count}_{j}" for j in range(len(exprs))]
        code.extend(f"{a}={e}" for a, e in zip(v, exprs))
        name.update({r + j: a for j, a in enumerate(v)})

    def call(r, n, expr):
        nonlocal count
        count += 1
        v = [f"v{count}_{j}" for j in range(n)]
        code.append(",".join(v) + "=" + expr)
        name.update({r + j: a for j, a in enumerate(v)})

    lit = lambda f: f"({f!r})" if f < 0 else repr(f)
    for t, src, (d, m), k in keep:
        a = [get(r, n) for r, n in src]
        J = lambda *vs: ",".join(x for v in vs for x in v)
        if t == "const":
            name.update({d + j: lit(f) for j, f in enumerate(k)})
        elif t == "copy":
            name.update({d + j: x for j, x in enumerate(a[0])})
        elif t in (0x40, 0x41):
            put(d, [f"{p}+{q}" for p, q in zip(*a)])
        elif t in (0x44, 0x45):
            put(d, [f"{p}-{q}" for p, q in zip(*a)])
        elif t in (0x46, 0x48):
            put(d, [f"{p}*{q}" for p, q in zip(*a)])
        elif t == 0x47:
            put(d, [f"{a[0][0]}*{q}" for q in a[1]])
        elif t in (0x42, 0x43):
            put(d, [f"{p}+{q}*{a[2][0]}" for p, q in zip(a[0], a[1])])
        elif t == 0x4B:
            put(d, [f"{p}/{q} if {q} else 0.0" for p, q in zip(*a)])
        elif t == 0x55:
            put(d, [f"{p}+({q}-{p})*{a[2][0]}" for p, q in zip(a[0], a[1])])
        elif t in (0x50, 0x53):
            q = a[0]
            if t == 0x53:
                q = [f"(-{x})" for x in q[:3]] + q[3:]
            pre, e = _rot(q, a[1])
            code.append(pre)
            put(d, e)
        elif t in (0x51, 0x54):
            q = a[0]
            if t == 0x54:
                q = [f"(-{x})" for x in q[:3]] + q[3:]
            put(d, _mul(q, a[1]))
        elif t == 0x52:   # a * nlerp(identity, b, k)
            f, b = a[2][0], a[1]
            code.append(f"g=-{f} if {b[3]}<0 else {f}")
            code.append(f"p,q,r,s=N4(g*{b[0]},g*{b[1]},g*{b[2]},{f}*(abs({b[3]})-1)+1)")
            put(d, _mul(a[0], list("pqrs")))
        elif t == 0x56:
            code.append("g=-1.0 if " + "+".join(f"{p}*{q}" for p, q in zip(a[0], a[1])) + "<0 else 1.0")
            call(d, 4, "N4(" + ",".join(f"{p}+{a[2][0]}*(g*{q}-{p})" for p, q in zip(a[0], a[1])) + ")")
        elif t == 0x57:
            put(d, ["S(" + "+".join(f"({p}-{q})**2" for p, q in zip(*a)) + ")"])
        elif t == 0x60:
            code.append("p,q,r=" + ",".join(f"{q}-{p}" for p, q in zip(*a)))
            call(d, 3, "N3(p,q,r) if p*p+q*q+r*r>1e-12 else (1.0,0.0,0.0)")
        elif t == 0x61:
            call(d, 4, f"ARC({J(*a)})")
        elif t == 0x62:
            call(d, 4, f"FRAME({J(*a)})")
        elif t in (0x70, 0x71):
            code.append("g=" + "+".join(f"{p}*{lit(q)}" for p, q in zip(a[0], k)))
            e = f"(1-g)*{lit(k[3])}+1" if t == 0x70 else f"1-{lit(k[3])}*S(abs(2-S(abs(2*g+2))))"
            put(d, [f"max(0.0,{e})"])
        elif t in (0x81, 0x82, 0x83):
            vals = "(" + ",".join("(" + J(v) + ",)" for v in a[1:]) + ",)"
            call(d, m, f"CURVE({a[0][0]},{k[0]},{k[1]!r},{vals},{t == 0x83})")
            if m == 1:
                code[-1] = code[-1].replace("=", ",=", 1)
        elif t == "skin":
            pos, rows = [[], [], []], []
            for i, (w, off, lq) in enumerate(k[0]):
                T, Q, S = a[3 * i:3 * i + 3]
                code.append("p,q,r=" + ",".join(f"{s}*{lit(x)}" for s, x in zip(S, off)))
                pre, e = _rot(Q, list("pqr"))
                code.append(pre)
                count += 1
                for c in range(3):
                    code.append(f"k{count}_{c}={w!r}*({T[c]}+{e[c]})")
                    pos[c].append(f"k{count}_{c}")
                rows.append("(" + ",".join(f"{w!r}*({x})" for x in _mul(Q, [lit(x) for x in lq])) + ")")
            rot = f"BLENDQ(({','.join(rows)},))"
            put(d, ["+".join(x) or "0.0" for x in pos])
            call(k[1], 4, rot)
        elif t == 0x86:
            w = a[1][0]
            if m == 3:
                put(d, [f"{p}+{w}*{lit(q)}" for p, q in zip(a[0], k)])
            else:
                count += 1
                v = [f"v{count}_{j}" for j in range(4)]
                code.append(f"if {w}:")
                code.append(f" p,q,r,s=QPOW({','.join(lit(x) for x in k)},{w})")
                code.extend(f" {x}={e}" for x, e in zip(v, _mul(a[0], list("pqrs"))))
                code.append(f"else: {','.join(v)}={J(a[0])}")
                name.update({d + j: x for j, x in enumerate(v)})
    # outputs are written together, after the whole program ran
    code += [f"L[{h}][{t}]=({','.join(get(r, 4 if t == 1 else 3))})" for t, r, h in outs]
    env = dict(S=math.sqrt, N3=_norm3, N4=_norm4, ARC=_arc, FRAME=_frame, CURVE=_curve, BLENDQ=_blendq, QPOW=_qpow, max=max, abs=abs)
    src = "def f(L,V):\n " + "\n ".join(code)
    exec(compile(src, f"<{rig.name}>", "exec"), env)
    return env["f"]


class Chain:
    """A folder of RIG0 blobs compiled for a set of bones (hashes)."""

    def __init__(self, folder, bones):
        with open(os.path.join(folder, "chain.json"), encoding="utf-8") as f:
            items = json.load(f)["rigs"]
        self.rigs, self.read, self.driven = [], set(), set()
        for it in items:
            with open(os.path.join(folder, os.path.basename(it["file"])), "rb") as f:
                rig = Rig(f.read(), it.get("name", it["file"]))
            fn = compile_rig(rig, bones)
            if fn:
                self.rigs.append((rig.name, fn))
                self.read |= {h for t, k, r, h in rig.inputs if k == 3 and t <= 2 and h in bones}
                self.driven |= {h for t, k, r, h in rig.outputs if k == 3 and t <= 2 and h in bones}
        self.read -= self.driven

    def run(self, L, floats=None):
        floats = floats or {}
        for _, fn in self.rigs:
            fn(L, floats)


# ------------------------------------------------------------------ Blender
try:
    import bpy
    from bpy.app.handlers import persistent
    from mathutils import Quaternion, Vector
except ImportError:   # the evaluator above also works outside Blender
    bpy = None

if bpy:
    LIVE, BUSY = {}, [False]

    # SixNG exports every bone in glTF axes (Y up); the programs use the game's
    # (Z up). It is the same quarter turn for every bone, and its own inverse pair.
    def to_game(t, q, s):
        return [(t[0], -t[2], t[1]), (q.x, -q.z, q.y, q.w), (s[0], s[2], s[1])]

    def from_game(t, q, s):
        return Vector((t[0], t[2], -t[1])), Quaternion((q[3], q[0], q[2], -q[1])), (s[0], s[2], s[1])

    class Live:
        """Bones and rest data of one armature. Needs the glTF importer's default
        bone direction ("Blender"), which keeps the exported bone axes."""

        def __init__(self, ob):
            names = {joaat(b.name): b.name for b in ob.data.bones}
            self.chain = Chain(bpy.path.abspath(ob["rig0_folder"]), set(names))
            if not self.chain.driven:
                raise ValueError("no program moves a bone of this armature (export with --rig native)")
            self.rest, self.order, self.key, self.ms, self.n = {}, [], None, 0.0, len(ob.data.bones)
            for b in ob.data.bones:
                h = joaat(b.name)
                m = b.parent.matrix_local.inverted_safe() @ b.matrix_local if b.parent else b.matrix_local
                t, q, _ = m.decompose()
                self.rest[h] = to_game(t, q, (1.0, 1.0, 1.0))
                if h in self.chain.driven:   # Blender lists parents before children
                    ph = joaat(b.parent.name) if b.parent else None
                    self.order.append((h, b.name, ph if ph in self.chain.driven else None, t, m.to_3x3().inverted(), q.inverted()))
            self.names = names
            self.inp = [(h, names[h], ob.data.bones[names[h]].parent) for h in self.chain.read]
            self.inp = [(h, n, p.name if p and joaat(p.name) not in self.chain.driven else None, p is None) for h, n, p in self.inp]

        def inputs(self, ev):
            """Local transform of every bone the programs read, constraints and IK included."""
            pb, out, inv = ev.pose.bones, {}, {}
            for h, n, p, root in self.inp:
                b = pb[n]
                if p:
                    if p not in inv:
                        inv[p] = pb[p].matrix.inverted_safe()
                    m = inv[p] @ b.matrix
                elif root:
                    m = b.matrix
                else:   # child of a computed bone: its own channels over the rest pose
                    t, r, _ = from_game(*self.rest[h])
                    l, q, s = b.matrix_basis.decompose()
                    out[h] = to_game(t + r @ l, r @ q, s)
                    continue
                out[h] = to_game(*m.decompose())
            return out

        def solve(self, ob, ev, force=False):
            t0 = time.perf_counter()
            inp = self.inputs(ev)
            key = [round(x, 6) for v in inp.values() for c in v for x in c]
            if key == self.key and not force:
                return False
            self.key = key
            L = {h: list(v) for h, v in self.rest.items()}
            L.update(inp)
            self.chain.run(L)
            pb, scale = ob.pose.bones, {}
            for h, n, parent, rt, ri, rqi in self.order:
                t, q, s = from_game(*L[h])
                b = pb[n]
                if parent:   # the game multiplies scale down the chain per axis, without shear
                    c = scale[parent]
                    s = (s[0] * c[0], s[1] * c[1], s[2] * c[2])
                scale[h] = s
                b.location = ri @ (t - rt)
                b.rotation_quaternion = rqi @ q
                b.scale = s
            self.ms = (time.perf_counter() - t0) * 1000
            return True

    def get_live(ob):
        lv = LIVE.get(ob.name)
        if lv is None or lv.n != len(ob.data.bones):
            lv = LIVE[ob.name] = Live(ob)
            ob["rig0_ms"] = 0.0
        return lv

    def refresh(depsgraph, force=False):
        if BUSY[0]:
            return
        BUSY[0] = True
        try:
            for ob in [o for o in depsgraph.scene.objects if o.type == "ARMATURE" and o.get("rig0_on")]:
                try:
                    get_live(ob).solve(ob, ob.evaluated_get(depsgraph), force)
                except Exception as e:   # never leave a failing handler running on every redraw
                    ob["rig0_on"] = False
                    print(f"RIG0 live: stopped on {ob.name}: {e!r}")
        finally:
            BUSY[0] = False

    @persistent
    def on_update(scene, depsgraph=None):
        if depsgraph:
            refresh(depsgraph)

    @persistent
    def on_load(*_):
        LIVE.clear()

    def enable(ob, folder):
        ob["rig0_folder"] = folder
        LIVE.pop(ob.name, None)
        lv = get_live(ob)
        old = {}
        for _, n, *_r in lv.order:
            old[n] = [ob.data.bones[n].inherit_scale, ob.pose.bones[n].rotation_mode]
            ob.data.bones[n].inherit_scale = "NONE"
            ob.pose.bones[n].rotation_mode = "QUATERNION"
        if "rig0_old" not in ob:
            ob["rig0_old"] = json.dumps(old)
        ob["rig0_on"] = True
        return lv

    def disable(ob, reset=True):
        ob["rig0_on"] = False
        if reset:
            for n, (inh, mode) in json.loads(ob.get("rig0_old", "{}")).items():
                if n in ob.pose.bones:
                    b = ob.pose.bones[n]
                    b.location, b.rotation_quaternion, b.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
                    b.rotation_mode, ob.data.bones[n].inherit_scale = mode, inh
            if "rig0_old" in ob:
                del ob["rig0_old"]
        LIVE.pop(ob.name, None)

    class RIG0_OT_enable(bpy.types.Operator):
        bl_idname, bl_label, bl_options = "rig0.enable", "Turn on", {"REGISTER", "UNDO"}
        bl_description = "Compute muscle and garment bones live"

        @classmethod
        def poll(cls, c):
            return c.object and c.object.type == "ARMATURE"

        def execute(self, c):
            try:
                lv = enable(c.object, c.scene.rig0_folder)
            except Exception as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            refresh(c.evaluated_depsgraph_get(), True)
            self.report({"INFO"}, f"{len(lv.chain.rigs)} programs, {len(lv.order)} bones")
            return {"FINISHED"}

    class RIG0_OT_disable(bpy.types.Operator):
        bl_idname, bl_label, bl_options = "rig0.disable", "Turn off", {"REGISTER", "UNDO"}
        bl_description = "Stop computing and return the computed bones to rest"

        @classmethod
        def poll(cls, c):
            return c.object and c.object.get("rig0_on")

        def execute(self, c):
            disable(c.object)
            return {"FINISHED"}

    class RIG0_OT_bake(bpy.types.Operator):
        bl_idname, bl_label, bl_options = "rig0.bake", "Bake to keyframes", {"REGISTER", "UNDO"}
        bl_description = "Key the computed bones over the scene range and turn the live mode off, for renders on machines without the add-on"
        poll = RIG0_OT_disable.poll

        def execute(self, c):
            ob, sc, now = c.object, c.scene, c.scene.frame_current
            names = [o[1] for o in get_live(ob).order]
            for f in range(sc.frame_start, sc.frame_end + 1):
                sc.frame_set(f)
                for n in names:
                    for path in ("location", "rotation_quaternion", "scale"):
                        ob.pose.bones[n].keyframe_insert(path, frame=f)
            disable(ob, reset=False)
            sc.frame_set(now)
            return {"FINISHED"}

    class RIG0_PT_panel(bpy.types.Panel):
        bl_label, bl_space_type, bl_region_type, bl_category = "RIG0 live", "VIEW_3D", "UI", "RIG0"

        def draw(self, c):
            l, ob = self.layout, c.object
            l.prop(c.scene, "rig0_folder")
            if not ob or ob.type != "ARMATURE":
                l.label(text="Select an armature")
                return
            if ob.get("rig0_on"):
                lv = LIVE.get(ob.name)
                l.operator("rig0.disable", icon="PAUSE")
                l.operator("rig0.bake", icon="KEYTYPE_KEYFRAME_VEC")
                if lv:
                    l.label(text=f"{len(lv.chain.rigs)} programs, {len(lv.order)} bones")
                    l.label(text=f"{lv.ms:.0f} ms per pose")
            else:
                l.operator("rig0.enable", icon="PLAY")

    CLASSES = (RIG0_OT_enable, RIG0_OT_disable, RIG0_OT_bake, RIG0_PT_panel)

    def register():
        for k in CLASSES:
            bpy.utils.register_class(k)
        bpy.types.Scene.rig0_folder = bpy.props.StringProperty(name="Programs", subtype="DIR_PATH", description="Folder with chain.json and the RIG0 blobs")
        bpy.app.handlers.depsgraph_update_post.append(on_update)
        bpy.app.handlers.frame_change_post.append(on_update)
        bpy.app.handlers.load_post.append(on_load)

    def unregister():
        for l, f in ((bpy.app.handlers.depsgraph_update_post, on_update), (bpy.app.handlers.frame_change_post, on_update), (bpy.app.handlers.load_post, on_load)):
            if f in l:
                l.remove(f)
        del bpy.types.Scene.rig0_folder
        for k in reversed(CLASSES):
            bpy.utils.unregister_class(k)

    def main(argv):
        import argparse
        p = argparse.ArgumentParser(prog="blender_rig0_live.py")
        p.add_argument("model", nargs="?", help=".glb to import (default: the open scene)")
        p.add_argument("--rigs", required=True, help="folder with chain.json")
        p.add_argument("--bake", action="store_true", help="key the scene range and turn live mode off")
        p.add_argument("--save", help=".blend to write")
        a = p.parse_args(argv)
        if a.model:
            bpy.ops.import_scene.gltf(filepath=os.path.abspath(a.model))
        ob = max((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), key=lambda o: len(o.data.bones))
        bpy.context.view_layer.objects.active = ob
        lv = enable(ob, os.path.abspath(a.rigs))
        refresh(bpy.context.evaluated_depsgraph_get(), True)
        print(f"RIG0 live: {len(lv.chain.rigs)} programs, {len(lv.order)} bones on {ob.name}")
        if a.bake:
            bpy.ops.rig0.bake()
        if a.save:
            bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save))

    if __name__ == "__main__":
        import sys
        register()
        if "--" in sys.argv:
            main(sys.argv[sys.argv.index("--") + 1:])
