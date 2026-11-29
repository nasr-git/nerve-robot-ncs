"""Minimal Collada (MakeHuman export) reader: skinned meshes + skeleton, numpy only."""
import xml.etree.ElementTree as ET
import numpy as np

N = "{http://www.collada.org/2005/11/COLLADASchema}"


def _floats(e):
    return np.array(e.text.split(), float)


def _ints(e):
    return np.array(e.text.split(), int)


def _mat(e):
    return _floats(e).reshape(4, 4)


class Joint:
    def __init__(self, name, local, parent):
        self.name, self.local, self.parent = name, local, parent


def load(path):
    root = ET.parse(path).getroot()
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    # ---- skeleton (rest world matrices)
    joints = {}

    def walk(node, parent_world, parent_name):
        m = node.find(N + "matrix")
        local = _mat(m) if m is not None else np.eye(4)
        world = parent_world @ local
        if node.get("type") == "JOINT":
            name = node.get("sid") or node.get("name")
            joints[name] = {"world": world, "parent": parent_name, "local": local}
            parent_name = name
        for c in node.findall(N + "node"):
            walk(c, world, parent_name)
        return world

    scene = root.find(N + "library_visual_scenes")
    objects = []
    for vs in scene:
        for n in vs.findall(N + "node"):
            if n.find(N + "instance_controller") is None:
                walk(n, np.eye(4), None)
            else:
                objects.append(n)
    # materials -> image file
    mat_img = {}
    for mat in root.iter(N + "material"):
        eff = ids[mat.find(N + "instance_effect").get("url")[1:]]
        img = None
        for s2d in eff.iter(N + "surface"):
            img_id = s2d.find(N + "init_from").text
            img = ids[img_id].find(N + "init_from").text
            break
        if img is None:
            for t in eff.iter(N + "texture"):
                tid = t.get("texture")
                if tid in ids and ids[tid].tag == N + "image":
                    img = ids[tid].find(N + "init_from").text
        col = None
        for d in eff.iter(N + "diffuse"):
            c = d.find(N + "color")
            if c is not None:
                col = _floats(c)[:3]
        mat_img[mat.get("id")] = (img, col)
    # ---- meshes
    meshes = []
    for obj in objects:
        ic = obj.find(N + "instance_controller")
        ctrl = ids[ic.get("url")[1:]]
        skin = ctrl.find(N + "skin")
        geom = ids[skin.get("source")[1:]]
        bind_shape = _mat(skin.find(N + "bind_shape_matrix"))
        jn = skin.find(N + "joints")
        src = {i.get("semantic"): i.get("source")[1:] for i in jn.findall(N + "input")}
        ja = ids[src["JOINT"]].find(N + "Name_array")
        ja = ja if ja is not None else ids[src["JOINT"]].find(N + "IDREF_array")
        jnames = ja.text.split()
        ibm = _floats(ids[src["INV_BIND_MATRIX"]].find(N + "float_array")).reshape(-1, 4, 4)
        vw = skin.find(N + "vertex_weights")
        inp = {i.get("semantic"): (i.get("source")[1:], int(i.get("offset"))) for i in vw.findall(N + "input")}
        wts = _floats(ids[inp["WEIGHT"][0]].find(N + "float_array"))
        vcount = _ints(vw.find(N + "vcount"))
        v = _ints(vw.find(N + "v")).reshape(-1, 2)
        mesh = geom.find(N + "mesh")
        srcs = {s.get("id"): _floats(s.find(N + "float_array")).reshape(-1, int(s.find(N + "technique_common").find(N + "accessor").get("stride")))
                for s in mesh.findall(N + "source")}
        vin = mesh.find(N + "vertices").find(N + "input")
        pos = srcs[vin.get("source")[1:]]
        poly = mesh.find(N + "polylist")
        inputs = {i.get("semantic"): (i.get("source")[1:], int(i.get("offset"))) for i in poly.findall(N + "input")}
        stride = max(o for _, o in inputs.values()) + 1
        pc = _ints(poly.find(N + "vcount"))
        p = _ints(poly.find(N + "p")).reshape(-1, stride)
        tris, k = [], 0
        for c in pc:
            for j in range(1, c - 1):
                tris.append((k, k + j, k + j + 1))
            k += c
        tris = np.array(tris)
        corner_v = p[:, inputs["VERTEX"][1]]
        corner_uv = srcs[inputs["TEXCOORD"][0]][p[:, inputs["TEXCOORD"][1]]][:, :2] if "TEXCOORD" in inputs else None
        # sparse weights -> dense top-4
        nv = len(pos)
        J = np.zeros((nv, 4), int)
        W = np.zeros((nv, 4))
        k = 0
        for i, c in enumerate(vcount):
            pairs = v[k:k + c]
            k += c
            if c:
                ww = wts[pairs[:, 1]]
                order = np.argsort(-ww)[:4]
                J[i, :len(order)] = pairs[order, 0]
                W[i, :len(order)] = ww[order]
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        bm = ic.find(".//" + N + "instance_material")
        mat_id = bm.get("target")[1:] if bm is not None else None
        meshes.append({"name": obj.get("id") or obj.get("name"), "geom_id": geom.get("id"), "pos": pos, "tris": tris,
                       "corner_v": corner_v, "corner_uv": corner_uv, "bind_shape": bind_shape,
                       "joint_names": jnames, "ibm": ibm, "J": J, "W": W,
                       "node_matrix": _mat(obj.find(N + "matrix")) if obj.find(N + "matrix") is not None else np.eye(4),
                       "material": mat_id, "image": mat_img.get(mat_id, (None, None))[0],
                       "color": mat_img.get(mat_id, (None, None))[1]})
    return joints, meshes
