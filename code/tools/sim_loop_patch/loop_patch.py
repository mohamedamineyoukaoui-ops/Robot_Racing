"""Patch the Donkey simulator so generated_road is built from a CLOSED road file (make_loop_road.py).

1. PathManager.MakeRandomPath (generated_road's random road) starts with:
       if (File.Exists(LOOP)) { MakePointPath(); return; }
   -> without the file the simulator behaves exactly as before.
2. PathManager.MakePointPath reads its "x,y,z" lines from LOOP on disk (File.ReadAllText) instead of
   Resources.Load("Track/" + pathToLoad).text; its own node loop already wraps the last node to the first (closed).
Reads the ORIGINAL backup, writes sim/patched_dll/Assembly-CSharp.dll, re-reads it to print the patched starts.
"""
import os

from pythonnet import load

load("coreclr")
import clr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
clr.AddReference(os.path.join(HERE, "pkg", "lib", "netstandard2.0", "Mono.Cecil.dll"))
from Mono.Cecil import AssemblyDefinition, ReaderParameters, DefaultAssemblyResolver  # noqa: E402
from Mono.Cecil.Cil import OpCodes  # noqa: E402

SIM_ROOT = os.environ.get("DONKEY_SIM_ROOT", os.path.join(os.path.expanduser("~"), "DonkeySim", "sim"))   # the folder holding DonkeySimWin/
SIM = os.path.join(SIM_ROOT, "DonkeySimWin", "donkey_sim_Data", "Managed")
SRC = os.path.join(SIM_ROOT, "backup_original_dll", "Assembly-CSharp.dll")   # copy of the ORIGINAL dll, made by hand
OUT = os.path.join(SIM_ROOT, "patched_dll", "Assembly-CSharp.dll")
LOOP = os.path.join(SIM_ROOT, "generated_road_loop.txt")


LINE_W, LINE_D, LINE_H, TRIG_H = 9.3, 1.0, 0.04, 60.0                  # world units: across, along, thick; trigger
                                                                         # height in local units (x 0.04 = 2.4)
LINE_Y = -0.45                # height of the blocks' centre above the path point: generated_road's RoadBuilder lays the
                              # strip roadHeightOffset = -0.47 below the path, so the 0.04-thick blocks rest ON the
                              # road (top 0.005 m above it). Was +0.03: 0.5 world units (6 cm) above the road, floating
N_SQ = 14                                                                # squares across the road
WHITE, BLACK, RED = (0.95, 0.95, 0.95), (0.05, 0.05, 0.05), (0.85, 0.08, 0.08)
LINE_X = -1.85                                                          # the road's centre is 0.23 m LEFT of the path
                                                                         # (nodes in the right lane, measured from above)


def add_start_line(mod, pm, point, sim, rp):
    from Mono.Cecil import MethodDefinition, MethodAttributes, ParameterDefinition, ParameterAttributes
    from Mono.Cecil.Cil import VariableDefinition
    core = AssemblyDefinition.ReadAssembly(os.path.join(sim, "UnityEngine.CoreModule.dll"), rp).MainModule
    phys = AssemblyDefinition.ReadAssembly(os.path.join(sim, "UnityEngine.PhysicsModule.dll"), rp).MainModule
    corlib = AssemblyDefinition.ReadAssembly(os.path.join(sim, "mscorlib.dll"), rp).MainModule

    def T(m, name):
        return next(t for t in m.Types if t.FullName == name)

    def M(t, name, sig=None):
        return mod.ImportReference(next(x for x in t.Methods if x.Name == name and (sig is None or sig(x))))
    go, tr, v3, col = T(core, "UnityEngine.GameObject"), T(core, "UnityEngine.Transform"), T(core, "UnityEngine.Vector3"), \
        T(core, "UnityEngine.Color")
    ren, mat = T(core, "UnityEngine.Renderer"), T(core, "UnityEngine.Material")
    collider, box = T(phys, "UnityEngine.Collider"), T(phys, "UnityEngine.BoxCollider")
    typ = T(corlib, "System.Type")
    one_type = lambda x: x.Parameters.Count == 1 and x.Parameters[0].ParameterType.FullName == "System.Type"   # noqa
    create, get_tr = M(go, "CreatePrimitive"), M(go, "get_transform")
    get_comp, add_comp = M(go, "GetComponent", one_type), M(go, "AddComponent", one_type)
    set_pos, set_rot, set_scale = M(tr, "set_position"), M(tr, "set_rotation"), M(tr, "set_localScale")
    translate = M(tr, "Translate", lambda x: x.Parameters.Count == 1 and
                  x.Parameters[0].ParameterType.FullName == "UnityEngine.Vector3")      # local space (rotation only)
    v3_ctor = M(v3, ".ctor", lambda x: x.Parameters.Count == 3)
    v3_add = M(v3, "op_Addition")
    white, set_color, get_mat = M(col, "get_white"), M(mat, "set_color"), M(ren, "get_material")
    set_trigger, set_size = M(collider, "set_isTrigger"), M(box, "set_size")
    from_handle = M(typ, "GetTypeFromHandle")
    node_t = next(t for t in mod.Types if t.Name == "PathNode")
    sl_t = next(t for t in mod.Types if t.Name == "startingLine")
    f_pos = next(f for f in node_t.Fields if f.Name == "pos")
    f_rot = next(f for f in node_t.Fields if f.Name == "rotation")

    meth = MethodDefinition("AddStartLine", MethodAttributes.Public | MethodAttributes.Static |
                            MethodAttributes.HideBySig, mod.TypeSystem.Void)
    meth.Parameters.Add(ParameterDefinition("node", getattr(ParameterAttributes, "None"), node_t))
    meth.Body.Variables.Add(VariableDefinition(mod.ImportReference(go)))
    meth.Body.InitLocals = True
    il = meth.Body.GetILProcessor()
    O = OpCodes
    color_ctor = M(col, ".ctor", lambda x: x.Parameters.Count == 3)
    set_enabled = M(ren, "set_enabled")

    def block(x, z, w, d, rgb=None, start_trigger=False):
        """one flat cube on the road: centre (x across, z along) from the path point + LINE_X, size w x d.
        rgb: its colour; start_trigger: invisible, tall trigger carrying the simulator's startingLine"""
        s = [(O.Ldc_I4_3,), (O.Call, create), (O.Stloc_0,),
             (O.Ldloc_0,), (O.Callvirt, get_tr), (O.Ldarg_0,), (O.Ldfld, f_pos),
             (O.Ldc_R4, 0.0), (O.Ldc_R4, LINE_Y), (O.Ldc_R4, 0.0), (O.Newobj, v3_ctor), (O.Call, v3_add),
             (O.Callvirt, set_pos),
             (O.Ldloc_0,), (O.Callvirt, get_tr), (O.Ldarg_0,), (O.Ldfld, f_rot), (O.Callvirt, set_rot),
             (O.Ldloc_0,), (O.Callvirt, get_tr), (O.Ldc_R4, LINE_X + x), (O.Ldc_R4, 0.0), (O.Ldc_R4, z),
             (O.Newobj, v3_ctor), (O.Callvirt, translate),
             (O.Ldloc_0,), (O.Callvirt, get_tr), (O.Ldc_R4, w), (O.Ldc_R4, LINE_H), (O.Ldc_R4, d),
             (O.Newobj, v3_ctor), (O.Callvirt, set_scale),
             (O.Ldloc_0,), (O.Ldtoken, mod.ImportReference(box)), (O.Call, from_handle), (O.Callvirt, get_comp),
             (O.Castclass, mod.ImportReference(box)), (O.Dup,), (O.Ldc_I4_1,), (O.Callvirt, set_trigger),
             (O.Ldc_R4, 1.0), (O.Ldc_R4, TRIG_H if start_trigger else 1.0), (O.Ldc_R4, 1.0), (O.Newobj, v3_ctor),
             (O.Callvirt, set_size),
             (O.Ldloc_0,), (O.Ldtoken, mod.ImportReference(ren)), (O.Call, from_handle), (O.Callvirt, get_comp),
             (O.Castclass, mod.ImportReference(ren))]
        if start_trigger:
            s += [(O.Ldc_I4_0,), (O.Callvirt, set_enabled),
                  (O.Ldloc_0,), (O.Ldtoken, sl_t), (O.Call, from_handle), (O.Callvirt, add_comp), (O.Pop,)]
        else:
            s += [(O.Callvirt, get_mat), (O.Ldc_R4, rgb[0]), (O.Ldc_R4, rgb[1]), (O.Ldc_R4, rgb[2]),
                  (O.Newobj, color_ctor), (O.Callvirt, set_color)]
        return s

    # the other tracks' start lines: a black / white checkered strip, 2 rows; roboracingleague_1's red ends
    seq = []
    sq = LINE_W / N_SQ
    for c in range(N_SQ):
        x = -LINE_W / 2 + (c + 0.5) * sq
        if c in (0, N_SQ - 1):
            seq += block(x, 0.0, sq, 2 * sq, RED)
            continue
        for r in range(2):
            z = (r - 0.5) * sq
            seq += block(x, z, sq, sq, BLACK if (c + r) % 2 else WHITE)
    seq += block(0.0, 0.0, LINE_W, 2 * sq, start_trigger=True) + [(O.Ret,)]
    from System import Single
    for s in seq:
        if len(s) == 1:
            il.Append(il.Create(s[0]))
        elif isinstance(s[1], float):
            il.Append(il.Create(s[0], Single(s[1])))
        else:
            il.Append(il.Create(s[0], s[1]))
    pm.Methods.Add(meth)

    # call it at the end of MakePointPath: AddStartLine(this.carPath.nodes[0]). The final `ret` becomes the first
    # instruction of the call (branches to it stay valid), then a new ret.
    get_item = next(i.Operand for m in pm.Methods for i in m.Body.Instructions
                    if i.OpCode.Name == "callvirt" and "List`1<PathNode>::get_Item" in str(i.Operand))
    f_cp = next(f for f in pm.Fields if f.Name == "carPath")
    cp_t = f_cp.FieldType.Resolve()
    f_nodes = mod.ImportReference(next(f for f in cp_t.Fields if f.Name == "nodes"))
    body = point.Body
    last = body.Instructions[body.Instructions.Count - 1]
    assert last.OpCode.Name == "ret"
    il = body.GetILProcessor()
    last.OpCode, last.Operand = OpCodes.Ldarg_0, None
    for x in (il.Create(OpCodes.Ldfld, f_cp), il.Create(OpCodes.Ldfld, f_nodes), il.Create(OpCodes.Ldc_I4_0),
              il.Create(OpCodes.Callvirt, get_item), il.Create(OpCodes.Call, meth), il.Create(OpCodes.Ret)):
        il.Append(x)


def main():
    res = DefaultAssemblyResolver()
    res.AddSearchDirectory(SIM)
    rp = ReaderParameters()
    rp.AssemblyResolver = res
    asm = AssemblyDefinition.ReadAssembly(SRC, rp)
    mod = asm.MainModule
    corlib = AssemblyDefinition.ReadAssembly(os.path.join(SIM, "mscorlib.dll"), rp).MainModule
    ftype = next(t for t in corlib.Types if t.FullName == "System.IO.File")
    exists = mod.ImportReference(next(m for m in ftype.Methods if m.Name == "Exists" and m.Parameters.Count == 1))
    read_all = mod.ImportReference(next(m for m in ftype.Methods if m.Name == "ReadAllText"
                                        and m.Parameters.Count == 1))
    pm = next(t for t in mod.Types if t.Name == "PathManager")
    point = next(m for m in pm.Methods if m.Name == "MakePointPath")
    rand = next(m for m in pm.Methods if m.Name == "MakeRandomPath")

    # 2. MakePointPath: instructions 3..15 (ldstr "Track/" ... callvirt get_text) -> ldstr LOOP; call ReadAllText
    ins = list(point.Body.Instructions)
    assert str(ins[3].Operand) == "Track/" and "get_text" in str(ins[15].Operand), [str(i) for i in ins[:17]]
    il = point.Body.GetILProcessor()
    keep = ins[16]
    for i in ins[3:16]:
        il.Remove(i)
    il.InsertBefore(keep, il.Create(OpCodes.Ldstr, LOOP))
    il.InsertBefore(keep, il.Create(OpCodes.Call, read_all))

    # 1. MakeRandomPath: if (File.Exists(LOOP)) { this.MakePointPath(); return; }
    il = rand.Body.GetILProcessor()
    first = rand.Body.Instructions[0]
    for x in (il.Create(OpCodes.Ldstr, LOOP), il.Create(OpCodes.Call, exists),
              il.Create(OpCodes.Brfalse, first), il.Create(OpCodes.Ldarg_0),
              il.Create(OpCodes.Call, point), il.Create(OpCodes.Ret)):
        il.InsertBefore(first, x)

    # 3. a starting line at the road's first point (end of MakePointPath): a flat white stripe across the road whose
    #    box collider is a tall TRIGGER carrying the simulator's own `startingLine` component (it sends
    #    collision_with_starting_line when the car's body crosses it)
    add_start_line(mod, pm, point, SIM, rp)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    asm.Write(OUT)
    chk = AssemblyDefinition.ReadAssembly(OUT, rp)
    t = next(t for t in chk.MainModule.Types if t.Name == "PathManager")
    for name, n in (("MakeRandomPath", 7), ("MakePointPath", 8)):
        m = next(m for m in t.Methods if m.Name == name)
        print(name + ":")
        for i in list(m.Body.Instructions)[:n]:
            print("   ", i.ToString())
    print("written:", OUT)


if __name__ == "__main__":
    main()
