"""v6 look patch, on top of the loop patch (tools/cecil/loop_patch.py): RoadBuilder.Init starts with
    V6Style.Apply(this);
(V6Style.dll, compiled from V6Style.cs, goes next to Assembly-CSharp.dll). V6Style acts only in generated_road and only
with sim/generated_road_style.txt present; otherwise the simulator is exactly the loop-patched one.

Reads   sim/patched_dll/Assembly-CSharp.dll        (the loop patch, unchanged)
Writes  sim/patched_dll_v6/Assembly-CSharp.dll + V6Style.dll
Install (simulator CLOSED): copy both into DonkeySimWin/donkey_sim_Data/Managed/. Undo: copy patched_dll/ (loop only)
or backup_original_dll/ (original) back over Assembly-CSharp.dll.

Build V6Style.dll (C# 5 compiler of Windows, against the simulator's own libraries):
    csc -noconfig -target:library -nostdlib -out:V6Style.dll -r:<Managed>\\mscorlib.dll -r:<Managed>\\System.dll
        -r:<Managed>\\System.Core.dll -r:<Managed>\\netstandard.dll -r:<Managed>\\UnityEngine.CoreModule.dll
        -r:<Managed>\\UnityEngine.ImageConversionModule.dll -r:<Managed>\\UnityEngine.PhysicsModule.dll
        -r:<Managed>\\UnityEngine.InputLegacyModule.dll -r:<Managed>\\UnityEngine.IMGUIModule.dll V6Style.cs
"""
import os
import shutil

from pythonnet import load

load("coreclr")
import clr  # noqa: E402

CECIL = r"C:\DonkeySim\tools\cecil\pkg\lib\netstandard2.0\Mono.Cecil.dll"
clr.AddReference(CECIL)
from Mono.Cecil import AssemblyDefinition, ReaderParameters, DefaultAssemblyResolver  # noqa: E402
from Mono.Cecil.Cil import OpCodes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_ROOT = r"C:\DonkeySim\sim"
MANAGED = os.path.join(SIM_ROOT, "DonkeySimWin", "donkey_sim_Data", "Managed")
SRC = os.path.join(SIM_ROOT, "patched_dll", "Assembly-CSharp.dll")
OUT_DIR = os.path.join(SIM_ROOT, "patched_dll_v6")
STYLE_DLL = os.path.join(HERE, "V6Style.dll")


def main():
    res = DefaultAssemblyResolver()
    res.AddSearchDirectory(MANAGED)
    res.AddSearchDirectory(HERE)
    rp = ReaderParameters()
    rp.AssemblyResolver = res
    asm = AssemblyDefinition.ReadAssembly(SRC, rp)
    mod = asm.MainModule
    style = AssemblyDefinition.ReadAssembly(STYLE_DLL, rp).MainModule
    vt = next(t for t in style.Types if t.Name == "V6Style")
    apply_ = mod.ImportReference(next(m for m in vt.Methods if m.Name == "Apply"))
    rb = next(t for t in mod.Types if t.Name == "RoadBuilder")
    init = next(m for m in rb.Methods if m.Name == "Init")
    assert not any("V6Style" in str(i.Operand) for i in init.Body.Instructions), "already patched"
    il = init.Body.GetILProcessor()
    first = init.Body.Instructions[0]
    il.InsertBefore(first, il.Create(OpCodes.Ldarg_0))
    il.InsertBefore(first, il.Create(OpCodes.Call, apply_))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "Assembly-CSharp.dll")
    asm.Write(out)
    shutil.copyfile(STYLE_DLL, os.path.join(OUT_DIR, "V6Style.dll"))
    chk = AssemblyDefinition.ReadAssembly(out, rp)
    m = next(m for m in next(t for t in chk.MainModule.Types if t.Name == "RoadBuilder").Methods if m.Name == "Init")
    print("RoadBuilder.Init:")
    for i in list(m.Body.Instructions)[:5]:
        print("   ", i.ToString())
    print("written:", OUT_DIR)


if __name__ == "__main__":
    main()
