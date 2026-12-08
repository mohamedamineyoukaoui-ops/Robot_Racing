import UnityPy, os
D = r"C:\DonkeySim\sim\DonkeySimWin\donkey_sim_Data"
env = UnityPy.load(D)
def props(m):
    t = m.object_reader.read_typetree() if hasattr(m, "object_reader") else m.read_typetree()
    sp = t.get("m_SavedProperties", {})
    out = {}
    for k in ("m_Floats", "m_Colors"):
        for e in sp.get(k, []):
            name, val = (e[0], e[1]) if isinstance(e, (list, tuple)) else (e.get("first"), e.get("second"))
            if name in ("_Glossiness", "_Metallic", "_GlossyReflections", "_SpecularHighlights", "_Exposure",
                        "_AtmosphereThickness", "_SunSize", "_SkyTint", "_GroundColor", "_Color", "_Tint"):
                out[name] = val
    sh = t.get("m_Shader")
    return t.get("m_Name"), out
for f in sorted(env.files):
    if not os.path.basename(f).startswith("level") or f.endswith(".resS"):
        continue
    sf = env.files[f]
    names, rs, ground = set(), None, None
    for o in sf.objects.values():
        if o.type.name == "GameObject":
            n = o.read().m_Name
            names.add(n)
            if n.lower() in ("ground", "terrain", "grass", "plane"):
                ground = o
        elif o.type.name == "RenderSettings":
            rs = o
    tag = "generated_road" if "ground" in names and any("road" in n.lower() for n in names) else ""
    print("==", os.path.basename(f), sorted(n for n in names if any(k in n.lower() for k in ("track", "road", "path", "warehouse", "monaco", "warren", "robo", "sparkfun", "mountain", "wave", "launch", "menu")))[:6], "has ground:", ground is not None,
          [n for n in names if n.lower() in ("ground", "terrain", "grass", "plane", "roadbuilder", "road")][:6])
    if rs is not None:
        t = rs.read_typetree()
        print("   ambientMode", t.get("m_AmbientMode"), "ambientSky", t.get("m_AmbientSkyColor"), "fog", t.get("m_Fog"))
        sb = t.get("m_SkyboxMaterial")
        try:
            m = rs.assets_file.environment and None
        except Exception:
            pass
        if sb and sb.get("m_PathID"):
            try:
                mat = rs.read().m_SkyboxMaterial.read()
                print("   skybox", props(mat))
            except Exception as e:
                print("   skybox ?", e)
    if ground is not None:
        try:
            go = ground.read()
            for c in go.m_Component:
                comp = (c.component if hasattr(c, "component") else c[1]).read()
                if comp.object_reader.type.name == "MeshRenderer":
                    for mp in comp.m_Materials:
                        print("   ground material", props(mp.read()))
        except Exception as e:
            print("   ground ?", e)
