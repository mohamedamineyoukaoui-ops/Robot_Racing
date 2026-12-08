// v6: the look of the patched generated_road, read from a style file at every road build.
// Called by the patched RoadBuilder.Init (sim_style/style_patch.py). Acts ONLY in the scene "generated_road" and only
// when STYLE exists; the scene's own values are saved at the first call and restored before every apply, so a key
// left out (or a missing file) means "as the original scene".
//
// Style file: one "key=value" per line (decimal POINTS), all optional:
//   road_texture=C:\...\road.png     the road strip's texture (lines included; repeats every 5 path points along)
//   road_width=5                     half-width of the strip, world units (5 = original: lines at +-0.5 m)
//   ground_texture=C:\...\ground.png ground texture
//   ground_tiling=1000               texture repeats across the ground plane
//   ground_tint=r,g,b                0..1 multiplier of the ground texture
//   sun_intensity=1.0
//   sun_color=r,g,b
//   sun_rotation=x,y                 degrees: elevation, direction
//   shadow_strength=1.0              0..1
//   ambient=r,g,b                    flat ambient light (default: the scene's skybox ambient)
//   sky_tint=r,g,b                   procedural sky tint
//   sky_exposure=1.3                 procedural sky brightness
//   prop=<folder>,x,z,rot,scale      (repeatable) a tree / chair / cone beside the road, no collider (folders walls*: solid)
//   prop=<folder>,x,y,z,rx,ry,rz,scale  the same, any position and rotation (the eyes)
//   prim=<type>,x,y,z,rx,ry,rz,sx,sy,sz,r,g,b[,png]  (repeatable) a box / pillar / ball / picture board, no collider
//   fog=density,r,g,b                exp2 fog
//   sun_size=0                       the sky sun disc size (0 = hidden)
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using UnityEngine;
using UnityEngine.Rendering;

// The road picker: in generated_road, PageDown / "]" = next v6 road, PageUp / "[" = previous; the road's name on
// screen. The roads are in LIB (export_roads.py): <name>.loop.txt + <name>.style.txt; switching copies them over the
// simulator's road and look files and reloads the scene.
public class V6RoadPicker : MonoBehaviour
{
    public const string LIB = @"C:\DonkeySim\sim\v6_roads";
    public const string LOOP = @"C:\DonkeySim\sim\generated_road_loop.txt";
    string[] names = new string[0];
    int current = -1;
    string label = "";

    void Start()
    {
        try
        {
            List<string> list = new List<string>();
            foreach (string f in Directory.GetFiles(LIB, "*.loop.txt"))
                list.Add(Path.GetFileName(f).Replace(".loop.txt", ""));
            list.Sort(StringComparer.Ordinal);
            names = list.ToArray();
            string cur = File.Exists(Path.Combine(LIB, "current.txt")) ? File.ReadAllText(Path.Combine(LIB, "current.txt")).Trim() : "";
            current = Array.IndexOf(names, cur);
            label = (current >= 0 ? "road " + (current + 1) + "/" + names.Length + ": " + cur
                                  : "road: " + (cur == "" ? "(not from the library)" : cur))
                    + "    [PageDown / ] next    PageUp / [ previous]";
        }
        catch (Exception e) { Debug.LogError("V6RoadPicker: " + e); }
    }

    void Go(int step)
    {
        if (names.Length == 0) return;
        int i = ((current < 0 ? (step > 0 ? -1 : 0) : current) + step + names.Length) % names.Length;
        string n = names[i];
        File.Copy(Path.Combine(LIB, n + ".loop.txt"), LOOP, true);
        string st = Path.Combine(LIB, n + ".style.txt");
        if (File.Exists(st)) File.Copy(st, V6Style.STYLE, true);
        else if (File.Exists(V6Style.STYLE)) File.Delete(V6Style.STYLE);
        File.WriteAllText(Path.Combine(LIB, "current.txt"), n);
        UnityEngine.SceneManagement.SceneManager.LoadScene("generated_road");
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.PageDown) || Input.GetKeyDown(KeyCode.RightBracket)) Go(1);
        if (Input.GetKeyDown(KeyCode.PageUp) || Input.GetKeyDown(KeyCode.LeftBracket)) Go(-1);
    }

    void OnGUI()
    {
        GUI.Box(new Rect(Screen.width / 2 - 330, 4, 660, 26), label);
    }
}

public static class V6Style
{
    public const string STYLE = @"C:\DonkeySim\sim\generated_road_style.txt";

    static bool saved;
    static float roadWidth0;
    static Texture groundTex0;
    static Color groundColor0;
    static Vector2 groundScale0;
    static float sunIntensity0, shadow0;
    static Color sunColor0;
    static Quaternion sunRot0;
    static AmbientMode ambientMode0;
    static Color ambient0;
    static Color skyTint0;
    static float skyExposure0;
    static bool hasSkyTint, hasSkyExposure;

    static float F(string s) { return float.Parse(s.Trim(), CultureInfo.InvariantCulture); }

    static Color C(string s)
    {
        string[] p = s.Split(',');
        return new Color(F(p[0]), F(p[1]), F(p[2]), 1f);
    }

    static Texture2D LoadPng(string path)
    {
        Texture2D t = new Texture2D(2, 2, TextureFormat.RGBA32, true);
        ImageConversion.LoadImage(t, File.ReadAllBytes(path));
        t.wrapMode = TextureWrapMode.Repeat;
        t.filterMode = FilterMode.Trilinear;
        t.anisoLevel = 8;
        t.Apply(true);
        return t;
    }

    static Light Sun()
    {
        foreach (Light l in UnityEngine.Object.FindObjectsOfType<Light>())
            if (l.type == LightType.Directional) return l;
        return null;
    }

    static float groundGloss0 = -1f, groundMetal0 = -1f, groundRefl0 = -1f, groundSpec0 = -1f;   // -1: no such property

    static void SetGloss(Material m, float gloss, float metal, float refl, float spec)
    {
        if (gloss >= 0f && m.HasProperty("_Glossiness")) m.SetFloat("_Glossiness", gloss);
        if (metal >= 0f && m.HasProperty("_Metallic")) m.SetFloat("_Metallic", metal);
        if (refl >= 0f && m.HasProperty("_GlossyReflections"))
        {
            m.SetFloat("_GlossyReflections", refl);
            if (refl > 0f) m.DisableKeyword("_GLOSSYREFLECTIONS_OFF"); else m.EnableKeyword("_GLOSSYREFLECTIONS_OFF");
        }
        if (spec >= 0f && m.HasProperty("_SpecularHighlights"))
        {
            m.SetFloat("_SpecularHighlights", spec);
            if (spec > 0f) m.DisableKeyword("_SPECULARHIGHLIGHTS_OFF"); else m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
        }
    }

    static Renderer Ground()
    {
        GameObject g = GameObject.Find("ground");
        return g == null ? null : g.GetComponent<Renderer>();
    }

    // ------------------------------------------------------------------ props (trees, chairs, cones beside the road)
    // style line: prop=<folder>,x,z,rotation_deg,scale   (world units; folder: unity.obj + mats.txt, from
    // normalize_props.py). No collider: a prop can never stop the car. Placed off the road by make_styles.py.
    static readonly List<GameObject> spawned = new List<GameObject>();
    static readonly Dictionary<string, Mesh> meshes = new Dictionary<string, Mesh>();
    static readonly Dictionary<string, Material[]> mats = new Dictionary<string, Material[]>();
    static Shader cutShader;
    static bool cutIsStandard;

    static Mesh LoadObj(string path)
    {
        List<Vector3> V = new List<Vector3>(), VN = new List<Vector3>();
        List<Vector2> VT = new List<Vector2>();
        List<Vector3> outV = new List<Vector3>(), outN = new List<Vector3>();
        List<Vector2> outT = new List<Vector2>();
        List<List<int>> subs = new List<List<int>>();
        Dictionary<string, int> index = new Dictionary<string, int>();
        foreach (string raw in File.ReadAllLines(path))
        {
            string[] p = raw.Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (p.Length == 0) continue;
            if (p[0] == "v") V.Add(new Vector3(F(p[1]), F(p[2]), F(p[3])));
            else if (p[0] == "vt") VT.Add(new Vector2(F(p[1]), F(p[2])));
            else if (p[0] == "vn") VN.Add(new Vector3(F(p[1]), F(p[2]), F(p[3])));
            else if (p[0] == "g") subs.Add(new List<int>());
            else if (p[0] == "f")
            {
                if (subs.Count == 0) subs.Add(new List<int>());
                int[] ids = new int[p.Length - 1];
                for (int k = 1; k < p.Length; k++)
                {
                    int id;
                    if (!index.TryGetValue(p[k], out id))
                    {
                        string[] q = p[k].Split('/');
                        id = outV.Count;
                        outV.Add(V[int.Parse(q[0]) - 1]);
                        int it = q.Length > 1 && q[1] != "" ? int.Parse(q[1]) - 1 : -1;   // a reference to data
                        int iN = q.Length > 2 && q[2] != "" ? int.Parse(q[2]) - 1 : -1;   // the file lacks: none
                        outT.Add(it >= 0 && it < VT.Count ? VT[it] : Vector2.zero);
                        outN.Add(iN >= 0 && iN < VN.Count ? VN[iN] : Vector3.up);
                        index[p[k]] = id;
                    }
                    ids[k - 1] = id;
                }
                for (int k = 1; k + 1 < ids.Length; k++)          // fan: polygons -> triangles
                {
                    subs[subs.Count - 1].Add(ids[0]); subs[subs.Count - 1].Add(ids[k]); subs[subs.Count - 1].Add(ids[k + 1]);
                }
            }
        }
        Mesh m = new Mesh();
        m.indexFormat = outV.Count > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16;
        m.SetVertices(outV); m.SetNormals(outN); m.SetUVs(0, outT);
        m.subMeshCount = subs.Count;
        for (int s = 0; s < subs.Count; s++) m.SetTriangles(subs[s], s);
        m.RecalculateBounds();
        return m;
    }

    static Shader CutoutShader()
    {
        if (cutShader != null) return cutShader;
        foreach (string n in new string[] { "Legacy Shaders/Transparent/Cutout/Diffuse", "Unlit/Transparent Cutout",
                                            "Nature/Tree Soft Occlusion Leaves" })
        {
            Shader s = Shader.Find(n);
            if (s != null) { cutShader = s; Debug.Log("V6Style: cutout shader " + n); return s; }
        }
        cutShader = Shader.Find("Standard"); cutIsStandard = true;
        Debug.Log("V6Style: cutout shader Standard (_ALPHATEST_ON)");
        return cutShader;
    }

    static Material[] LoadMats(string folder)
    {
        List<Material> list = new List<Material>();
        foreach (string line in File.ReadAllLines(Path.Combine(folder, "mats.txt")))
        {
            string[] p = line.Split(',');
            if (p.Length < 5) continue;
            bool cut = p[1].Trim() == "1" || p[1].Trim() == "2";               // 2: unlit (the colour = the texture)
            Material m = new Material(cut ? CutoutShader() : Shader.Find("Standard"));
            if (p[0] != "-") m.mainTexture = LoadPng(p[0]);
            m.color = new Color(F(p[2]), F(p[3]), F(p[4]), 1f);
            if (cut)
            {
                if (m.HasProperty("_Cutoff")) m.SetFloat("_Cutoff", 0.5f);
                if (cutIsStandard)
                {
                    m.SetFloat("_Mode", 1f); m.EnableKeyword("_ALPHATEST_ON"); m.renderQueue = 2450;
                }
            }
            if (m.HasProperty("_Glossiness")) m.SetFloat("_Glossiness", 0.1f);
            list.Add(m);
        }
        return list.ToArray();
    }

    static void SpawnProp(string spec)
    {
        try
        {
            string[] p = spec.Split(',');
            string folder = p[0];
            Mesh mesh;
            if (!meshes.TryGetValue(folder, out mesh)) { mesh = LoadObj(Path.Combine(folder, "unity.obj")); meshes[folder] = mesh; }
            Material[] mm;
            if (!mats.TryGetValue(folder, out mm)) { mm = LoadMats(folder); mats[folder] = mm; }
            GameObject g = new GameObject("v6_prop");
            g.AddComponent<MeshFilter>().sharedMesh = mesh;
            MeshRenderer r = g.AddComponent<MeshRenderer>();
            r.sharedMaterials = mm;
            float s;
            if (p.Length >= 8)                                            // folder,x,y,z,rx,ry,rz,scale
            {
                g.transform.position = new Vector3(F(p[1]), F(p[2]), F(p[3]));
                g.transform.rotation = Quaternion.Euler(F(p[4]), F(p[5]), F(p[6]));
                s = F(p[7]);
            }
            else                                                          // folder,x,z,yaw,scale (on the ground)
            {
                g.transform.position = new Vector3(F(p[1]), 0f, F(p[2]));
                g.transform.rotation = Quaternion.Euler(0f, F(p[3]), 0f);
                s = F(p[4]);
            }
            g.transform.localScale = new Vector3(s, s, s);
            if (Path.GetFileName(folder.TrimEnd('\\', '/')).StartsWith("walls"))   // 2026-12-06 (user): the track-look
            {                                                             // fences / barriers are SOLID, as on the real
                MeshCollider mc = g.AddComponent<MeshCollider>();         // mini_monaco (static, non-convex); every
                mc.sharedMesh = mesh;                                     // other prop stays without a collider
            }
            spawned.Add(g);
        }
        catch (Exception e)
        {
            Debug.LogError("V6Style prop: " + e);
        }
    }

    // style line: prim=<cube|cylinder|sphere|capsule|quad>,x,y,z,rx,ry,rz,sx,sy,sz,r,g,b[,png]   (world units, degrees)
    // a Unity primitive (box, pillar, barrel, ball, billboard panel...), coloured or showing a picture; no collider
    static readonly Dictionary<string, Texture2D> pics = new Dictionary<string, Texture2D>();

    static void SpawnPrim(string spec)
    {
        try
        {
            string[] p = spec.Split(',');
            PrimitiveType t = (PrimitiveType)Enum.Parse(typeof(PrimitiveType), p[0], true);
            GameObject g = GameObject.CreatePrimitive(t);
            Collider c = g.GetComponent<Collider>();
            if (c != null) UnityEngine.Object.Destroy(c);
            g.name = "v6_prim";
            g.transform.position = new Vector3(F(p[1]), F(p[2]), F(p[3]));
            g.transform.rotation = Quaternion.Euler(F(p[4]), F(p[5]), F(p[6]));
            g.transform.localScale = new Vector3(F(p[7]), F(p[8]), F(p[9]));
            Material m = new Material(Shader.Find("Standard"));
            m.color = new Color(F(p[10]), F(p[11]), F(p[12]), 1f);
            if (p.Length > 13 && p[13].Trim() != "")
            {
                Texture2D tex;
                if (!pics.TryGetValue(p[13], out tex)) { tex = LoadPng(p[13]); pics[p[13]] = tex; }
                m.mainTexture = tex;
            }
            if (m.HasProperty("_Glossiness")) m.SetFloat("_Glossiness", 0.15f);
            g.GetComponent<Renderer>().sharedMaterial = m;
            if (t == PrimitiveType.Quad)                                  // a picture board: a back face too
            {
                GameObject b = GameObject.CreatePrimitive(PrimitiveType.Quad);
                Collider cb = b.GetComponent<Collider>();
                if (cb != null) UnityEngine.Object.Destroy(cb);
                b.transform.SetParent(g.transform, false);
                b.transform.localRotation = Quaternion.Euler(0f, 180f, 0f);
                b.GetComponent<Renderer>().sharedMaterial = m;
            }
            spawned.Add(g);
        }
        catch (Exception e)
        {
            Debug.LogError("V6Style prim: " + e);
        }
    }

    // the loop patch's start line (loop_patch.py, AddStartLine: cubes across the road at the first path point, centred
    // LINE_X = -1.85 units to the side of it) is as wide as a 1.0 m road; on a wider road its blocks are spread out and
    // stretched across by the same factor
    const float LINE_X = -1.85f;

    static void WidenStartLine(float f)
    {
        if (Mathf.Abs(f - 1f) < 1e-3f) return;
        Type pmType = Type.GetType("PathManager, Assembly-CSharp");
        UnityEngine.Object pm = pmType == null ? null : UnityEngine.Object.FindObjectOfType(pmType);
        if (pm == null) return;
        object carPath = pmType.GetField("carPath").GetValue(pm);
        System.Collections.IList nodes = (System.Collections.IList)carPath.GetType().GetField("nodes").GetValue(carPath);
        if (nodes == null || nodes.Count == 0) return;
        object n0 = nodes[0];
        Vector3 p0 = (Vector3)n0.GetType().GetField("pos").GetValue(n0);
        Quaternion r0 = (Quaternion)n0.GetType().GetField("rotation").GetValue(n0);
        Vector3 right = r0 * Vector3.right, fwd = r0 * Vector3.forward;
        int moved = 0;
        foreach (Transform t in UnityEngine.Object.FindObjectsOfType<Transform>())
        {
            if (t.parent != null || t.name != "Cube") continue;
            Vector3 d = t.position - p0;
            if (Mathf.Abs(d.y) > 1f || new Vector2(d.x, d.z).magnitude > 9f) continue;
            float lx = Vector3.Dot(d, right), lz = Vector3.Dot(d, fwd);
            float nx = LINE_X + (lx - LINE_X) * f;
            t.position = p0 + right * nx + fwd * lz + Vector3.up * d.y;
            Vector3 s = t.localScale;
            t.localScale = new Vector3(s.x * f, s.y, s.z);
            moved++;
        }
        Debug.Log("V6Style: start line widened x" + f + " (" + moved + " blocks)");
    }

    static bool fog0;
    static Color fogColor0;
    static float fogDensity0;
    static FogMode fogMode0;
    static float sunSize0;
    static bool hasSunSize;

    public static void Apply(MonoBehaviour roadBuilder)
    {
        try
        {
            if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().name != "generated_road") return;
            if (Directory.Exists(V6RoadPicker.LIB) && GameObject.Find("v6_road_picker") == null)
                new GameObject("v6_road_picker").AddComponent<V6RoadPicker>();
            Type rbType = roadBuilder.GetType();
            FieldInfo fWidth = rbType.GetField("roadWidth");
            FieldInfo fTex = rbType.GetField("customRoadTexure", BindingFlags.NonPublic | BindingFlags.Instance);
            Renderer ground = Ground();
            Light sun = Sun();
            Material sky = RenderSettings.skybox;
            if (!saved)
            {
                roadWidth0 = (float)fWidth.GetValue(roadBuilder);
                if (ground != null)
                {
                    groundTex0 = ground.material.mainTexture;
                    groundColor0 = ground.material.color;
                    groundScale0 = ground.material.mainTextureScale;
                    Material gm = ground.material;
                    if (gm.HasProperty("_Glossiness")) groundGloss0 = gm.GetFloat("_Glossiness");
                    if (gm.HasProperty("_Metallic")) groundMetal0 = gm.GetFloat("_Metallic");
                    if (gm.HasProperty("_GlossyReflections")) groundRefl0 = gm.GetFloat("_GlossyReflections");
                    if (gm.HasProperty("_SpecularHighlights")) groundSpec0 = gm.GetFloat("_SpecularHighlights");
                    Debug.Log("V6Style: ground shader " + gm.shader.name + ", glossiness " + groundGloss0 + ", metallic "
                              + groundMetal0 + ", reflections " + groundRefl0 + ", highlights " + groundSpec0);
                }
                if (sun != null)
                {
                    sunIntensity0 = sun.intensity; sunColor0 = sun.color; sunRot0 = sun.transform.rotation;
                    shadow0 = sun.shadowStrength;
                }
                ambientMode0 = RenderSettings.ambientMode; ambient0 = RenderSettings.ambientLight;
                fog0 = RenderSettings.fog; fogColor0 = RenderSettings.fogColor; fogDensity0 = RenderSettings.fogDensity;
                fogMode0 = RenderSettings.fogMode;
                if (sky != null && sky.HasProperty("_SunSize")) { hasSunSize = true; sunSize0 = sky.GetFloat("_SunSize"); }
                if (sky != null)
                {
                    hasSkyTint = sky.HasProperty("_SkyTint");
                    hasSkyExposure = sky.HasProperty("_Exposure");
                    if (hasSkyTint) skyTint0 = sky.GetColor("_SkyTint");
                    if (hasSkyExposure) skyExposure0 = sky.GetFloat("_Exposure");
                }
                saved = true;
            }
            // restore the scene's own look (and remove the last road's props)
            foreach (GameObject g in spawned) if (g != null) UnityEngine.Object.Destroy(g);
            spawned.Clear();
            fWidth.SetValue(roadBuilder, roadWidth0);
            fTex.SetValue(roadBuilder, null);
            if (ground != null)
            {
                ground.material.mainTexture = groundTex0;
                ground.material.color = groundColor0;
                ground.material.mainTextureScale = groundScale0;
                SetGloss(ground.material, groundGloss0, groundMetal0, groundRefl0, groundSpec0);
            }
            if (sun != null)
            {
                sun.intensity = sunIntensity0; sun.color = sunColor0; sun.transform.rotation = sunRot0;
                sun.shadowStrength = shadow0;
            }
            RenderSettings.ambientMode = ambientMode0; RenderSettings.ambientLight = ambient0;
            RenderSettings.fog = fog0; RenderSettings.fogColor = fogColor0; RenderSettings.fogDensity = fogDensity0;
            RenderSettings.fogMode = fogMode0;
            if (sky != null && hasSunSize) sky.SetFloat("_SunSize", sunSize0);
            if (sky != null && hasSkyTint) sky.SetColor("_SkyTint", skyTint0);
            if (sky != null && hasSkyExposure) sky.SetFloat("_Exposure", skyExposure0);
            if (!File.Exists(STYLE)) return;
            // apply the style file
            Dictionary<string, string> kv = new Dictionary<string, string>();
            foreach (string line in File.ReadAllLines(STYLE))
            {
                int i = line.IndexOf('=');
                if (i > 0) kv[line.Substring(0, i).Trim()] = line.Substring(i + 1).Trim();
            }
            string v;
            if (kv.TryGetValue("road_texture", out v)) fTex.SetValue(roadBuilder, LoadPng(v));
            if (kv.TryGetValue("road_width", out v))
            {
                fWidth.SetValue(roadBuilder, F(v));
                WidenStartLine(F(v) / roadWidth0);
            }
            if (ground != null)
            {
                if (kv.TryGetValue("ground_texture", out v)) ground.material.mainTexture = LoadPng(v);
                if (kv.TryGetValue("ground_tiling", out v)) ground.material.mainTextureScale = new Vector2(F(v), F(v));
                if (kv.TryGetValue("ground_tint", out v)) ground.material.color = C(v);
                if (kv.TryGetValue("ground_gloss", out v))                // ground_gloss=g: smoothness g, not metallic;
                {                                                         // 0 = no sky reflection, no highlights
                    float g = F(v);
                    SetGloss(ground.material, g, 0f, g > 0f ? 1f : 0f, g > 0f ? 1f : 0f);
                }
            }
            if (sun != null)
            {
                if (kv.TryGetValue("sun_intensity", out v)) sun.intensity = F(v);
                if (kv.TryGetValue("sun_color", out v)) sun.color = C(v);
                if (kv.TryGetValue("sun_rotation", out v))
                {
                    string[] p = v.Split(',');
                    sun.transform.rotation = Quaternion.Euler(F(p[0]), F(p[1]), 0f);
                }
                if (kv.TryGetValue("shadow_strength", out v)) sun.shadowStrength = F(v);
            }
            if (kv.TryGetValue("ambient", out v))
            {
                RenderSettings.ambientMode = AmbientMode.Flat;
                RenderSettings.ambientLight = C(v);
            }
            if (sky != null && hasSkyTint && kv.TryGetValue("sky_tint", out v)) sky.SetColor("_SkyTint", C(v));
            if (sky != null && hasSkyExposure && kv.TryGetValue("sky_exposure", out v)) sky.SetFloat("_Exposure", F(v));
            if (kv.TryGetValue("fog", out v))                             // fog=density,r,g,b (exp2, per world unit)
            {
                string[] p = v.Split(',');
                RenderSettings.fog = true; RenderSettings.fogMode = FogMode.ExponentialSquared;
                RenderSettings.fogDensity = F(p[0]); RenderSettings.fogColor = new Color(F(p[1]), F(p[2]), F(p[3]), 1f);
            }
            if (sky != null && hasSunSize && kv.TryGetValue("sun_size", out v)) sky.SetFloat("_SunSize", F(v));
            DynamicGI.UpdateEnvironment();
            int nProps = 0;
            foreach (string line in File.ReadAllLines(STYLE))
            {
                if (line.StartsWith("prop=")) { SpawnProp(line.Substring(5)); nProps++; }
                if (line.StartsWith("prim=")) { SpawnPrim(line.Substring(5)); nProps++; }
            }
            Debug.Log("V6Style: applied " + kv.Count + " settings and " + nProps + " props from " + STYLE);
        }
        catch (Exception e)
        {
            Debug.LogError("V6Style: " + e);
        }
    }
}
