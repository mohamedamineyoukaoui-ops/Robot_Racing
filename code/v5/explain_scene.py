"""Study 3: which part of the SCENE moves v5.1's speed reading, road reading and commands?
On each road the 6 % expert drives (so the car passes the same poses whatever the look), once per variant of the road's
style file with ONE thing changed; v5.1 is then run offline on the saved pictures and compared, at the same place on
the road, with the unchanged road. "repeat" is the unchanged road driven twice: the noise floor every change must beat.
    base, repeat    unchanged
    walls_near      a low wall added on both sides, 1.3 m from the middle of the road
    no_near         every object within 3 m of the road's middle removed
    no_far          every object farther than 3 m removed (indoors: that includes the hall walls)
    no_objects      all objects removed
    ground_rrl      the ground becomes roboracingleague_1's floor
    ground_plain    the ground becomes generated_road's own sand, untinted
    daylight        the light becomes plain daylight (drive_v6.DAYLIGHT, as the test tracks)
    horizon_gloss   the ground mirrors the sky again (the pale horizon band of generation 3)
Limit: a variant identical to the road as it is (e.g. no walls to remove) shows only noise; the report lists how many
style lines each variant changed (scene/styles).
NEEDS the simulator for the drives. Finished drives are skipped when run again.
    py -3.13 v5/explain_scene.py [--roads gtrack,mix13] [--variants base,walls_near] [--port 9091]
    py -3.13 v5/explain_scene.py --report          (only the analysis, from the saved drives)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import explain_common as E

sys.path.insert(3, os.path.join(E.CM, "v6", "sim_style"))
DIR = os.path.join(E.RUNS, "scene")
STYLES = os.path.join(DIR, "styles")
ROADS = ["gtrack", "mix13", "mix1", "mix3", "monaco"]                     # the 5 roads of studies 17.4c / 17.4d
VARIANTS = ["base", "repeat", "walls_near", "no_near", "no_far", "no_objects", "ground_rrl", "ground_plain",
            "daylight", "horizon_gloss"]
NEAR_M = 3.0


def object_distance(line, centre):
    """metres from a prop= / prim= style line's footprint to the road's middle line (world units / 8 = m)"""
    p = line.split("=", 1)[1].split(",")
    if line.startswith("prim="):                                          # kind,x,y,z,rx,ry,rz,sx,sy,sz,...
        half = float(p[7]) if p[0] == "quad" else max(float(p[7]), float(p[9]))
        x, z, r = float(p[1]), float(p[3]), half / 2
    elif len(p) >= 8:                                                     # eye props: path,x,y,z,pitch,yaw,roll,size
        x, z, r = float(p[1]), float(p[3]), float(p[7]) / 2
    else:                                                                 # trees, chairs, cones: path,x,z,yaw,scale
        x, z, r = float(p[1]), float(p[2]), 0.0
    return float(np.hypot(*(centre - np.array([x, z]) / 8).T).min() - r / 8)


def walls(road):
    """low wall panels along both sides, 1.3 m from the middle; skipped where another part of the road is nearer"""
    import make_looks as L
    c = L.MS.centre_line(f"loop_v6_{road}")
    closed = np.vstack([c, c[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    at = lambda a: np.array([np.interp(a % s[-1], s, closed[:, j]) for j in (0, 1)])     # noqa: E731
    out, step = [], 0.6
    for side in (-1, 1):
        for a in np.arange(0, s[-1], step):
            q = at(a)
            t = at(a + 0.1) - at(a - 0.1)
            left = np.array([-t[1], t[0]]) / np.hypot(*t)
            p = q + side * 1.3 * left
            if np.hypot(*(c - p).T).min() < 1.15:
                continue
            out.append(L.prim("quad", p[0], 0.2, p[1], (0, L.facing(c, p), 0), (step * 1.05, 0.4, 1), (1, 1, 1),
                              L.P("wall1.png")))
    return out


def variant(road, name):
    import loops
    import make_looks as L
    from drive_v6 import DAYLIGHT
    with open(os.path.join(loops.LOOPS, f"loop_v6_{road}.style.txt")) as f:
        own = f.read().splitlines()
    c = L.MS.centre_line(f"loop_v6_{road}")
    obj = lambda ln: ln.startswith(("prop=", "prim="))                    # noqa: E731
    ground = ("ground_texture=", "ground_tiling=", "ground_tint=")
    if name in ("base", "repeat"):
        return own
    if name == "walls_near":
        return own + walls(road)
    if name == "no_objects":
        return [ln for ln in own if not obj(ln)]
    if name in ("no_near", "no_far"):
        drop_near = name == "no_near"
        return [ln for ln in own if not obj(ln) or (object_distance(ln, c) < NEAR_M) != drop_near]
    if name == "ground_rrl":
        with open(os.path.join(loops.LOOPS, "loop_v6_rrl.style.txt")) as f:
            rrl = f.read().splitlines()
        return [ln for ln in own if not ln.startswith(ground)] + [ln for ln in rrl if ln.startswith(ground)]
    if name == "ground_plain":
        tiling = [ln for ln in own if ln.startswith("ground_tiling=")]
        return [ln for ln in own if not ln.startswith(ground)] + tiling + ["ground_tint=1,1,1"]
    if name == "daylight":
        light = ("sun_intensity=", "sun_color=", "shadow_strength=", "sky_exposure=", "ambient=", "fog=", "sky_tint=")
        return [ln for ln in own if not ln.startswith(light)] + DAYLIGHT
    if name == "horizon_gloss":
        return [ln for ln in own if not ln.startswith("ground_gloss=")] + ["ground_gloss=0.5"]
    raise SystemExit(f"unknown variant {name}")


def changed_lines(road, name):
    """how many style lines the variant adds or removes, from the files that were driven"""
    def read(v):
        p = os.path.join(STYLES, f"{road}__{v}.style.txt")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return set(f.read().splitlines())
    a, b = read("base"), read(name)
    return None if a is None or b is None else len(a ^ b)


def report():
    m = E.Model()
    runs = {}
    for p in E.run_paths(DIR):
        r = E.load_run(p)
        idx = np.flatnonzero(E.on_road(r) & (np.arange(len(r["t"])) >= 15))
        o = m.run_outputs(r, idx)
        d = {k: v[idx] for k, v in r["d"].items()}
        err = dict(speed=o["speed"] - d["speed"], position=o["position"] - 100 * d["n"] / r["hw"],
                   heading=np.degrees(o["xi"] - d["xi"]), steer=o["steer"] - d["ref_steer"],
                   pedal=o["pedal"] - d["ref_pedal"])
        runs[(r["road"], r["tag"])] = (d["s_abs"], err, r["length"])
        print("scored", r["road"], r["tag"], len(idx), flush=True)
    keys = ["speed", "position", "heading", "steer", "pedal"]
    rows = []
    for (road, tag), (s, err, length) in runs.items():
        if tag == "base" or (road, "base") not in runs:
            continue
        sb, eb, _ = runs[(road, "base")]
        grid = np.arange(0, length, 0.2)

        def at(s_, v):                                                    # value at each place of the grid, NaN = gap
            o = np.argsort(s_)
            out = np.interp(grid, s_[o], v[o], period=length)
            gap = np.array([np.min(np.abs((s_ - g + length / 2) % length - length / 2)) for g in grid])
            out[gap > 0.4] = np.nan
            return out
        row = dict(road=road, variant=tag, style_lines_changed=changed_lines(road, tag))
        for k in keys:
            a, b = at(s, err[k]), at(sb, eb[k])
            both = np.isfinite(a) & np.isfinite(b)
            row[f"{k}_shift"] = float(np.mean(a[both] - b[both]))                 # signed: which way it moved
            row[f"{k}_change"] = float(np.mean(np.abs(a[both] - b[both])))        # how much, either way
            row[f"{k}_error_change"] = float(np.mean(np.abs(a[both]) - np.abs(b[both])))
        rows.append(row)
    if not rows:
        raise SystemExit("need a base drive and at least one variant per road")
    df = pd.DataFrame(rows)
    E.save_table(df, "scene_by_road.csv")
    g = df.drop(columns="road").groupby("variant").mean()
    g = g.reindex([v for v in VARIANTS if v in g.index])
    E.save_table(g.reset_index(), "scene_summary.csv")
    print("\nstyle lines changed, per road:\n",
          df.pivot(index="variant", columns="road", values="style_lines_changed").to_string())
    print("\nmean |change| against the unchanged road at the same place (compare with 'repeat' = noise):\n",
          g[[f"{k}_change" for k in keys]].round(3).to_string())
    print("\nchange of the error against the truth / the expert (negative = the change HELPS):\n",
          g[[f"{k}_error_change" for k in keys]].round(3).to_string())
    print("\nsigned shift of the speed reading (m/s):", g.speed_shift.round(2).to_dict())
    import matplotlib.pyplot as plt
    unit = dict(speed="m/s", position="% of half-width", heading="deg", steer="steering units", pedal="pedal units")
    fig, ax = plt.subplots(1, len(keys), figsize=(15, 4), dpi=130, sharey=True)
    y = np.arange(len(g))
    for a, k in zip(ax, keys):
        a.barh(y, g[f"{k}_change"], color=["#aaaaaa" if v == "repeat" else "#2a6fb0" for v in g.index])
        a.set_title(f"{k} ({unit[k]})", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_yticks(y, g.index)
    ax[0].invert_yaxis()
    fig.suptitle("How much one scene change moves v5.1's outputs (grey: the same road twice)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_scene.png"))
    print("figure:", os.path.join(E.IMG, "v51_scene.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roads", default=",".join(ROADS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    os.makedirs(STYLES, exist_ok=True)
    if not args.report:
        todo = [(r, v) for r in args.roads.split(",") for v in args.variants.split(",")
                if not os.path.exists(os.path.join(DIR, f"{r}__{v}.json"))]
        for k, (road, v) in enumerate(todo):
            sf = os.path.join(STYLES, f"{road}__{v}.style.txt")
            with open(sf, "w", newline="\n") as f:
                f.write("\n".join(variant(road, v)) + "\n")
            rel = os.path.relpath(os.path.join(DIR, f"{road}__{v}.npz"), E.CM)
            s = E.drive(road, rel, args.port, swap="both", look_file=sf)["runs"][0]
            print(f"[{k + 1}/{len(todo)}] {road:10s} {v:14s} {s['result']}, laps {s['laps_completed']}", flush=True)
    report()


if __name__ == "__main__":
    main()
