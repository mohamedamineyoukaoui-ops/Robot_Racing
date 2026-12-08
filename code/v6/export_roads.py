"""The v6 roads as a library the simulator's road picker reads (V6Style.cs, V6RoadPicker): sim/v6_roads/
    <name>.loop.txt    the road's points (simdata/loops/<name>.txt)
    <name>.style.txt   its look (simdata/loops/<name>.style.txt; textures stay in sim/v6_textures/)
In the simulator: menu -> generated_road, then PageDown / "]" next road, PageUp / "[" previous.

    py -3.13 project/v6/export_roads.py          (re-run after new roads or looks)
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(HERE))
LOOPS = os.path.join(DRIVER, "simdata", "loops")
LIB = r"C:\DonkeySim\sim\v6_roads"


def main():
    os.makedirs(LIB, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(LOOPS)
                   if f.startswith("loop_v6_") and f.endswith(".txt") and not f.endswith(".style.txt"))
    for f in os.listdir(LIB):                                            # roads removed since: out of the library
        if f.endswith((".loop.txt", ".style.txt")) and f.split(".")[0] not in names:
            os.remove(os.path.join(LIB, f))
    for n in names:
        shutil.copyfile(os.path.join(LOOPS, f"{n}.txt"), os.path.join(LIB, f"{n}.loop.txt"))
        st = os.path.join(LOOPS, f"{n}.style.txt")
        if os.path.exists(st):
            shutil.copyfile(st, os.path.join(LIB, f"{n}.style.txt"))
    print(f"{len(names)} roads in {LIB}")


if __name__ == "__main__":
    main()
