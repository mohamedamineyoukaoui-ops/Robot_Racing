# Closed generated_road (simulator patch)

Makes the simulator's `generated_road` scene a fixed, closed track for tests on a never-seen road
([docs/01_simulator.md](../../../docs/01_simulateur_et_circuits.md)). Windows build v25.10.06 only.

1. Install `pythonnet` and unpack the [Mono.Cecil](https://www.nuget.org/packages/Mono.Cecil) NuGet package into
   `pkg/` here (so `pkg/lib/netstandard2.0/Mono.Cecil.dll` exists).
2. Set `DONKEY_SIM_ROOT` to the folder holding `DonkeySimWin/`. Copy the original
   `DonkeySimWin/donkey_sim_Data/Managed/Assembly-CSharp.dll` to `<DONKEY_SIM_ROOT>/backup_original_dll/` (the undo).
3. `py -3.13 tools/sim_loop_patch/make_loop_road.py --install`: makes the road (seed 1, 250 m), its
   `simdata/nodes_*.npz` and geometry entry, and the points file the patched simulator reads.
4. `py -3.13 tools/sim_loop_patch/loop_patch.py`: writes the patched DLL to `<DONKEY_SIM_ROOT>/patched_dll/`.
   With the simulator **closed**, copy it over `Managed/Assembly-CSharp.dll`.

Without the points file the patched simulator behaves exactly as the original. Undo = copy the backup DLL back.
