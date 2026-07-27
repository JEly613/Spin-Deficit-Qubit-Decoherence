"""
Step 2 of Direction-3 preliminary run:
  hyperfine couplings (SlaKoNet, step 1) + nuclear spin bath -> CCE -> Hahn-echo T2.

Runs, for each system:
  (a) baseline: point-dipole hyperfine only (standard PyCCE treatment)
  (b) +contact: SlaKoNet Fermi-contact A_iso added to nuclei near the defect

Systems:
  NV- in diamond      (S=1, 13C bath at 1.1%)
  V_Si in 3C-SiC      (treated as effective S=1/2 for this preliminary run;
                       29Si 4.7% + 13C 1.1% bath)
"""
import json, sys, time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from ase.build import bulk
import pycce as pc

SEED = 42
B_FIELD = np.array([0.0, 0.0, 500.0])   # Gauss, along z
CELL_SIZE = 100                          # supercell extent (Angstrom) for bath generation
R_BATH = 40.0                            # bath cutoff radius (Angstrom)
R_DIPOLE = 6.0                           # pair-cluster cutoff (Angstrom)
ORDER = 2                                # CCE order (pairs)


def shell_A(step1_entry, elem, rmin, rmax, vac_pos=(0.0, 0.0, 0.0), cell=None):
    """Mean SlaKoNet contact A_iso (MHz) over atoms of `elem` in a distance shell
    around the vacancy, using minimum-image distances if cell is given."""
    vac = np.asarray(vac_pos, float)
    vals = []
    for h in step1_entry["hyperfine"]:
        if h["elem"] != elem:
            continue
        d = np.asarray(h["pos"], float) - vac
        if cell is not None:
            frac = np.linalg.solve(np.asarray(cell).T, d)
            frac -= np.round(frac)
            d = np.asarray(cell).T @ frac
        r = np.linalg.norm(d)
        if rmin < r < rmax:
            vals.append(h["A_iso_MHz"])
    return float(np.mean(vals)) if vals else 0.0


def t2_from_coherence(t, L):
    """First 1/e crossing, linearly interpolated. t in ms."""
    L = np.abs(L)
    below = np.where(L <= 1 / np.e)[0]
    if len(below) == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return t[0]
    f = (1 / np.e - L[i - 1]) / (L[i] - L[i - 1])
    return t[i - 1] + f * (t[i] - t[i - 1])


def inject_contact(sim, contact_shells, center):
    """Add SlaKoNet Fermi-contact A_iso (MHz) to the diagonal of the hyperfine
    tensors of bath nuclei, matched by (element, distance-from-defect) shells."""
    bath = sim.bath
    n_mod = 0
    r = np.linalg.norm(bath.xyz - center, axis=1)
    for (elem_iso, rmin, rmax, A_iso_MHz) in contact_shells:
        mask = (r >= rmin) & (r < rmax) & (np.char.find(bath.N.astype(str), elem_iso) >= 0)
        idx = np.where(mask)[0]
        for i in idx:
            A = bath.A[i].copy()
            for d in range(3):
                A[d, d] += A_iso_MHz * 1e3   # MHz -> kHz (PyCCE units)
            bath.A[i] = A
        n_mod += len(idx)
    return n_mod


def run_nv(step1, ts):
    print("\n=== NV- in diamond ===", flush=True)
    diamond = bulk("C", "diamond", a=3.567, cubic=True)
    cell = pc.bath.BathCell.from_ase(diamond)
    cell.add_isotopes(("13C", 0.011))
    cell.zdir = [1, 1, 1]                      # NV axis along z
    # vacancy at fractional (0,0,0); N substitution at (1/4,1/4,1/4)
    atoms = cell.gen_supercell(CELL_SIZE, seed=SEED,
                               remove=[("C", [0.0, 0.0, 0.0]),
                                       ("C", [0.25, 0.25, 0.25])])
    center = np.zeros(3)

    # SlaKoNet contact coupling for the NN carbon shell (vacancy at origin,
    # NN at 1.54 A; supercell was 3x3x3 cubic diamond, a=3.567)
    sc_cell = np.eye(3) * (3 * 3.567)
    A_nn = shell_A(step1["NV"], "C", 1.2, 1.9, cell=sc_cell)
    contact_shells = [("13C", 1.2, 1.9, A_nn)]

    # deliberate strongly-coupled 13C on one NN site of the vacancy
    atoms_nn = cell.gen_supercell(CELL_SIZE, seed=SEED,
                                  remove=[("C", [0.0, 0.0, 0.0]),
                                          ("C", [0.25, 0.25, 0.25])],
                                  add=[("13C", [0.25, -0.25, -0.25])])

    scenarios = (("typical_point_dipole", atoms, False),
                 ("nn13C_point_dipole", atoms_nn, False),
                 ("nn13C_with_contact", atoms_nn, True))
    results = {"A_nn_MHz": A_nn}
    for tag, bath_atoms, use_contact in scenarios:
        sim = pc.Simulator(
            spin=1, position=center,
            alpha=np.array([0, 0, 1.0]), beta=np.array([0, 1.0, 0]),  # ms=-1 <-> ms=0
            D=2.87e6,                       # kHz (2.87 GHz zero-field splitting)
            magnetic_field=B_FIELD, bath=bath_atoms,
            r_bath=R_BATH, r_dipole=R_DIPOLE, order=ORDER, pulses=1,
        )
        if use_contact:
            nmod = inject_contact(sim, contact_shells, center)
            print(f"  [{tag}] contact term injected on {nmod} nuclei "
                  f"(A_iso={A_nn:.1f} MHz on NN 13C)", flush=True)
        t0 = time.time()
        L = sim.compute(ts, method="cce", quantity="coherence")
        T2 = t2_from_coherence(ts, np.real(L))
        n_bath = len(sim.bath)
        print(f"  [{tag}] n_bath_spins={n_bath}  T2={T2*1e3:.0f} us  "
              f"({time.time()-t0:.1f}s)", flush=True)
        results[tag] = dict(T2_ms=float(T2), coherence=np.real(L).tolist(),
                            n_bath=int(n_bath))
    results["timespace_ms"] = ts.tolist()
    return results


def run_vsi(step1, ts):
    print("\n=== V_Si in 3C-SiC (effective S=1/2) ===", flush=True)
    sic = bulk("SiC", "zincblende", a=4.3596, cubic=True)
    cell = pc.bath.BathCell.from_ase(sic)
    cell.add_isotopes(("29Si", 0.047), ("13C", 0.011))
    # remove one Si -> vacancy at its site. In ASE zincblende 'SiC', Si is at (0,0,0).
    atoms = cell.gen_supercell(CELL_SIZE, seed=SEED, remove=[("Si", [0.0, 0.0, 0.0])])
    center = np.zeros(3)

    # NN carbon shell around the Si vacancy (~1.89 A); supercell 3x3x3 cubic SiC
    sc_cell = np.eye(3) * (3 * 4.3596)
    A_nn = shell_A(step1["VSi"], "C", 1.5, 2.2, cell=sc_cell)
    contact_shells = [("13C", 1.5, 2.2, A_nn)]

    atoms_nn = cell.gen_supercell(CELL_SIZE, seed=SEED,
                                  remove=[("Si", [0.0, 0.0, 0.0])],
                                  add=[("13C", [0.25, 0.25, 0.25])])

    scenarios = (("typical_point_dipole", atoms, False),
                 ("nn13C_point_dipole", atoms_nn, False),
                 ("nn13C_with_contact", atoms_nn, True))
    results = {"A_nn_MHz": A_nn}
    for tag, bath_atoms, use_contact in scenarios:
        sim = pc.Simulator(
            spin=0.5, position=center,
            magnetic_field=B_FIELD, bath=bath_atoms,
            r_bath=R_BATH, r_dipole=R_DIPOLE, order=ORDER, pulses=1,
        )
        if use_contact:
            nmod = inject_contact(sim, contact_shells, center)
            print(f"  [{tag}] contact term injected on {nmod} nuclei "
                  f"(A_iso={A_nn:.1f} MHz on NN 13C)", flush=True)
        t0 = time.time()
        L = sim.compute(ts, method="cce", quantity="coherence")
        T2 = t2_from_coherence(ts, np.real(L))
        print(f"  [{tag}] n_bath_spins={len(sim.bath)}  T2={T2*1e3:.0f} us  "
              f"({time.time()-t0:.1f}s)", flush=True)
        results[tag] = dict(T2_ms=float(T2), coherence=np.real(L).tolist(),
                            n_bath=int(len(sim.bath)))
    results["timespace_ms"] = ts.tolist()
    return results


def main():
    with open(sys.argv[1]) as f:
        step1 = json.load(f)

    ts_nv = np.linspace(0.001, 3.0, 121)    # ms
    ts_sic = np.linspace(0.001, 6.0, 121)   # ms

    out = {"NV_diamond": run_nv(step1, ts_nv),
           "VSi_3C-SiC": run_vsi(step1, ts_sic)}

    with open(sys.argv[2] if len(sys.argv) > 2 else "step2_results.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nWrote step2 results")


if __name__ == "__main__":
    main()
