"""
Step 1 of Direction-3 preliminary run:
  Atomic configuration -> SlaKoNet (H, S at Gamma) -> defect in-gap states
  -> Mulliken s-populations -> Fermi-contact hyperfine couplings A_iso.

Systems:
  A) NV center in diamond    (3x3x3 conventional cell, 216 sites: 214 C + 1 N + 1 vacancy)
  B) Si vacancy in 3C-SiC    (3x3x3 conventional cell, 216 sites: 107 Si + 108 C)
  plus pristine reference cells for band-edge alignment.
"""
import json, time, sys
import numpy as np
import torch
from ase.build import bulk

from slakonet.optim import default_model
from slakonet.atoms import Geometry
from slakonet.main import SimpleDftb

H2E = 27.211
OUT = {}

# Morton & Preston-type atomic hyperfine parameters (MHz for 100% s spin density)
A0_ISO = {"C": 3777.0, "N": 1811.0, "Si": -4594.0}   # 13C, 14N, 29Si valence s
B0_DIP = {"C": 107.4, "N": 55.5, "Si": -122.9}       # valence p, anisotropic

# Gamma-only: a "line" from Gamma to Gamma with 2 points (N=1 hits a /(N-1) division
# by zero inside slakonet's kline interpolation, giving NaN k-points).
GAMMA = torch.tensor([[0.0, 0, 0, 0, 0, 0, 2]], dtype=torch.get_default_dtype())


def build_structures():
    a_dia = 3.567
    dia = bulk("C", "diamond", a=a_dia, cubic=True).repeat((3, 3, 3))

    nv = dia.copy()
    # vacancy at site 0; nitrogen at one of its nearest neighbors
    d = nv.get_distances(0, range(len(nv)), mic=True)
    nn = np.argsort(d)[1:5]  # 4 nearest neighbors
    nsite = int(nn[0])
    syms = np.array(nv.get_chemical_symbols())
    syms[nsite] = "N"
    nv.set_chemical_symbols(list(syms))
    del nv[0]

    a_sic = 4.3596
    sic = bulk("SiC", "zincblende", a=a_sic, cubic=True).repeat((3, 3, 3))
    vsi = sic.copy()
    si_idx = [i for i, s in enumerate(vsi.get_chemical_symbols()) if s == "Si"][0]
    del vsi[si_idx]

    return {"diamond_pristine": dia, "NV_diamond": nv,
            "sic_pristine": sic, "VSi_3C-SiC": vsi}


def run_system(name, atoms, model):
    t0 = time.time()
    geometry = Geometry.from_ase_atoms([atoms])
    calc = SimpleDftb(
        geometry, model=model, klines=GAMMA,
        with_eigenvectors=False,      # we diagonalize ourselves from H, S
        compute_forces=False, include_dos_data=False,
        repulsive=False, device="cpu",
    )
    res = calc.calculate()
    H = res["hamiltonian"].detach().to(torch.complex128)
    S = res["overlap"].detach().to(torch.complex128)
    # hs_matrix returns [batch, Norb, Norb, nk]; take batch 0, first (Gamma) k-point
    if H.dim() == 4:
        H, S = H[0], S[0]
    if H.dim() == 3 and H.shape[0] == H.shape[1]:
        H, S = H[..., 0], S[..., 0]
    assert H.dim() == 2 and H.shape[0] == H.shape[1], H.shape
    basis = res["basis"]
    on_atoms = basis.on_atoms  # orbital -> atom index
    if on_atoms.dim() > 1:
        on_atoms = on_atoms[0]
    on_atoms = on_atoms.cpu().numpy()

    # angular momentum per orbital, reconstructed from shell_dict
    shell_dict = calc.shell_dict
    Z = atoms.get_atomic_numbers()
    l_per_orb = []
    for zi in Z:
        for l in shell_dict[int(zi)]:
            l_per_orb += [l] * (2 * l + 1)
    l_per_orb = np.array(l_per_orb)
    assert len(l_per_orb) == H.shape[-1], (len(l_per_orb), H.shape)

    # generalized eigenproblem in float64
    from scipy.linalg import eigh
    Hn, Sn = H.cpu().numpy(), S.cpu().numpy()
    Hn = 0.5 * (Hn + Hn.conj().T)
    Sn = 0.5 * (Sn + Sn.conj().T)
    eps, C = eigh(Hn, Sn)          # columns C[:, i]; normalization C^dag S C = 1
    eps_eV = eps * H2E

    nelec = float(np.array(calc.nelectron.detach().cpu()).flatten()[0])
    nocc = int(round(nelec / 2))
    ef = res["fermi_energy"].detach().cpu().numpy().flatten()[0] * (
        1.0 if abs(res["fermi_energy"].max()) > 1 else H2E)  # heuristic unit guard

    # Mulliken populations per state: q_mu = Re[c_mu^* (S c)_mu]
    SC = Sn @ C
    q_orb = np.real(np.conj(C) * SC)          # [Norb, Nstate]

    natoms = len(atoms)
    q_atom = np.zeros((natoms, q_orb.shape[1]))
    q_atom_s = np.zeros((natoms, q_orb.shape[1]))
    for mu in range(q_orb.shape[0]):
        q_atom[on_atoms[mu]] += q_orb[mu]
        if l_per_orb[mu] == 0:
            q_atom_s[on_atoms[mu]] += q_orb[mu]
    ipr = (q_atom ** 2).sum(axis=0)           # inverse participation ratio per state

    out = dict(
        name=name, natoms=natoms, nelec=nelec, nocc=nocc,
        eig_eV=eps_eV, C=C, q_atom=q_atom, q_atom_s=q_atom_s, ipr=ipr,
        vbm=eps_eV[nocc - 1], cbm=eps_eV[nocc], gap=eps_eV[nocc] - eps_eV[nocc - 1],
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(), cell=atoms.get_cell().array,
        wall_time=time.time() - t0,
    )
    print(f"[{name}] N={natoms} Norb={H.shape[-1]} nelec={nelec:.0f} "
          f"VBM={out['vbm']:.3f} CBM={out['cbm']:.3f} gap={out['gap']:.3f} eV "
          f"({out['wall_time']:.1f}s)", flush=True)
    return out


def analyze_defect(defect, pristine, spin_state_indices=None, label=""):
    """Identify in-gap states and compute contact hyperfine couplings."""
    # align: use pristine gap window (rough — no absolute alignment, both near-identical cells)
    host_vbm, host_cbm = pristine["vbm"], pristine["cbm"]
    e = defect["eig_eV"]
    nocc = defect["nocc"]
    # states inside the host gap (with small margin), localized ones flagged by IPR
    window = (e > host_vbm + 0.15) & (e < host_cbm - 0.15)
    idx = np.where(window)[0]
    print(f"\n== {label}: host gap {host_vbm:.2f}..{host_cbm:.2f} eV, "
          f"defect HOMO/LUMO index {nocc-1}/{nocc}")
    report = []
    for i in idx:
        occ = 2.0 if i < nocc else 0.0
        report.append((int(i), float(e[i]), float(defect["ipr"][i]), occ))
        print(f"  state {i:4d}  E={e[i]:+7.3f} eV  IPR={defect['ipr'][i]:.4f}  occ={occ}")
    # choose spin-carrying states: the in-gap states nearest the Fermi level
    if spin_state_indices is None:
        # default: highest occupied in-gap + lowest unoccupied in-gap, but for
        # our defects we take the in-gap states with the largest IPR
        loc = sorted(idx, key=lambda i: -defect["ipr"][i])[:2]
        spin_state_indices = sorted(int(i) for i in loc)
    print(f"  spin-density states used: {spin_state_indices}")

    # spin density per unpaired electron = average of chosen orbital densities
    qs = np.mean([defect["q_atom_s"][:, i] for i in spin_state_indices], axis=0)
    qtot = np.mean([defect["q_atom"][:, i] for i in spin_state_indices], axis=0)

    syms = defect["symbols"]
    A_iso = np.array([A0_ISO.get(s, 0.0) * qs[n] for n, s in enumerate(syms)])
    order = np.argsort(-np.abs(A_iso))
    print(f"  {'atom':>6} {'elem':>4} {'q_tot':>8} {'q_s':>8} {'A_iso(MHz)':>11}")
    hyperfine = []
    for n in order[:10]:
        print(f"  {n:6d} {syms[n]:>4} {qtot[n]:8.4f} {qs[n]:8.4f} {A_iso[n]:11.2f}")
    for n in range(len(syms)):
        hyperfine.append(dict(atom=int(n), elem=syms[n],
                              pos=defect["positions"][n].tolist(),
                              q_tot=float(qtot[n]), q_s=float(qs[n]),
                              A_iso_MHz=float(A_iso[n])))
    return dict(label=label, in_gap_states=report,
                spin_states=[int(i) for i in spin_state_indices],
                hyperfine=hyperfine)


def main():
    torch.set_num_threads(8)
    structs = build_structures()
    print("Loading SlaKoNet pretrained model ...", flush=True)
    t0 = time.time()
    model = default_model(elements=["C", "N", "Si"])
    model = model.float()
    print(f"model loaded in {time.time()-t0:.1f}s", flush=True)

    results = {}
    for name, atoms in structs.items():
        results[name] = run_system(name, atoms, model)

    nv_an = analyze_defect(results["NV_diamond"], results["diamond_pristine"],
                           label="NV center in diamond")
    vsi_an = analyze_defect(results["VSi_3C-SiC"], results["sic_pristine"],
                            label="Si vacancy in 3C-SiC")

    summary = dict(
        pristine={k: dict(gap=float(results[k]["gap"]), vbm=float(results[k]["vbm"]),
                          cbm=float(results[k]["cbm"]), natoms=results[k]["natoms"],
                          wall_time=results[k]["wall_time"])
                  for k in ("diamond_pristine", "sic_pristine")},
        defects={k: dict(natoms=results[k]["natoms"], wall_time=results[k]["wall_time"])
                 for k in ("NV_diamond", "VSi_3C-SiC")},
        NV=nv_an, VSi=vsi_an,
    )
    with open(sys.argv[1] if len(sys.argv) > 1 else "step1_results.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("\nWrote step1_results.json")


if __name__ == "__main__":
    main()
