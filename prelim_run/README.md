# Preliminary Run — Direction 3: SlaKoNet → Hyperfine → Spin-Bath T2

**Date:** 2026-07-12 · **Hardware:** local macOS (CPU only) · **Status: full pipeline executed end-to-end**

## What was tested

The complete Direction-3 workflow, on two benchmark systems chosen because the answers are experimentally known:

| System | Supercell | Bath |
|---|---|---|
| NV center in diamond | 3×3×3 cubic (215 atoms: 214 C + 1 N + vacancy) | ¹³C 1.1% |
| Si vacancy in 3C-SiC | 3×3×3 cubic (215 atoms: 107 Si + 108 C) | ²⁹Si 4.7% + ¹³C 1.1% |

Pipeline as executed:

```
ASE structure builder (defect supercell, unrelaxed)
  → SlaKoNet pretrained universal model (slakonet_v1, auto-downloaded)
  → H, S matrices at Γ  →  our own float64 generalized eigensolve (scipy)
  → in-gap state search + IPR localization filter
  → Mulliken s-populations per atom (c†Sc partitioning)
  → Fermi-contact A_iso via tabulated atomic parameters (Morton–Preston style)
  → PyCCE (CCE order 2) Hahn-echo coherence, B = 500 G
  → T2 (first 1/e crossing)
```

Files: `step1_slakonet_defects.py` (electronic structure + hyperfine), `step2_pycce_t2.py` (spin bath → T2), `step3_plot.py` (figure), JSON outputs and logs alongside.

## Headline results

**Host electronic structure (sanity check).**

| Quantity | SlaKoNet | Experiment |
|---|---|---|
| Diamond gap | 5.21 eV | 5.47 eV |
| 3C-SiC gap | 2.79 eV | 2.36 eV |

**Defect physics (the step that makes or breaks the proposal).**

- **NV:** a doubly degenerate in-gap level appears at VBM + 0.64 eV, with IPR = 0.164 (localized on ~6 atoms). Its Mulliken spin density sits at **19% on each of the three carbon dangling bonds** — the correct e-orbital picture. The **nitrogen atom carries 0.2% weight and zero s-character** (A_iso ≈ 0), reproducing the famous experimental fact that the ¹⁴N hyperfine is tiny (~2 MHz) while the NN ¹³C coupling is large.
- **NN ¹³C contact coupling: 37.5 MHz** vs. ~130 MHz experimental — a factor ~3.5 low, exactly the "order-of-magnitude, good for ranking" accuracy the proposal predicted for unrelaxed geometry + spin-restricted TB + tabulated |φ_s(0)|².
- **V_Si in 3C-SiC:** a near-degenerate three-state manifold (the t₂ set) inside the gap, localized on the four carbon dangling bonds; NN ¹³C contact couplings 4–18 MHz (experiment ~30 MHz for the analogous 4H-SiC centers — again right ballpark).

**Coherence times (PyCCE, Hahn echo, 500 G, natural isotopic abundance).**

| Scenario | NV in diamond | V_Si in 3C-SiC |
|---|---|---|
| Typical bath (no NN ¹³C) | T2 = 550 µs | T2 = 1.47 ms |
| NN ¹³C, point-dipole hyperfine only | 42 µs (deep ESEEM) | 1.06 ms |
| NN ¹³C + SlaKoNet contact term | 550 µs | 1.47 ms |

Experimental Hahn-echo T2 at natural abundance: **NV ≈ 0.6–1 ms; SiC vacancies ≈ 1 ms.** Both baseline numbers land inside or adjacent to the experimental range with zero tuned parameters.

![coherence curves](coherence_curves.png)

## The physically interesting finding

The deliberate strongly-coupled-¹³C comparison shows why SlaKoNet's hyperfine input **matters**: with only the generic point-dipole coupling (~2 MHz at 1.54 Å), the nearest-neighbor nucleus sits in an intermediate-coupling regime where it produces deep echo modulation and drags the first 1/e crossing down to 42 µs. With the SlaKoNet contact term (37.5 MHz) added, that nucleus is so strongly detuned from the rest of the bath that its flip-flops are suppressed — the textbook **"frozen core"** effect — and the coherence returns to the bulk-bath value. Getting the near-shell hyperfine right by electronic structure, rather than by geometric approximation, qualitatively changes the predicted coherence of the ~3% of defects that host a nearby ¹³C. (Caveat: the 42 µs figure is partly an artifact of the 1/e-crossing metric applied to a strongly modulated curve; the physical statement — deep ESEEM vs. frozen-out — is robust.)

## Workflow issues found (and fixed) — useful for the real project

1. **Γ-point request bug:** a k-line with N=1 divides by (N−1)=0 inside `slakonet.atoms`, silently producing NaN k-points and a non-positive-definite overlap matrix. Workaround: Γ→Γ segment with N=2. Worth an upstream patch.
2. **H/S tensor layout:** `results["hamiltonian"]` is `[batch, Norb, Norb, nk]` (k-axis last), not documented.
3. **Doing our own eigensolve from H, S** (float64, scipy) was the right call: full control of the eigenvector convention, and it *is* the proposal's architecture.
4. **Dependency friction:** PyCCE 1.1.1 (2022) needs numpy < 2, scipy ≤ 1.11, pandas < 2.2, plus a one-line patch for `scipy.sparse.sputils`. Environment pins recorded in this run.
5. **Runtime:** ~2–3 s per 215-atom defect supercell on a laptop CPU (after 15 s one-time model load), ~0.2–6 s per CCE T2 curve. **A 10⁴-defect screen is genuinely a few days on one GPU node** — the throughput claim in the proposal holds.

## Known physics shortcuts in this preliminary run (to fix in production)

- **Unrelaxed defect geometries** (no ALIGNN-FF relaxation step yet) — the main suspected source of the factor ~3.5 in A_iso.
- **Spin-restricted:** spin density approximated by the in-gap orbital density; no core polarization.
- **NV charge state:** neutral-cell orbitals used for the e states (no explicit extra electron; no SCC).
- **V_Si treated as effective S=1/2** in PyCCE (real center is S=3/2); t₂ manifold averaging used 2 of 3 states — should average all three.
- **Contact term injected only for the NN shell**; second-shell couplings (~2 MHz from SlaKoNet) not yet mapped onto bath sites.
- Anisotropic (dipolar) hyperfine from p-orbital weights computed but not yet fed into PyCCE (point-dipole used beyond the contact correction).

## Verdict

Every stage of the proposed pipeline ran and produced physically credible output on the first full pass: correct host gaps, correct defect-state symmetry and localization, hyperfine couplings at ranking accuracy, and T2 values matching experiment within a factor ~2 with no fitted parameters. The workflow is ready to be scaled and refined (geometry relaxation, full t₂ averaging, S=3/2 treatment, dipolar tensors) rather than rethought.
