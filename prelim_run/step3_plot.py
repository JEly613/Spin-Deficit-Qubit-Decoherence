import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SC = "/private/tmp/claude-501/-Users-jely6-Desktop-Quantum-Noise/a66d3330-ef2b-462b-8225-459fcb58f0b3/scratchpad"
d = json.load(open(f"{SC}/step2_results.json"))

COL = {"typical_point_dipole": "#3b6ea5",
       "nn13C_point_dipole": "#c26f4e",
       "nn13C_with_contact": "#7c5fa8"}
LAB = {"typical_point_dipole": "typical bath (no NN $^{13}$C)",
       "nn13C_point_dipole": "NN $^{13}$C, point-dipole only",
       "nn13C_with_contact": "NN $^{13}$C + SlaKoNet contact"}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
panels = [("NV_diamond", "NV$^-$ in diamond (S=1), Hahn echo, B=500 G",
           "$^{13}$C 1.1%"),
          ("VSi_3C-SiC", "V$_{Si}$ in 3C-SiC (eff. S=1/2), Hahn echo, B=500 G",
           "$^{29}$Si 4.7% + $^{13}$C 1.1%")]
for ax, (key, title, bathlab) in zip(axes, panels):
    ts = np.array(d[key]["timespace_ms"]) * 1e3  # us
    for tag in COL:
        L = np.array(d[key][tag]["coherence"])
        T2 = d[key][tag]["T2_ms"] * 1e3
        ls = (0, (4, 2)) if tag == "nn13C_with_contact" else "-"
        lw = 1.8 if tag == "nn13C_with_contact" else 2.2
        ax.plot(ts, np.abs(L), color=COL[tag], lw=lw, ls=ls,
                label=f"{LAB[tag]}  (T$_2$={T2:.0f} µs)")
    ax.axhline(1/np.e, color="#9aa0a6", lw=1, ls=":", zorder=0)
    ax.text(ts[-1]*0.99, 1/np.e + 0.02, "1/e", color="#6b7280",
            ha="right", fontsize=8)
    ax.set_title(f"{title}\nbath: {bathlab}", fontsize=9.5)
    ax.set_xlabel("total evolution time 2τ (µs)")
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6, zorder=0)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
axes[0].set_ylabel("Hahn-echo coherence |L(2τ)|")
fig.tight_layout()
fig.savefig("/Users/jely6/Desktop/Quantum Noise/prelim_run/coherence_curves.png",
            bbox_inches="tight")
print("saved figure")
