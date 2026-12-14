#!/usr/bin/env python
"""
visualize_coreg.py — visual QA of the KIT coregistration computed by compute_coreg.py.

For each subject it draws, in the HEAD (neuromag) frame, three orthogonal
projections showing:
  - MEG sensor positions (icaed device loc mapped through dev_head_t)      blue
  - digitized head-shape cloud (.hsp)                                      light grey
  - fiducials nasion / LPA / RPA (.elp[:3])                                red / green / magenta
  - marker-coil fit: elp coils (target, head) vs device markers mapped
    through dev_head_t (open circles vs x) — their overlap IS the fit      black / orange

A good coregistration looks like: the sensor helmet wraps the head-shape
cloud, the three fiducials sit at nose + both ears, and each orange x sits on
its black circle (small residual).

/icaed is read-only (one trial per subject, only to get sensor geometry).

Outputs (coreg/figures/):
  coreg_<sub>.png     per-subject 3-view figure
  coreg_overview.png  top view of all subjects in a grid
"""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from mne.io.kit import read_mrk
from mne.io.kit.coreg import _read_dig_kit
from mne.transforms import apply_trans, als_ras_trans, get_ras_to_neuromag_trans

COREG = Path(__file__).resolve().parent
ICAED = Path("/fs/nexus-projects/brain_project/maryam_meg_dataset/icaed")
SUBJECTS = ["sub-01", "sub-03", "sub-04", "sub-05", "sub-06", "sub-09", "sub-10",
            "sub-11", "sub-12", "sub-13", "sub-14", "sub-16", "sub-17"]


def _coil_perms():
    """Chosen marker-coil order per subject, read from qa_report.tsv (column 'perm').
    dev_head_t was fit on device[perm] -> elp coils, so the overlay must permute
    the device markers the same way. Defaults to identity if the report is absent."""
    perms = {}
    qa = COREG / "qa_report.tsv"
    if qa.exists():
        lines = qa.read_text().splitlines()
        cols = lines[0].split("\t")
        si, pi = cols.index("sub"), cols.index("perm")
        for ln in lines[1:]:
            f = ln.split("\t")
            perms[f[si]] = [int(c) for c in f[pi]]
    return perms


PERMS = _coil_perms()


def load_subject(sub):
    d = COREG / sub
    # head-frame transform from fiducials
    elp = _read_dig_kit(str(d / f"{sub}.elp"))
    nm = get_ras_to_neuromag_trans(*elp[:3])
    elp_h = apply_trans(nm, elp)
    fid = elp_h[:3]                      # nasion, lpa, rpa
    coils_head = elp_h[3:]               # target marker coils (head)
    hsp = apply_trans(nm, _read_dig_kit(str(d / f"{sub}.hsp")))

    # device markers mapped through dev_head_t (should land on coils_head)
    dev_head_t = mne.read_trans(str(d / f"{sub}-trans.fif"))
    mrk = (read_mrk(str(d / f"{sub}_premarker.sqd")) +
           read_mrk(str(d / f"{sub}_postmarker.sqd"))) / 2
    perm = PERMS.get(sub, [0, 1, 2, 3, 4])          # same coil order used in the fit
    mrk_mapped = apply_trans(dev_head_t, apply_trans(als_ras_trans, mrk[perm]))

    # MEG sensor positions: icaed device loc -> head frame
    fif = ICAED / sub / "ses-0" / "meg" / f"{sub}_sess-0_task-poem1lis_meg-epo.fif"
    ep = mne.read_epochs(str(fif), preload=False, verbose="ERROR")
    loc_dev = np.array([c["loc"][:3] for c in ep.info["chs"]])
    sens_head = apply_trans(dev_head_t, loc_dev)

    rms = np.sqrt(((mrk_mapped - coils_head) ** 2).sum(1)).mean() * 1000
    return dict(sub=sub, fid=fid, coils=coils_head, mrk=mrk_mapped,
                hsp=hsp, sens=sens_head, rms=rms)


# axis pairs for the three anatomical projections (x=R, y=A, z=S), in metres
VIEWS = [("top (axial)", 0, 1, "x (L-R)", "y (P-A)"),
         ("side (sagittal)", 1, 2, "y (P-A)", "z (I-S)"),
         ("front (coronal)", 0, 2, "x (L-R)", "z (I-S)")]
FID_C = ["red", "green", "magenta"]
FID_N = ["nasion", "LPA", "RPA"]


def _panel(ax, s, a, b):
    ax.scatter(s["hsp"][:, a] * 100, s["hsp"][:, b] * 100, s=1, c="0.8", alpha=0.5, label="head shape")
    ax.scatter(s["sens"][:, a] * 100, s["sens"][:, b] * 100, s=9, c="steelblue", label="MEG sensors")
    ax.scatter(s["coils"][:, a] * 100, s["coils"][:, b] * 100, s=90, facecolors="none",
               edgecolors="k", linewidths=1.5, label="elp coils")
    ax.scatter(s["mrk"][:, a] * 100, s["mrk"][:, b] * 100, s=55, c="orange", marker="x",
               linewidths=2, label="device coils")
    for p, c in zip(s["fid"], FID_C):
        ax.scatter(p[a] * 100, p[b] * 100, s=70, c=c, marker="D", edgecolors="k", zorder=5)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)


def plot_subject(s, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (title, a, b, xl, yl) in zip(axes, VIEWS):
        _panel(ax, s, a, b)
        ax.set_title(title); ax.set_xlabel(f"{xl} (cm)"); ax.set_ylabel(f"{yl} (cm)")
    # legend (incl. fiducials) outside
    handles = [plt.Line2D([], [], marker="D", ls="", mfc=c, mec="k", label=n)
               for c, n in zip(FID_C, FID_N)]
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    axes[2].legend(handles=handles, loc="upper right", fontsize=8, title="fiducials")
    fig.suptitle(f"{s['sub']} — coregistration (marker-fit RMS {s['rms']:.1f} mm)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=130); plt.close(fig)


def plot_overview(subs, out):
    n = len(subs); ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    for ax in axes.flat:
        ax.axis("off")
    for s, ax in zip(subs, axes.flat):
        ax.axis("on")
        _panel(ax, s, 0, 1)
        ax.set_title(f"{s['sub']}  ({s['rms']:.1f} mm)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Coregistration — top (axial) view, all subjects", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=130); plt.close(fig)


def main():
    figs = COREG / "figures"; figs.mkdir(exist_ok=True)
    loaded = []
    for sub in SUBJECTS:
        s = load_subject(sub)
        plot_subject(s, figs / f"coreg_{sub}.png")
        loaded.append(s)
        print(f"{sub}: RMS {s['rms']:.2f} mm  -> figures/coreg_{sub}.png")
    plot_overview(loaded, figs / "coreg_overview.png")
    print(f"\nwrote figures/coreg_overview.png")


if __name__ == "__main__":
    main()
