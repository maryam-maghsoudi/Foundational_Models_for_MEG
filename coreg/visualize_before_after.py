#!/usr/bin/env python
"""
visualize_before_after.py — show what the coregistration transform DOES.

"Before" = the uncoregistered state (device frame, i.e. dev_head_t = identity,
exactly how icaed was stored): the marker coils and sensor helmet sit in the
machine's own coordinates.
"After"  = the same points passed through dev_head_t, landing in the head frame
on their target positions (the black circles from the .elp).

Each marker coil gets an arrow from its before -> after location, so you can see
where the orange crosses were and where registration moved them. The blue sensor
helmet rides along with the same transform (grey = before, blue = after).

Outputs (coreg/figures/):
  before_after_<sub>.png   detailed 3-view for one subject
  before_after_overview.png top view, all subjects
"""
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
DETAIL_SUBJECT = "sub-10"   # a subject with a clearly visible rotation/shift


def _perms():
    perms = {}
    qa = COREG / "qa_report.tsv"
    lines = qa.read_text().splitlines()
    c = lines[0].split("\t"); si, pi = c.index("sub"), c.index("perm")
    for ln in lines[1:]:
        f = ln.split("\t"); perms[f[si]] = [int(x) for x in f[pi]]
    return perms


PERMS = _perms()


def load(sub):
    d = COREG / sub
    t = mne.read_trans(str(d / f"{sub}-trans.fif"))           # device -> head
    # targets: elp coils in head frame
    elp = _read_dig_kit(str(d / f"{sub}.elp"))
    nm = get_ras_to_neuromag_trans(*elp[:3])
    coils_target = apply_trans(nm, elp)[3:]
    # markers in device frame (BEFORE) and head frame (AFTER)
    mrk = (read_mrk(str(d / f"{sub}_premarker.sqd")) +
           read_mrk(str(d / f"{sub}_postmarker.sqd"))) / 2
    mrk = apply_trans(als_ras_trans, mrk)[PERMS[sub]]
    coils_before = mrk
    coils_after = apply_trans(t, mrk)
    # sensor helmet before/after
    fif = ICAED / sub / "ses-0" / "meg" / f"{sub}_sess-0_task-poem1lis_meg-epo.fif"
    ep = mne.read_epochs(str(fif), preload=False, verbose="ERROR")
    loc = np.array([c["loc"][:3] for c in ep.info["chs"]])
    sens_before, sens_after = loc, apply_trans(t, loc)
    # transform magnitude
    R, tr = t["trans"][:3, :3], t["trans"][:3, 3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    move = np.linalg.norm(coils_after - coils_before, axis=1).mean() * 100
    return dict(sub=sub, tgt=coils_target, cb=coils_before, ca=coils_after,
                sb=sens_before, sa=sens_after, ang=ang, shift=np.linalg.norm(tr) * 100,
                move=move)


VIEWS = [("top (axial)", 0, 1, "x (L-R)", "y (P-A)"),
         ("side (sagittal)", 1, 2, "y (P-A)", "z (I-S)"),
         ("front (coronal)", 0, 2, "x (L-R)", "z (I-S)")]


def _panel(ax, s, a, b, helmet=True):
    if helmet:
        ax.scatter(s["sb"][:, a]*100, s["sb"][:, b]*100, s=6, c="0.75", label="sensors BEFORE")
        ax.scatter(s["sa"][:, a]*100, s["sa"][:, b]*100, s=6, c="steelblue", label="sensors AFTER")
    # target coils
    ax.scatter(s["tgt"][:, a]*100, s["tgt"][:, b]*100, s=110, facecolors="none",
               edgecolors="k", linewidths=1.6, label="target (elp coils)", zorder=4)
    # before / after coils + arrows
    ax.scatter(s["cb"][:, a]*100, s["cb"][:, b]*100, s=60, c="red", marker="x",
               linewidths=2, label="coils BEFORE (device)", zorder=5)
    ax.scatter(s["ca"][:, a]*100, s["ca"][:, b]*100, s=60, c="orange", marker="x",
               linewidths=2, label="coils AFTER (registered)", zorder=6)
    for i in range(len(s["cb"])):
        ax.annotate("", xy=(s["ca"][i, a]*100, s["ca"][i, b]*100),
                    xytext=(s["cb"][i, a]*100, s["cb"][i, b]*100),
                    arrowprops=dict(arrowstyle="->", color="0.4", lw=1.2), zorder=3)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)


def plot_detail(s, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, (title, a, b, xl, yl) in zip(axes, VIEWS):
        _panel(ax, s, a, b)
        ax.set_title(title); ax.set_xlabel(f"{xl} (cm)"); ax.set_ylabel(f"{yl} (cm)")
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    fig.suptitle(f"{s['sub']} — before vs after coregistration "
                 f"(rotation {s['ang']:.0f}°, origin shift {s['shift']:.1f} cm, "
                 f"mean coil move {s['move']:.1f} cm)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=130); plt.close(fig)


def plot_overview(subs, out):
    ncol = 4; nrow = int(np.ceil(len(subs)/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4*ncol, 4*nrow))
    for ax in axes.flat:
        ax.axis("off")
    for s, ax in zip(subs, axes.flat):
        ax.axis("on")
        _panel(ax, s, 0, 1, helmet=False)
        ax.set_title(f"{s['sub']}  (move {s['move']:.1f} cm)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Marker coils before (red) -> after (orange) registration, onto targets (black) — top view",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=130); plt.close(fig)


def main():
    figs = COREG / "figures"; figs.mkdir(exist_ok=True)
    loaded = [load(s) for s in SUBJECTS]
    for s in loaded:
        print(f"{s['sub']}: rotation {s['ang']:5.1f}deg  origin shift {s['shift']:4.1f}cm  "
              f"mean coil move {s['move']:4.1f}cm")
    detail = next(s for s in loaded if s["sub"] == DETAIL_SUBJECT)
    plot_detail(detail, figs / f"before_after_{DETAIL_SUBJECT}.png")
    plot_overview(loaded, figs / "before_after_overview.png")
    print(f"\nwrote figures/before_after_{DETAIL_SUBJECT}.png")
    print("wrote figures/before_after_overview.png")


if __name__ == "__main__":
    main()
