#!/usr/bin/env python
"""
compute_coreg.py — compute a KIT device->head transform (dev_head_t) for each
subject from the pre/post marker .sqd + .elp + .hsp coregistration files, and
save it as a standalone  sub-NN-trans.fif  for the Universal Brain Model pipeline.

Why this exists
---------------
The  icaed/  recordings were created with  read_raw_kit(...)  WITHOUT marker
files, so their  info['dev_head_t']  is the identity (head == device). The UBM
MEG tokenizer uses  MegChannelPositions(coord_frame="mni"), which needs a real
device->head transform to place sensors in MNI space. This script reconstructs
that transform from the marker/elp/hsp files the subject acquired.

IMPORTANT:  /icaed  is never read or written here. We only read files under
coreg/ and write transforms + QA under coreg/. The transform is attached to
icaed epochs IN MEMORY at UBM-processing time (see coreg_summary.md).

Method (mirrors mne.io.kit.coreg._set_dig_kit)
----------------------------------------------
 1. read device-frame marker coils from pre and post .sqd (read_mrk), ALS->RAS.
 2. read .elp (3 fiducials + 5 coils), build the neuromag head frame from the
    fiducials, map the elp coils into it.
 3. fit device coils -> head coils (rigid) -> dev_head_t.

Coil-order guard
----------------
The marker coil order in the device .sqd does not always match Mark1..5 in the
.elp. We brute-force the 5-coil correspondence, but only ACCEPT a non-identity
reordering when the PRE and POST markers independently agree on it (a real,
stable labeling offset) AND it beats identity by >= IMPROVE_MARGIN_MM. Otherwise
we keep identity. This avoids overfitting the 120-permutation search to noise.

Outputs (all under coreg/)
--------------------------
 sub-NN/sub-NN-trans.fif    the dev_head_t (MEG->head) Transform
 qa_report.tsv              per-subject fit quality + flags
 figures/fit_rms_hist.png   distribution of final fit RMS with 5/8 mm lines
 figures/fit_rms_strip.png  per-subject RMS strip plot
"""
import itertools
from collections import OrderedDict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from mne.io.kit import read_mrk
from mne.io.kit.coreg import _read_dig_kit
from mne.transforms import apply_trans, als_ras_trans, get_ras_to_neuromag_trans, Transform
from mne.coreg import fit_matched_points

COREG = Path(__file__).resolve().parent
SUBJECTS = ["sub-01", "sub-03", "sub-04", "sub-05", "sub-06", "sub-09", "sub-10",
            "sub-11", "sub-12", "sub-13", "sub-14", "sub-16", "sub-17"]

IMPROVE_MARGIN_MM = 2.0   # a stable reorder must beat identity by at least this
FLAG5_MM = 5.0
FLAG8_MM = 8.0


def _head_coils(sub_dir, sub):
    """elp coils mapped into the neuromag head frame, shape (5, 3)."""
    elp = _read_dig_kit(str(sub_dir / f"{sub}.elp"))          # (8, 3)
    nm = get_ras_to_neuromag_trans(*elp[:3])                   # from 3 fiducials
    return apply_trans(nm, elp)[3:]


def _device_coils(sub_dir, sub, which):
    """device marker coils (ALS->RAS), shape (5, 3)."""
    mrk = read_mrk(str(sub_dir / f"{sub}_{which}marker.sqd"))
    return apply_trans(als_ras_trans, mrk)


def _fit(src, tgt, perm):
    m = src[list(perm)]
    t = fit_matched_points(tgt_pts=tgt, src_pts=m, out="trans")
    rms = np.sqrt(((apply_trans(t, m) - tgt) ** 2).sum(1)).mean() * 1000.0
    return t, rms


def _best_perm(src, tgt):
    res = sorted((_fit(src, tgt, p)[1], p) for p in itertools.permutations(range(5)))
    return res[0]  # (rms, perm)


def process(sub):
    d = COREG / sub
    tgt = _head_coils(d, sub)
    pre = _device_coils(d, sub, "pre")
    post = _device_coils(d, sub, "post")
    avg = (pre + post) / 2.0

    movement_mm = float(np.linalg.norm(pre - post, axis=1).mean() * 1000.0)

    # coil-order resolution with pre/post stability guard
    pre_rms, pre_p = _best_perm(pre, tgt)
    post_rms, post_p = _best_perm(post, tgt)
    ident = (0, 1, 2, 3, 4)
    _, id_rms = _fit(avg, tgt, ident)

    stable = (pre_p == post_p) and (pre_p != ident)
    if stable:
        _, reord_rms = _fit(avg, tgt, pre_p)
        if (id_rms - reord_rms) >= IMPROVE_MARGIN_MM:
            chosen, source = pre_p, "stable_reorder"
        else:
            chosen, source = ident, "identity"
    else:
        chosen, source = ident, "identity"

    trans, rms = _fit(avg, tgt, chosen)
    dev_head_t = Transform("meg", "head", trans)
    mne.write_trans(str(d / f"{sub}-trans.fif"), dev_head_t, overwrite=True)

    return dict(sub=sub, perm="".join(map(str, chosen)), source=source,
                rms_pre=round(pre_rms, 2), rms_post=round(post_rms, 2),
                rms_final=round(rms, 2), movement_mm=round(movement_mm, 2),
                flag_gt5=int(rms > FLAG5_MM), flag_gt8=int(rms > FLAG8_MM))


def main():
    rows = [process(s) for s in SUBJECTS]

    # QA table
    cols = ["sub", "perm", "source", "rms_pre", "rms_post", "rms_final",
            "movement_mm", "flag_gt5", "flag_gt8"]
    qa = COREG / "qa_report.tsv"
    with open(qa, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")

    rms = np.array([r["rms_final"] for r in rows])
    figs = COREG / "figures"
    figs.mkdir(exist_ok=True)

    # histogram
    plt.figure(figsize=(7, 4.5))
    plt.hist(rms, bins=np.arange(0, max(10, rms.max() + 1) + 0.5, 1.0),
             color="steelblue", edgecolor="k", alpha=0.85)
    plt.axvline(FLAG5_MM, color="orange", ls="--", lw=2, label=f"{FLAG5_MM:.0f} mm")
    plt.axvline(FLAG8_MM, color="red", ls="--", lw=2, label=f"{FLAG8_MM:.0f} mm")
    plt.xlabel("marker-coil fit RMS (mm)")
    plt.ylabel("# subjects")
    plt.title(f"KIT coregistration fit quality (n={len(rows)})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figs / "fit_rms_hist.png", dpi=150)
    plt.close()

    # per-subject strip plot
    order = np.argsort(rms)
    plt.figure(figsize=(8, 4.5))
    y = np.arange(len(rows))
    plt.barh(y, rms[order], color=["red" if v > FLAG8_MM else "orange" if v > FLAG5_MM
                                   else "steelblue" for v in rms[order]])
    plt.yticks(y, [rows[i]["sub"] for i in order])
    plt.axvline(FLAG5_MM, color="orange", ls="--", lw=1.5)
    plt.axvline(FLAG8_MM, color="red", ls="--", lw=1.5)
    plt.xlabel("marker-coil fit RMS (mm)")
    plt.title("Per-subject coregistration fit RMS")
    plt.tight_layout()
    plt.savefig(figs / "fit_rms_strip.png", dpi=150)
    plt.close()

    # console summary
    hdr = f"{'sub':8s}{'perm':6s}{'source':16s}{'pre':>7s}{'post':>7s}{'final':>7s}{'move':>7s}  flags"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        fl = []
        if r["flag_gt5"]: fl.append(">5")
        if r["flag_gt8"]: fl.append(">8")
        print(f"{r['sub']:8s}{r['perm']:6s}{r['source']:16s}"
              f"{r['rms_pre']:7.2f}{r['rms_post']:7.2f}{r['rms_final']:7.2f}"
              f"{r['movement_mm']:7.2f}  {','.join(fl)}")
    print("-" * len(hdr))
    print(f"median {np.median(rms):.2f} mm | mean {rms.mean():.2f} mm | max {rms.max():.2f} mm")
    print(f">5 mm: {int((rms > FLAG5_MM).sum())}/{len(rows)}   "
          f">8 mm: {int((rms > FLAG8_MM).sum())}/{len(rows)}")
    print(f"\nwrote {qa}")
    print(f"wrote {figs/'fit_rms_hist.png'}")
    print(f"wrote {figs/'fit_rms_strip.png'}")


if __name__ == "__main__":
    main()
