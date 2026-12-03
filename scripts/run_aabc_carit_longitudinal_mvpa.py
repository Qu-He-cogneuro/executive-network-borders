#!/usr/bin/env python3
"""Prospective longitudinal CARIT MVPA in refined executive border masks.

V1 is the only selection/training visit.  Bilateral subject-specific targets
are chosen with blocked internal CV at V1 and then fixed.  The V1 classifier
and scaling are evaluated without refitting at V2--V4.  This makes the primary
fixed-versus-individualized comparison independent and guards against the
feature-selection leakage common in small-sample searchlight analyses.
"""

from __future__ import annotations

import argparse, io, json, re, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata, ttest_rel, pearsonr, t as student_t
from scipy.sparse import coo_matrix

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_carit_refined_vertex_glm import read_events, event_regressor, dct_highpass, mask_indices

COLORS = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}


def fdr_bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order]
    q = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def surface_graph(path):
    s = nib.load(path)
    xyz = np.asarray(s.darrays[0].data, float)
    tri = np.asarray(s.darrays[1].data, int)
    e = np.vstack(
        [
            tri[:, [0, 1]],
            tri[:, [1, 2]],
            tri[:, [2, 0]],
            tri[:, [1, 0]],
            tri[:, [2, 1]],
            tri[:, [0, 2]],
        ]
    )
    w = np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1)
    return xyz, coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(xyz), len(xyz))).tocsr()


def dense_vertex_maps(mask_dir):
    masks, axis = mask_indices(mask_dir)
    maps = {}
    sets = {}
    for structure, slc, subaxis in axis.iter_structures():
        if "CORTEX" not in structure:
            continue
        h = "LEFT" if structure.endswith("LEFT") else "RIGHT"
        dense = np.arange(axis.size)[slc]
        vertex = np.asarray(subaxis.vertex, int)
        maps[h] = {"dense": dense, "vertex": vertex, "d2v": dict(zip(dense, vertex))}
    for target, hemis in masks.items():
        for h, v in hemis.items():
            sets[(target, {"L": "LEFT", "R": "RIGHT"}[h])] = np.asarray(v["dense_index"], int)
    return maps, sets


def region_geometry(maps, sets, graphs):
    out = {}
    for (target, h), dense in sets.items():
        seeds = np.array([maps[h]["d2v"][int(d)] for d in dense])
        dist = dijkstra(graphs[h], directed=False, indices=seeds, limit=10).min(0)
        available = maps[h]["vertex"]
        out[(target, h)] = {"exact": dense, "search10": maps[h]["dense"][dist[available] <= 10]}
    return out


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--archive-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--left-surface", type=Path, required=True)
    p.add_argument("--right-surface", type=Path, required=True)
    p.add_argument("--session-table", type=Path, required=True)
    p.add_argument(
        "--event-count-table",
        type=Path,
        required=True,
        help="CARIT GLM ROI table containing observed n_nogo_cr and n_nogo_fa.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--candidate-limit", type=int, default=5)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260727)
    return p.parse_args()


def auc(y, s):
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n1 = (y == 1).sum()
    n0 = (y == 0).sum()
    if not n1 or not n0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_predict(x, y, z):
    """Class-balanced L2 linear decoder; train-only standardization."""
    mu = x.mean(0)
    sd = x.std(0, ddof=1)
    sd[sd < 1e-8] = 1
    x = (x - mu) / sd
    z = (z - mu) / sd
    y = np.asarray(y, float)
    w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1)) * len(y)
    # Weighted ridge least-squares is a stable linear MVPA decoder for the
    # highly unbalanced CARIT events and preserves a continuous AUC score.
    X = np.column_stack([np.ones(len(x)), x])
    Z = np.column_stack([np.ones(len(z)), z])
    penalty = np.r_[0.0, np.ones(X.shape[1] - 1)]
    theta = np.linalg.solve(X.T @ (w[:, None] * X) + np.diag(penalty), X.T @ (w * y))
    return Z @ theta


def design(events, motion, n, tr=1.0):
    cols = []
    trial_rows = []
    labels = []
    onsets = []
    # LS-A: one canonical regressor per correct event. False alarms enter once.
    for label, key in [(0, "goHit"), (1, "nogoCR")]:
        for ev in events[key]:
            cols.append(event_regressor(np.asarray([ev]), n, tr))
            trial_rows.append(len(cols) - 1)
            labels.append(label)
            onsets.append(ev[0])
    fa = event_regressor(events["nogoFA"], n, tr)
    if np.std(fa) > 1e-10:
        cols.append(fa)
    motion = np.asarray(motion, float)
    motion -= motion.mean(0)
    sd = motion.std(0)
    motion = motion[:, sd > 1e-10] / sd[sd > 1e-10]
    cols.extend(motion.T)
    hp = dct_highpass(n, tr, 200.0)
    cols.extend(hp.T)
    cols.append(np.ones(n))
    x = np.column_stack(cols)
    return x, np.asarray(trial_rows), np.asarray(labels), np.asarray(onsets)


def find_member(names, suffix):
    return next(n for n in names if n.endswith(suffix))


def extract(archives, local_dense, allowed):
    union = np.unique(local_dense)
    lookup = {int(d): i for i, d in enumerate(union)}
    out = {}
    failures = []
    for k, archive in enumerate(archives, 1):
        m = re.match(r"(HCA\d+)_(V\d+)_", archive.name)
        if not m:
            continue
        subject, visit = m.groups()
        ident = f"{subject}_{visit}"
        if allowed and ident not in allowed:
            continue
        try:
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                member = find_member(
                    names, "tfMRI_CARIT_PA_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
                )
                base = member.rsplit("/", 1)[0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    img = nib.Cifti2Image.from_bytes(z.read(member))
                y = np.asarray(img.dataobj, dtype=np.float32)[:, union].astype(float)
                evdir = base + "/EVs/"
                go = "goHit.txt" if evdir + "goHit.txt" in names else "go.txt"
                events = {
                    "goHit": read_events(z.read(evdir + go)),
                    "nogoCR": read_events(z.read(evdir + "nogoCR.txt")),
                    "nogoFA": read_events(z.read(evdir + "nogoFA.txt")),
                }
                motion = np.loadtxt(io.StringIO(z.read(base + "/Movement_Regressors.txt").decode()))
                x, rows, labels, onsets = design(events, motion, len(y))
                beta = np.linalg.pinv(x) @ y
                resid = y - x @ beta
                rsd = resid.std(0, ddof=max(1, x.shape[1]))
                rsd[rsd < 1e-8] = 1
                out[(subject, visit)] = {
                    "x": np.asarray(beta[rows] / rsd, np.float32),
                    "labels": labels,
                    "onsets": onsets,
                    "lookup": lookup,
                    "dense": union,
                }
        except Exception as e:
            failures.append({"archive": str(archive), "error": repr(e)})
        print(f"CARIT patterns {k}/{len(archives)} {ident}", flush=True)
    return out, failures


def blocked_cv(p, features):
    order = np.argsort(p["onsets"])
    fold = np.empty(len(order), int)
    fold[order] = np.minimum(4, np.arange(len(order)) * 5 // len(order))
    scores = []
    truth = []
    for f in range(5):
        te = fold == f
        tr = ~te
        if len(np.unique(p["labels"][te])) < 2:
            continue
        scores.extend(
            fit_predict(p["x"][tr][:, features], p["labels"][tr], p["x"][te][:, features])
        )
        truth.extend(p["labels"][te])
    return auc(truth, scores)


def nearest(center, n, hemi, maps, graph, allowed):
    cv = maps[hemi]["d2v"][int(center)]
    dist = dijkstra(graph, directed=False, indices=cv, limit=12)
    allowed = np.asarray(allowed, int)
    verts = np.array([maps[hemi]["d2v"][int(d)] for d in allowed])
    return allowed[np.argsort(dist[verts])[:n]]


def select(p, target, hemi, geometry, maps, graphs, limit):
    dense = geometry[(target, hemi)]["search10"]
    pos = np.array([p["lookup"][int(d)] for d in dense])
    contrast = p["x"][p["labels"] == 1].mean(0) - p["x"][p["labels"] == 0].mean(0)
    candidates = dense[np.argsort(np.abs(contrast[pos]))[-limit:]]
    n = len(geometry[(target, hemi)]["exact"])
    best = None
    for c in candidates:
        chosen = nearest(c, n, hemi, maps, graphs[hemi], dense)
        feat = np.array([p["lookup"][int(d)] for d in chosen])
        score = blocked_cv(p, feat)
        if best is None or score > best["cv_auc"]:
            best = {"center": int(c), "dense": chosen, "cv_auc": float(score)}
    return best


def decode(patterns, geometry, maps, graphs, limit):
    rows = []
    selections = []
    for subject in sorted({s for s, v in patterns}):
        if (subject, "V1") not in patterns:
            continue
        train = patterns[(subject, "V1")]
        for target in COLORS:
            fixed = np.unique(
                np.concatenate([geometry[(target, h)]["exact"] for h in ("LEFT", "RIGHT")])
            )
            fi = np.array([train["lookup"][int(d)] for d in fixed])
            chosen = []
            centers = []
            for h in ("LEFT", "RIGHT"):
                b = select(train, target, h, geometry, maps, graphs, limit)
                chosen.extend(b["dense"])
                centers.append(b["center"])
            chosen = np.asarray(chosen, int)
            ii = np.array([train["lookup"][int(d)] for d in chosen])
            selections.append(
                {
                    "subject": subject,
                    "target": target,
                    "left_center_dense": centers[0],
                    "right_center_dense": centers[1],
                    "n_features": len(ii),
                }
            )
            for visit in ("V2", "V3", "V4"):
                if (subject, visit) not in patterns:
                    continue
                test = patterns[(subject, visit)]
                yf = fit_predict(train["x"][:, fi], train["labels"], test["x"][:, fi])
                yi = fit_predict(train["x"][:, ii], train["labels"], test["x"][:, ii])
                rows.append(
                    {
                        "subject": subject,
                        "visit": visit,
                        "target": target,
                        "fixed_auc": auc(test["labels"], yf),
                        "individualized_auc": auc(test["labels"], yi),
                        "auc_gain": auc(test["labels"], yi) - auc(test["labels"], yf),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(selections)


def infer(results, nperm, seed):
    rng = np.random.default_rng(seed)
    rows = []
    subj = results.groupby(["subject", "target"], as_index=False).agg(
        fixed_auc=("fixed_auc", "mean"),
        individualized_auc=("individualized_auc", "mean"),
        auc_gain=("auc_gain", "mean"),
    )
    for t, g in subj.groupby("target"):
        v = g.auc_gain.to_numpy()
        obs = v.mean()
        null = np.mean(v[None, :] * rng.choice([-1, 1], (nperm, len(v))), axis=1)
        chance = {}
        for metric in ("fixed_auc", "individualized_auc"):
            centered = g[metric].to_numpy() - 0.5
            null_chance = np.mean(
                centered[None, :] * rng.choice([-1, 1], (nperm, len(centered))), axis=1
            )
            chance[metric] = (1 + (np.abs(null_chance) >= abs(centered.mean())).sum()) / (nperm + 1)
        rows.append(
            {
                "target": t,
                "n": len(v),
                "fixed_auc": g.fixed_auc.mean(),
                "individualized_auc": g.individualized_auc.mean(),
                "mean_gain": obs,
                "se_gain": v.std(ddof=1) / np.sqrt(len(v)),
                "paired_p": ttest_rel(g.individualized_auc, g.fixed_auc).pvalue,
                "signflip_p": (1 + (np.abs(null) >= abs(obs)).sum()) / (nperm + 1),
                "fixed_vs_chance_p": chance["fixed_auc"],
                "individualized_vs_chance_p": chance["individualized_auc"],
            }
        )
    tests = pd.DataFrame(rows)
    tests["q"] = fdr_bh(tests.signflip_p)
    chance_p = tests[["fixed_vs_chance_p", "individualized_vs_chance_p"]].to_numpy().ravel()
    chance_q = fdr_bh(chance_p).reshape(-1, 2)
    tests["fixed_vs_chance_q"] = chance_q[:, 0]
    tests["individualized_vs_chance_q"] = chance_q[:, 1]
    return subj, tests


def behavior(results, session_table, event_count_table, nperm, seed):
    meta = pd.read_csv(session_table, sep="\t")
    meta["subject"] = meta.subject.astype(str)
    counts = pd.read_csv(
        event_count_table, sep="\t", usecols=["id_event", "n_nogo_cr", "n_nogo_fa"]
    ).drop_duplicates("id_event")
    # Replace any summary-table counts with the exact event-file counts.
    meta = meta.drop(columns=["n_nogo_cr", "n_nogo_fa"], errors="ignore").merge(
        counts, on="id_event", how="left", validate="one_to_one"
    )
    d = results.merge(meta, on=["subject", "visit"], how="left")
    d["nogo_accuracy"] = d.n_nogo_cr / (d.n_nogo_cr + d.n_nogo_fa)
    # Participants, not longitudinal visits, are the independent units for
    # this exploratory cross-subject association.
    subject_data = d.groupby(["subject", "target"], as_index=False).agg(
        fixed_auc=("fixed_auc", "mean"),
        individualized_auc=("individualized_auc", "mean"),
        auc_gain=("auc_gain", "mean"),
        nogo_accuracy=("nogo_accuracy", "mean"),
        mean_relative_rms=("mean_relative_rms", "mean"),
    )
    rng = np.random.default_rng(seed)
    rows = []
    for target, g in subject_data.groupby("target"):
        for metric in ("fixed_auc", "individualized_auc", "auc_gain"):
            q = g[[metric, "nogo_accuracy", "mean_relative_rms"]].dropna()
            z = np.column_stack([np.ones(len(q)), q.mean_relative_rms])
            x = q[metric].to_numpy(copy=True)
            y = q.nogo_accuracy.to_numpy(copy=True)
            x -= z @ np.linalg.pinv(z) @ x
            y -= z @ np.linalg.pinv(z) @ y
            r = pearsonr(x, y).statistic
            null = np.array([pearsonr(x, rng.permutation(y)).statistic for _ in range(nperm)])
            rows.append(
                {
                    "target": target,
                    "metric": metric,
                    "n": len(q),
                    "partial_r": r,
                    "permutation_p": (1 + (np.abs(null) >= abs(r)).sum()) / (nperm + 1),
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = fdr_bh(out.permutation_p)
    return subject_data, out


def figure(results, tests, beh, out):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    colors = COLORS
    a = ax[0, 0]
    for i, t in enumerate(colors):
        g = results[results.target == t].groupby("subject").mean(numeric_only=True)
        for r in g.itertuples():
            a.plot(
                [i - 0.12, i + 0.12],
                [r.fixed_auc, r.individualized_auc],
                color=colors[t],
                alpha=0.16,
                lw=0.8,
            )
        a.scatter(np.full(len(g), i - 0.12), g.fixed_auc, c=colors[t], alpha=0.45, s=20)
        a.scatter(np.full(len(g), i + 0.12), g.individualized_auc, c=colors[t], alpha=0.8, s=24)
    a.axhline(0.5, c=".4", ls="--")
    a.set_xticks(range(3), [x.capitalize() for x in colors])
    a.set(
        ylabel="Prospective V2–V4 AUC", title="A  V1-trained fixed (left) vs individualized (right)"
    )
    a = ax[0, 1]
    for t in colors:
        g = (
            results[results.target == t]
            .groupby("visit")
            .agg(
                m=("individualized_auc", "mean"),
                se=("individualized_auc", "sem"),
                n=("subject", "nunique"),
            )
        )
        critical = g.n.map(lambda n: student_t.ppf(0.975, n - 1) if n > 1 else np.nan)
        a.errorbar(
            g.index, g.m, yerr=critical * g.se, marker="o", label=t, color=colors[t], capsize=3
        )
    visit_counts = results[["subject", "visit"]].drop_duplicates().groupby("visit").size()
    visit_order = list(visit_counts.index)
    a.set_xticks(
        visit_order,
        [f"{visit}\nn={int(visit_counts[visit])}" for visit in visit_order],
    )
    a.axhline(0.5, c=".4", ls="--")
    a.set(
        ylabel="Individualized-target AUC",
        title="B  Visit-specific prospective performance\n" "(between-subject 95% t CI)",
    )
    a.legend(frameon=False)
    a = ax[1, 0]
    a.errorbar(
        range(len(tests)),
        tests.mean_gain,
        yerr=1.96 * tests.se_gain,
        fmt="o",
        capsize=4,
        c="#542788",
    )
    a.axhline(0, c=".4")
    a.set_xticks(range(len(tests)), tests.target.str.capitalize())
    a.set(ylabel="Individualized − fixed AUC", title="C  Independent targeting gain (95% CI)")
    for i, r in enumerate(tests.itertuples()):
        a.text(i, r.mean_gain, f" q={r.q:.3f}", ha="center", va="bottom")
    a = ax[1, 1]
    y = np.arange(len(beh))
    a.scatter(beh.partial_r, y, c=[colors[t] for t in beh.target])
    a.axvline(0, c=".4")
    a.set_yticks(y, [f"{r.target} · {r.metric}" for r in beh.itertuples()])
    a.invert_yaxis()
    a.set(
        xlabel="Partial r with No-Go accuracy (motion adjusted)",
        title="D  Held-out information–behavior coupling",
    )
    fig.suptitle("AABC CARIT information-based border targeting", fontsize=17, weight="bold")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    maps, sets = dense_vertex_maps(a.mask_dir)
    sg = {"LEFT": surface_graph(a.left_surface), "RIGHT": surface_graph(a.right_surface)}
    graphs = {h: x[1] for h, x in sg.items()}
    geom = region_geometry(maps, sets, graphs)
    local = np.unique(
        np.concatenate([geom[(t, h)]["search10"] for t in COLORS for h in ("LEFT", "RIGHT")])
    )
    meta = pd.read_csv(a.session_table, sep="\t")
    allowed = set(meta.id_event.astype(str))
    cache = a.output_dir / "carit_mvpa_runwise.tsv"
    if cache.exists():
        results = pd.read_csv(cache, sep="\t", dtype={"subject": str})
        failures = []
    else:
        patterns, failures = extract(
            sorted(a.archive_dir.glob("*TaskFmriRecommended.zip")), local, allowed
        )
        results, selections = decode(patterns, geom, maps, graphs, a.candidate_limit)
        results.to_csv(cache, sep="\t", index=False)
        selections.to_csv(a.output_dir / "v1_information_targets.tsv", sep="\t", index=False)
    subj, tests = infer(results, a.permutations, a.seed)
    subj.to_csv(a.output_dir / "carit_mvpa_subject.tsv", sep="\t", index=False)
    tests.to_csv(a.output_dir / "carit_mvpa_tests.tsv", sep="\t", index=False)
    bd, bt = behavior(results, a.session_table, a.event_count_table, a.permutations, a.seed + 1)
    bd.to_csv(a.output_dir / "carit_mvpa_behavior_data.tsv", sep="\t", index=False)
    bt.to_csv(a.output_dir / "carit_mvpa_behavior_tests.tsv", sep="\t", index=False)
    figure(results, tests, bt, a.output_dir / "figure_aabc_carit_information_targeting.png")
    summary = {
        "sessions": int(len(results.drop_duplicates(["subject", "visit"]))),
        "subjects": int(results.subject.nunique()),
        "failures": failures,
        "primary_design": "V1-only target selection and classifier training; fixed-model evaluation at V2-V4",
        "classifier": "class-balanced L2 ridge linear decoder; train-only scaling",
        "selection": "bilateral local targets, blocked 5-fold V1 internal CV",
        "panel_b_uncertainty": (
            "Between-subject 95% t confidence intervals at each visit; these are "
            "not within-subject or across-visit uncertainty intervals."
        ),
        "behavior_independent_unit": (
            "Participant; V2-V4 AUC, No-Go accuracy, and motion are averaged "
            "within participant before exploratory correlations."
        ),
        "interpretation_rule": "Individualization is supported only by FDR-significant independent AUC gain.",
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
