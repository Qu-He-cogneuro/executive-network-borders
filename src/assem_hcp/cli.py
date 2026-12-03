from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import shortest_path

CIFTI_SUFFIXES = (".dscalar.nii", ".dtseries.nii", ".dlabel.nii", ".ptseries.nii")


def _read_manifest(path: str, required: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: manifest is empty")
    for col in required:
        if frame[col].isna().any() or (frame[col].str.strip() == "").any():
            raise ValueError(f"{path}: blank value in {col}")
    return frame


def _cifti(path: str | Path) -> nib.Cifti2Image:
    image = nib.load(str(path))
    if not isinstance(image, nib.Cifti2Image):
        raise TypeError(f"Expected CIFTI-2 image: {path}")
    return image


def _axes(image: nib.Cifti2Image):
    return tuple(image.header.get_axis(i) for i in range(image.ndim))


def _save_like(source: nib.Cifti2Image, data: np.ndarray, output: Path, axis0=None):
    axes = list(_axes(source))
    if axis0 is not None:
        axes[0] = axis0
    header = nib.cifti2.Cifti2Header.from_axes(axes)
    output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Cifti2Image(data.astype(np.float32), header=header), str(output))


def _scalar_axis(names: list[str]):
    return nib.cifti2.cifti2_axes.ScalarAxis(names)


def _record(output: Path, command: str, inputs: list[str], extra: dict | None = None):
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "inputs": [str(Path(p).resolve()) for p in inputs],
        "python": sys.version,
        "platform": platform.platform(),
        "package_version": "0.1.0",
    }
    if extra:
        record.update(extra)
    output.with_name(output.name + ".provenance.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unnamed"


def cmd_inventory(args):
    rows = []
    for root_text in args.roots:
        root = Path(root_text).resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            low = path.name.lower()
            kind = "other"
            if low.endswith(CIFTI_SUFFIXES):
                kind = next(s[1:-4] for s in CIFTI_SUFFIXES if low.endswith(s))
            elif low.endswith((".nii", ".nii.gz")):
                kind = "nifti"
            elif low.endswith((".surf.gii", ".shape.gii", ".func.gii", ".label.gii")):
                kind = "gifti"
            elif low.endswith((".txt", ".tsv", ".csv")):
                kind = "tabular"
            rows.append((str(root), str(rel), kind, path.stat().st_size))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["root", "relative_path", "kind", "bytes"]).to_csv(
        out, sep="\t", index=False
    )
    print(f"Wrote {len(rows)} files to {out}")


def _map_names(image: nib.Cifti2Image) -> list[str]:
    axis = _axes(image)[0]
    return [str(x) for x in getattr(axis, "name", range(image.shape[0]))]


def cmd_find_copes(args):
    rows = []
    root = Path(args.root).resolve()
    patterns = ("cope", "effect", "beta")
    for path in root.rglob("*.nii"):
        low = path.name.lower()
        if not low.endswith(".dscalar.nii") or not any(x in low for x in patterns):
            continue
        try:
            image = _cifti(path)
            names = _map_names(image)
            for index, name in enumerate(names, start=1):
                rows.append((str(path), index, name, image.shape[1]))
        except Exception as exc:
            rows.append((str(path), "", f"ERROR: {exc}", ""))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["path", "map_index_1based", "map_name", "grayordinates"]).to_csv(
        out, sep="\t", index=False
    )
    print(f"Wrote {len(rows)} CIFTI maps to {out}")


def cmd_psc(args):
    manifest = _read_manifest(args.manifest, ("subject", "contrast", "path"))
    outdir = Path(args.output_dir)
    rows = []
    for row in manifest.itertuples(index=False):
        image = _cifti(row.path)
        data = np.asanyarray(image.dataobj, dtype=np.float32)
        if data.shape[0] != 1:
            raise ValueError(f"{row.path}: select one COPE map; found {data.shape[0]}")
        converted = 100.0 * (data / float(args.mean_scale))
        output = outdir / _safe_name(row.subject) / f"{_safe_name(row.contrast)}_psc.dscalar.nii"
        _save_like(image, converted, output, _scalar_axis([row.contrast]))
        _record(output, "psc", [row.path], {"mean_scale": args.mean_scale})
        rows.append((row.subject, row.contrast, str(output.resolve())))
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["subject", "contrast", "path"]).to_csv(
        outdir / "manifest.tsv", sep="\t", index=False
    )
    print(f"Converted {len(rows)} COPE maps to percent signal change")


def cmd_group_mean(args):
    manifest = _read_manifest(args.manifest, ("subject", "contrast", "path"))
    outdir = Path(args.output_dir)
    rows = []
    for contrast, group in manifest.groupby("contrast", sort=False):
        images = [_cifti(p) for p in group.path]
        reference_axes = _axes(images[0])
        arrays = []
        for image, path in zip(images, group.path):
            if image.shape != images[0].shape or _axes(image)[1] != reference_axes[1]:
                raise ValueError(f"CIFTI axis mismatch: {path}")
            arrays.append(np.asanyarray(image.dataobj, dtype=np.float64))
        mean = np.mean(np.stack(arrays), axis=0)
        output = outdir / f"{_safe_name(contrast)}_group_mean.dscalar.nii"
        _save_like(images[0], mean, output, _scalar_axis([contrast]))
        _record(output, "group-mean", list(group.path), {"n_subjects": len(group)})
        rows.append((contrast, len(group), str(output.resolve())))
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["contrast", "n_subjects", "path"]).to_csv(
        outdir / "manifest.tsv", sep="\t", index=False
    )
    print(f"Wrote {len(rows)} group maps")


def _labels(labels_path: str):
    image = _cifti(labels_path)
    data = np.asanyarray(image.dataobj)[0].astype(np.int64)
    axis0 = _axes(image)[0]
    table = axis0.label[0]
    return image, data, table


def cmd_parcellate(args):
    manifest = _read_manifest(args.manifest, ("subject", "contrast", "path"))
    _, label_data, table = _labels(args.labels)
    rows = []
    keys = sorted(int(k) for k in np.unique(label_data) if int(k) != 0)
    for row in manifest.itertuples(index=False):
        image = _cifti(row.path)
        data = np.asanyarray(image.dataobj, dtype=np.float64)
        if data.shape != (1, label_data.size):
            raise ValueError(f"{row.path}: label/data grayordinate mismatch")
        for key in keys:
            values = data[0, label_data == key]
            name = table.get(key, (f"label_{key}",))[0]
            rows.append((row.subject, row.contrast, key, name, values.size, np.nanmean(values)))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["subject", "contrast", "label_key", "area", "n_grayordinates", "mean_psc"]
    ).to_csv(out, sep="\t", index=False, float_format="%.9g")
    _record(out, "parcellate", list(manifest.path) + [args.labels])
    print(f"Wrote {len(rows)} parcel estimates to {out}")


def cmd_rgb(args):
    manifest = _read_manifest(args.manifest, ("contrast", "path"))
    contrasts = args.contrasts
    forbidden = {"nback", "switch", "stop"}
    if set(contrasts) == forbidden and not args.allow_surrogate_labels:
        paths_text = " ".join(manifest.path.str.lower())
        if any(x in paths_text for x in ("carit", "2bk", "0bk", "facename", "vismotor")):
            raise ValueError("Surrogate public tasks cannot be relabeled as exact Assem contrasts")
    selected = []
    reference = None
    for contrast in contrasts:
        matches = manifest[manifest.contrast == contrast]
        if len(matches) != 1:
            raise ValueError(f"Need exactly one group map for {contrast}; found {len(matches)}")
        image = _cifti(matches.iloc[0].path)
        data = np.asanyarray(image.dataobj, dtype=np.float64)
        if data.shape[0] != 1:
            raise ValueError(f"{matches.iloc[0].path}: expected one map")
        if reference is None:
            reference = image
        elif image.shape != reference.shape or _axes(image)[1] != _axes(reference)[1]:
            raise ValueError("Group maps have incompatible CIFTI axes")
        selected.append(data[0])
    stack = np.stack(selected)
    minimum, maximum = np.nanmin(stack), np.nanmax(stack)
    if not np.isfinite(minimum + maximum) or maximum <= minimum:
        raise ValueError("Cannot normalize constant or non-finite maps")
    rgb = ((stack - minimum) / (maximum - minimum) * 255.0).astype(np.float32)
    output = Path(args.output)
    _save_like(reference, rgb, output, _scalar_axis(["red_nback", "green_switch", "blue_stop"]))
    _record(
        output,
        "rgb",
        list(manifest.path),
        {"contrasts": contrasts, "overall_min": minimum, "overall_max": maximum},
    )
    print(f"Wrote RGB channels to {output} (global range {minimum:g}..{maximum:g})")


def cmd_connectivity(args):
    manifest = _read_manifest(args.manifest, ("subject", "path"))
    _, label_data, table = _labels(args.labels)
    keys = np.array(sorted(int(k) for k in np.unique(label_data) if int(k) != 0))
    names = [table.get(int(k), (f"label_{k}",))[0] for k in keys]
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    matrices = []
    for row in manifest.itertuples(index=False):
        image = _cifti(row.path)
        data = np.asanyarray(image.dataobj, dtype=np.float64)
        if data.shape[1] != label_data.size:
            raise ValueError(f"{row.path}: label/data grayordinate mismatch")
        parcel_ts = np.column_stack(
            [np.nanmean(data[:, label_data == key], axis=1) for key in keys]
        )
        parcel_ts -= np.nanmean(parcel_ts, axis=0)
        sd = np.nanstd(parcel_ts, axis=0)
        if np.any(sd == 0):
            raise ValueError(f"{row.path}: constant parcel time series")
        corr = np.corrcoef(parcel_ts, rowvar=False)
        matrices.append(np.arctanh(np.clip(corr, -0.999999, 0.999999)))
        pd.DataFrame(corr, index=names, columns=names).to_csv(
            outdir / f"{_safe_name(row.subject)}_correlation.tsv", sep="\t"
        )
    zmean = np.mean(np.stack(matrices), axis=0)
    group = np.tanh(zmean)
    np.fill_diagonal(group, 1.0)
    output = outdir / "group_mean_correlation.tsv"
    pd.DataFrame(group, index=names, columns=names).to_csv(output, sep="\t")
    _record(
        output,
        "connectivity",
        list(manifest.path) + [args.labels],
        {"aggregation": "Fisher-z mean", "n_subjects": len(matrices)},
    )
    print(f"Wrote {len(matrices)} subject matrices and group mean to {outdir}")


def cmd_border_bins(args):
    manifest = _read_manifest(
        args.manifest, ("subject", "hemisphere", "labels_metric", "distance_metric")
    )
    rows = []
    for row in manifest.itertuples(index=False):
        labels = np.asarray(nib.load(row.labels_metric).darrays[0].data).astype(np.int64)
        distance_image = nib.load(row.distance_metric)
        if isinstance(distance_image, nib.Cifti2Image):
            matrix = np.asanyarray(distance_image.dataobj, dtype=float)
            matching = [axis for axis, size in enumerate(matrix.shape) if size == labels.size]
            if not matching:
                raise ValueError(f"{row.subject}/{row.hemisphere}: no dconn axis matches surface")
            vertex_axis = matching[0]
            distance = np.nanmin(matrix, axis=1 - vertex_axis)
        else:
            distance = np.asarray(distance_image.darrays[0].data, dtype=float)
        if labels.shape != distance.shape:
            raise ValueError(f"{row.subject}/{row.hemisphere}: metric length mismatch")
        for key in sorted(int(x) for x in np.unique(labels) if int(x) != 0):
            vertices = np.flatnonzero(labels == key)
            finite = vertices[np.isfinite(distance[vertices])]
            if finite.size < 5:
                raise ValueError(
                    f"{row.subject}/{row.hemisphere}/label {key}: fewer than five vertices"
                )
            ordered = finite[np.argsort(distance[finite], kind="stable")]
            for quintile, members in enumerate(np.array_split(ordered, 5), start=1):
                for vertex in members:
                    rows.append(
                        (
                            row.subject,
                            row.hemisphere,
                            key,
                            int(vertex),
                            quintile,
                            float(distance[vertex]),
                        )
                    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=[
            "subject",
            "hemisphere",
            "label_key",
            "vertex_0based",
            "distance_quintile",
            "distance_mm",
        ],
    ).to_csv(output, sep="\t", index=False)
    _record(output, "border-bins", list(manifest.labels_metric) + list(manifest.distance_metric))
    print(f"Wrote {len(rows)} vertex assignments to {output}")


def cmd_populate_simulation(args):
    values = _read_manifest(args.values, ("subject", "contrast", "label_key", "mean_psc"))
    targets = _read_manifest(
        args.targets, ("target_subject", "source_subject", "labels", "template")
    )
    values["label_key"] = values.label_key.astype(int)
    values["mean_psc"] = values.mean_psc.astype(float)
    outdir = Path(args.output_dir)
    output_rows = []
    for target in targets.itertuples(index=False):
        labels_image, label_data, _ = _labels(target.labels)
        template = _cifti(target.template)
        if template.shape[1] != label_data.size:
            raise ValueError(f"{target.target_subject}: template/label axis mismatch")
        source = values[values.subject == target.source_subject]
        if source.empty:
            raise ValueError(f"No parcel values for source subject {target.source_subject}")
        for contrast, group in source.groupby("contrast", sort=False):
            mapping = dict(zip(group.label_key, group.mean_psc))
            needed = set(int(x) for x in np.unique(label_data) if int(x) != 0)
            missing = needed - set(mapping)
            if missing:
                raise ValueError(
                    f"{target.target_subject}/{contrast}: missing {len(missing)} parcel keys"
                )
            populated = np.zeros((1, label_data.size), dtype=np.float32)
            for key, value in mapping.items():
                populated[0, label_data == key] = value
            output = outdir / (
                f"{_safe_name(target.target_subject)}.{_safe_name(contrast)}"
                ".GROUP_LABEL_SURROGATE.dscalar.nii"
            )
            _save_like(template, populated, output, _scalar_axis([contrast]))
            _record(
                output,
                "populate-simulation",
                [args.values, target.labels, target.template],
                {
                    "target_subject": target.target_subject,
                    "source_subject": target.source_subject,
                    "label_status": "GROUP_LABEL_SURROGATE",
                },
            )
            output_rows.append(
                (target.target_subject, target.source_subject, contrast, str(output.resolve()))
            )
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        output_rows, columns=["target_subject", "source_subject", "contrast", "path"]
    ).to_csv(outdir / "manifest.tsv", sep="\t", index=False)
    print(f"Wrote {len(output_rows)} populated simulation maps")


def _single_map(path: str, map_name: str | None = None):
    image = _cifti(path)
    names = _map_names(image)
    if map_name is None:
        if image.shape[0] != 1:
            raise ValueError(f"{path}: {image.shape[0]} maps; specify a map name")
        index = 0
    else:
        exact = [i for i, name in enumerate(names) if name == map_name]
        if len(exact) != 1:
            raise ValueError(f"{path}: map {map_name!r} matched {len(exact)} maps")
        index = exact[0]
    return image, np.asanyarray(image.dataobj[index], dtype=np.float64), names[index]


def cmd_scene_files(args):
    path = Path(args.scene)
    if not path.exists():
        raise FileNotFoundError(path)
    text_content = path.read_text(errors="replace")
    candidates = sorted(
        set(
            re.findall(
                r"""[^"'<>;\s]+?\.(?:dscalar|dtseries|dlabel|dconn|pconn|ptseries)\.nii|
            [^"'<>;\s]+?\.(?:surf|shape|func|label)\.gii""",
                text_content,
                flags=re.IGNORECASE | re.VERBOSE,
            )
        )
    )
    rows = []
    for item in candidates:
        candidate = Path(item)
        resolved = candidate if candidate.is_absolute() else path.parent / candidate
        rows.append((item, str(resolved), resolved.exists()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["scene_reference", "resolved_path", "exists"]).to_csv(
        output, sep="\t", index=False
    )
    missing = sum(not row[2] for row in rows)
    print(f"Found {len(rows)} referenced neuroimaging files; {missing} are missing")
    if not rows:
        print("WARNING: scene may use encoded/relative spec references; inspect in wb_view")


def cmd_extract_map(args):
    image, data, name = _single_map(args.input, args.map_name)
    output = Path(args.output)
    _save_like(image, data[None, :], output, _scalar_axis([name]))
    _record(output, "extract-map", [args.input], {"map_name": name})
    print(f"Wrote map {name!r} to {output}")


def _mask_vector(path: str, map_name: str | None = None):
    image, data, name = _single_map(path, map_name)
    return image, np.isfinite(data) & (data != 0), name


def cmd_roi_summary(args):
    data_manifest = _read_manifest(args.manifest, ("subject", "contrast", "path"))
    roi_manifest = _read_manifest(args.rois, ("roi", "path"))
    rows = []
    for roi in roi_manifest.itertuples(index=False):
        _, mask, mask_name = _mask_vector(
            roi.path, getattr(roi, "map_name", None) if "map_name" in roi_manifest else None
        )
        if mask.sum() == 0:
            raise ValueError(f"{roi.path}: empty ROI")
        for datum in data_manifest.itertuples(index=False):
            _, data, map_name = _single_map(
                datum.path,
                getattr(datum, "map_name", None) if "map_name" in data_manifest else None,
            )
            if data.size != mask.size:
                raise ValueError(f"Axis length mismatch: {datum.path} versus {roi.path}")
            values = data[mask & np.isfinite(data)]
            rows.append(
                (
                    datum.subject,
                    datum.contrast,
                    roi.roi,
                    values.size,
                    np.mean(values),
                    np.std(values, ddof=1) if values.size > 1 else np.nan,
                )
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["subject", "contrast", "roi", "n_grayordinates", "mean", "sd"]
    ).to_csv(output, sep="\t", index=False)
    _record(output, "roi-summary", list(data_manifest.path) + list(roi_manifest.path))
    print(f"Wrote {len(rows)} subject × contrast × ROI estimates")


def cmd_gradient_project(args):
    data_manifest = _read_manifest(args.manifest, ("subject", "contrast", "path"))
    gradients = _read_manifest(args.gradients, ("gradient", "path"))
    mask = None
    inputs = list(data_manifest.path) + list(gradients.path)
    if args.mask:
        _, mask, _ = _mask_vector(args.mask, args.mask_map)
        inputs.append(args.mask)
    rows = []
    for datum in data_manifest.itertuples(index=False):
        _, values, _ = _single_map(
            datum.path,
            getattr(datum, "map_name", None) if "map_name" in data_manifest else None,
        )
        for gradient in gradients.itertuples(index=False):
            _, coordinates, _ = _single_map(
                gradient.path,
                getattr(gradient, "map_name", None) if "map_name" in gradients else None,
            )
            if values.size != coordinates.size:
                raise ValueError(f"Axis length mismatch: {datum.path} versus {gradient.path}")
            valid = np.isfinite(values) & np.isfinite(coordinates)
            if mask is not None:
                if mask.size != valid.size:
                    raise ValueError("Gradient mask axis length mismatch")
                valid &= mask
            if valid.sum() < 10:
                raise ValueError("Fewer than 10 valid grayordinates for gradient projection")
            pearson = stats.pearsonr(values[valid], coordinates[valid])
            spearman = stats.spearmanr(values[valid], coordinates[valid])
            rows.append(
                (
                    datum.subject,
                    datum.contrast,
                    gradient.gradient,
                    valid.sum(),
                    pearson.statistic,
                    pearson.pvalue,
                    spearman.statistic,
                    spearman.pvalue,
                )
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=[
            "subject",
            "contrast",
            "gradient",
            "n_grayordinates",
            "pearson_r",
            "pearson_naive_p",
            "spearman_rho",
            "spearman_naive_p",
        ],
    ).to_csv(output, sep="\t", index=False)
    _record(
        output,
        "gradient-project",
        inputs,
        {"warning": "naive p-values ignore spatial autocorrelation; use map-level spatial nulls"},
    )
    print(f"Wrote {len(rows)} gradient projection estimates")


def _bootstrap_spearman(x, y, iterations, seed):
    rng = np.random.default_rng(seed)
    observed = stats.spearmanr(x, y).statistic
    values = []
    n = len(x)
    for _ in range(iterations):
        index = rng.integers(0, n, n)
        if np.unique(x[index]).size > 1 and np.unique(y[index]).size > 1:
            values.append(stats.spearmanr(x[index], y[index]).statistic)
    if not values:
        return observed, np.nan, np.nan
    return observed, *np.quantile(values, [0.025, 0.975])


def cmd_behavior_assoc(args):
    neural = _read_manifest(args.neural, ("subject", args.neural_column))
    behavior = _read_manifest(args.behavior, ("subject",))
    requested = args.behavior_columns
    missing = set(requested) - set(behavior.columns)
    if missing:
        raise ValueError(f"Missing behavior columns: {sorted(missing)}")
    merged = neural.merge(behavior[["subject", *requested]], on="subject", how="inner")
    merged[args.neural_column] = pd.to_numeric(merged[args.neural_column], errors="coerce")
    rows = []
    for column in requested:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
        complete = merged[[args.neural_column, column]].dropna()
        if len(complete) < 5:
            raise ValueError(f"{column}: fewer than five complete subjects")
        x = complete[args.neural_column].to_numpy()
        y = complete[column].to_numpy()
        estimate, low, high = _bootstrap_spearman(x, y, args.bootstrap, args.seed)
        loo = []
        for i in range(len(complete)):
            loo.append(stats.spearmanr(np.delete(x, i), np.delete(y, i)).statistic)
        rows.append((column, len(complete), estimate, low, high, np.nanmin(loo), np.nanmax(loo)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=[
            "behavior",
            "n",
            "spearman_rho",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "leave_one_out_min",
            "leave_one_out_max",
        ],
    ).to_csv(output, sep="\t", index=False)
    merged.to_csv(output.with_name(output.stem + "_merged.tsv"), sep="\t", index=False)
    _record(
        output,
        "behavior-assoc",
        [args.neural, args.behavior],
        {"bootstrap_iterations": args.bootstrap, "seed": args.seed},
    )
    print(f"Wrote {len(rows)} behavior associations from {len(merged)} matched rows")


def _numeric_matrix(path: str, n_rows: int):
    frame = pd.read_csv(path, sep=None, engine="python", header=None, comment="#")
    matrix = frame.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").to_numpy()
    if matrix.shape[0] != n_rows:
        raise ValueError(f"{path}: {matrix.shape[0]} rows, expected {n_rows}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: non-numeric or missing design values")
    return matrix


def cmd_residual_connectivity(args):
    manifest = _read_manifest(args.manifest, ("subject", "task", "path", "design"))
    _, label_data, table = _labels(args.labels)
    keys = np.array(sorted(int(k) for k in np.unique(label_data) if int(k) != 0))
    names = [table.get(int(k), (f"label_{k}",))[0] for k in keys]
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    edge_rows = []
    for row in manifest.itertuples(index=False):
        image = _cifti(row.path)
        data = np.asanyarray(image.dataobj, dtype=np.float64)
        if data.shape[1] != label_data.size:
            raise ValueError(f"{row.path}: label/data grayordinate mismatch")
        design = _numeric_matrix(row.design, data.shape[0])
        matrices = [np.ones((data.shape[0], 1)), design]
        confounds_path = getattr(row, "confounds", "")
        if isinstance(confounds_path, str) and confounds_path.strip():
            matrices.append(_numeric_matrix(confounds_path, data.shape[0]))
        nuisance = np.column_stack(matrices)
        if np.linalg.matrix_rank(nuisance, tol=1e-10) < nuisance.shape[1]:
            raise ValueError(f"{row.design}: task+nuisance design is rank deficient")
        parcel_ts = np.column_stack(
            [np.nanmean(data[:, label_data == key], axis=1) for key in keys]
        )
        beta, *_ = np.linalg.lstsq(nuisance, parcel_ts, rcond=None)
        residual = parcel_ts - nuisance @ beta
        if args.highpass_dct > 0:
            raise ValueError(
                "Apply temporal filtering before this command; DCT high-pass is not yet implemented"
            )
        sd = residual.std(axis=0, ddof=1)
        if np.any(sd == 0):
            raise ValueError(f"{row.path}: constant residual parcel time series")
        corr = np.corrcoef(residual, rowvar=False)
        output = outdir / f"{_safe_name(row.subject)}.{_safe_name(row.task)}.residual_fc.tsv"
        pd.DataFrame(corr, index=names, columns=names).to_csv(output, sep="\t")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                edge_rows.append(
                    (
                        row.subject,
                        row.task,
                        names[i],
                        names[j],
                        np.arctanh(np.clip(corr[i, j], -0.999999, 0.999999)),
                    )
                )
        _record(
            output,
            "residual-connectivity",
            [
                row.path,
                row.design,
                args.labels,
                *([confounds_path] if isinstance(confounds_path, str) and confounds_path else []),
            ],
            {
                "method": "parcel means; OLS task+nuisance regression; Pearson r; Fisher z edges",
                "warning": "design must model the complete mean evoked task response",
            },
        )
    edges = outdir / "edges.tsv"
    pd.DataFrame(edge_rows, columns=["subject", "task", "node_a", "node_b", "fisher_z"]).to_csv(
        edges, sep="\t", index=False
    )
    print(f"Wrote residual FC for {len(manifest)} subject-task observations")


def cmd_roi_contrast(args):
    frame = _read_manifest(args.input, ("subject", "contrast", "roi", args.value_column))
    frame[args.value_column] = pd.to_numeric(frame[args.value_column], errors="coerce")
    selected = frame[frame.roi.isin([args.positive, *args.negative])].copy()
    pivot = selected.pivot_table(
        index=["subject", "contrast"], columns="roi", values=args.value_column, aggfunc="mean"
    )
    missing = {args.positive, *args.negative} - set(pivot.columns)
    if missing:
        raise ValueError(f"Missing requested ROIs: {sorted(missing)}")
    pivot["value"] = pivot[args.positive] - pivot[args.negative].mean(axis=1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pivot.reset_index()[["subject", "contrast", "value"]].to_csv(output, sep="\t", index=False)
    _record(
        output,
        "roi-contrast",
        [args.input],
        {
            "positive": args.positive,
            "negative": args.negative,
            "formula": "positive minus mean(negative)",
        },
    )
    print(f"Wrote {len(pivot)} planned ROI contrast scores")


def cmd_edge_score(args):
    edges = _read_manifest(args.edges, ("subject", "node_a", "node_b", args.value_column))
    nodes = _read_manifest(args.nodes, ("node", "group"))
    edges[args.value_column] = pd.to_numeric(edges[args.value_column], errors="coerce")
    membership = dict(zip(nodes.node, nodes.group))
    edges["group_a"] = edges.node_a.map(membership)
    edges["group_b"] = edges.node_b.map(membership)
    source, target = args.source_group, args.target_group
    selected = edges[
        ((edges.group_a == source) & (edges.group_b == target))
        | ((edges.group_a == target) & (edges.group_b == source))
    ].copy()
    if selected.empty:
        raise ValueError(f"No edges connect {source!r} and {target!r}")
    extra = [column for column in ("task", "visit") if column in selected.columns]
    group_columns = ["subject", *extra]
    output_frame = selected.groupby(group_columns, as_index=False).agg(
        value=(args.value_column, "mean"),
        n_edges=(args.value_column, "count"),
    )
    output_frame["source_group"] = source
    output_frame["target_group"] = target
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output, sep="\t", index=False)
    _record(
        output,
        "edge-score",
        [args.edges, args.nodes],
        {
            "source_group": source,
            "target_group": target,
            "value_column": args.value_column,
        },
    )
    print(f"Wrote {len(output_frame)} subject-level network scores")


def cmd_longitudinal_model(args):
    try:
        import statsmodels.formula.api as smf
    except ImportError as exc:
        raise ValueError("Install statsmodels: pip install -e .") from exc

    frame = pd.read_csv(args.input, sep=None, engine="python", dtype=str)
    required = {
        args.subject,
        args.visit,
        args.age,
        args.outcome,
        *args.covariates,
        *([args.time] if args.time else []),
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{args.input}: missing columns {sorted(missing)}")
    keep = [
        args.subject,
        args.visit,
        args.age,
        args.outcome,
        *([args.time] if args.time else []),
        *args.covariates,
    ]
    data = frame[keep].copy()
    data[args.age] = pd.to_numeric(data[args.age], errors="coerce")
    data[args.outcome] = pd.to_numeric(data[args.outcome], errors="coerce")
    if args.time:
        data[args.time] = pd.to_numeric(data[args.time], errors="coerce")
    data = data.dropna(subset=[args.subject, args.visit, args.age, args.outcome])
    if data.duplicated([args.subject, args.visit]).any():
        raise ValueError("More than one row per subject × visit; aggregate explicitly first")

    counts = data.groupby(args.subject)[args.visit].nunique()
    repeated_ids = counts[counts >= 2].index
    data = data[data[args.subject].isin(repeated_ids)].copy()
    if data[args.subject].nunique() < args.minimum_subjects:
        raise ValueError(
            f"Only {data[args.subject].nunique()} subjects have >=2 visits; "
            f"minimum is {args.minimum_subjects}"
        )

    baseline = data.groupby(args.subject)[args.age].transform("first")
    data["baseline_age"] = baseline
    if args.time:
        baseline_time = data.groupby(args.subject)[args.time].transform("min")
        data["time_years"] = (data[args.time] - baseline_time) / args.time_units_per_year
    else:
        data["time_years"] = data[args.age] - baseline
    if (data["time_years"] < 0).any():
        raise ValueError("Computed negative follow-up time")
    if data["time_years"].max() <= 0:
        raise ValueError("No positive within-person follow-up time")
    data["baseline_age_c"] = data["baseline_age"] - data["baseline_age"].mean()
    data["time_x_baseline_age"] = data["time_years"] * data["baseline_age_c"]

    terms = ["baseline_age_c", "time_years", "time_x_baseline_age"]
    for covariate in args.covariates:
        numeric = pd.to_numeric(data[covariate], errors="coerce")
        if numeric.notna().sum() == data[covariate].notna().sum():
            data[covariate] = numeric
            terms.append(covariate)
        else:
            terms.append(f"C({covariate})")
    formula = f"{args.outcome} ~ " + " + ".join(terms)
    data = data.dropna(subset=[args.outcome, args.subject, *args.covariates])
    model = smf.mixedlm(
        formula,
        data=data,
        groups=data[args.subject],
        re_formula="~time_years" if args.random_slope else "1",
    )
    result = model.fit(reml=True, method="lbfgs", maxiter=1000)

    conf = result.conf_int()
    rows = []
    for term, estimate in result.fe_params.items():
        rows.append(
            (
                term,
                estimate,
                result.bse_fe[term],
                result.pvalues[term],
                conf.loc[term, 0],
                conf.loc[term, 1],
            )
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["term", "estimate", "standard_error", "p_value", "ci95_low", "ci95_high"]
    ).to_csv(output, sep="\t", index=False)
    data.to_csv(output.with_name(output.stem + "_analysis_rows.tsv"), sep="\t", index=False)
    summary = {
        "formula": formula,
        "random_effects": "intercept + time_years" if args.random_slope else "intercept",
        "n_subjects": int(data[args.subject].nunique()),
        "n_sessions": int(len(data)),
        "visit_counts": data[args.visit].value_counts().to_dict(),
        "converged": bool(result.converged),
        "interpretation": {
            "baseline_age_c": "cross-sectional baseline-age association",
            "time_years": "mean within-person annual change at mean baseline age",
            "time_x_baseline_age": "baseline-age moderation of annual change",
        },
    }
    output.with_name(output.stem + "_model.json").write_text(json.dumps(summary, indent=2) + "\n")
    _record(output, "longitudinal-model", [args.input], summary)
    print(
        f"Wrote longitudinal model for {summary['n_subjects']} subjects / "
        f"{summary['n_sessions']} sessions; converged={result.converged}"
    )


def _square_matrix(path, allow_negative=False):
    frame = pd.read_csv(path, sep=None, engine="python", header=None)
    matrix = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # Accept matrices saved with one header row and/or one label column.
    matrix = matrix[~np.all(~np.isfinite(matrix), axis=1)]
    matrix = matrix[:, ~np.all(~np.isfinite(matrix), axis=0)]
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{path}: expected a square numeric matrix; got {matrix.shape}")
    if not np.isfinite(matrix).all() or (not allow_negative and np.any(matrix < 0)):
        raise ValueError(f"{path}: matrix contains invalid values")
    if not np.allclose(matrix, matrix.T, rtol=1e-5, atol=1e-8):
        raise ValueError(f"{path}: structural matrix is not symmetric")
    np.fill_diagonal(matrix, 0)
    return matrix


def _navigation_efficiency(weights, edge_lengths, coordinates):
    n = weights.shape[0]
    physical = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    efficiency = np.zeros((n, n), dtype=float)
    successes = np.zeros((n, n), dtype=bool)
    for source in range(n):
        for target in range(n):
            if source == target:
                successes[source, target] = True
                continue
            current, visited, total = source, {source}, 0.0
            while current != target:
                neighbors = np.flatnonzero(weights[current] > 0)
                if neighbors.size == 0:
                    break
                next_node = int(neighbors[np.argmin(physical[neighbors, target])])
                if next_node in visited:
                    break
                total += edge_lengths[current, next_node]
                current = next_node
                visited.add(current)
            if current == target and total > 0:
                successes[source, target] = True
                efficiency[source, target] = 1.0 / total
    return efficiency, successes


def cmd_structural_communication(args):
    manifest = _read_manifest(
        args.manifest, ("subject", "visit", "weights", "lengths", "coordinates")
    )
    rows = []
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    for item in manifest.itertuples(index=False):
        weights = _square_matrix(item.weights)
        tract_lengths = _square_matrix(item.lengths)
        if tract_lengths.shape != weights.shape:
            raise ValueError(f"{item.subject}/{item.visit}: weight/length dimension mismatch")
        coordinates_frame = pd.read_csv(item.coordinates, sep=None, engine="python")
        if not {"x", "y", "z"} <= set(coordinates_frame.columns):
            raise ValueError(f"{item.coordinates}: need x, y, z columns")
        coordinates = coordinates_frame[["x", "y", "z"]].to_numpy(dtype=float)
        if coordinates.shape != (weights.shape[0], 3):
            raise ValueError(f"{item.coordinates}: coordinate/matrix dimension mismatch")

        positive = weights > 0
        weighted_cost = np.full(weights.shape, np.inf)
        weighted_cost[positive] = -np.log10(weights[positive] / (weights.max() + 1.0))
        np.fill_diagonal(weighted_cost, 0)
        path_length = shortest_path(weighted_cost, directed=False)
        path_efficiency = np.divide(
            1.0,
            path_length,
            out=np.zeros_like(path_length),
            where=np.isfinite(path_length) & (path_length > 0),
        )
        navigation, success = _navigation_efficiency(
            weights, np.where(positive, tract_lengths, np.inf), coordinates
        )
        upper = np.triu_indices_from(weights, k=1)
        connected = positive[upper]
        fc_r = np.nan
        functional_path = getattr(item, "functional", "")
        if isinstance(functional_path, str) and functional_path.strip():
            functional = _square_matrix(functional_path, allow_negative=True)
            if functional.shape != weights.shape:
                raise ValueError("Structural/functional matrix dimension mismatch")
            fc_r = stats.spearmanr(path_efficiency[upper], functional[upper]).statistic
        rows.append(
            (
                item.subject,
                item.visit,
                weights.shape[0],
                connected.mean(),
                weights[upper][connected].mean() if connected.any() else np.nan,
                np.mean(path_efficiency[upper]),
                np.mean(navigation[upper]),
                np.mean(success[upper]),
                fc_r,
            )
        )
        prefix = outdir / f"{_safe_name(item.subject)}.{_safe_name(item.visit)}"
        np.savetxt(str(prefix) + ".shortest_efficiency.csv", path_efficiency, delimiter=",")
        np.savetxt(str(prefix) + ".navigation_efficiency.csv", navigation, delimiter=",")
    output = outdir / "structural_communication_summary.tsv"
    pd.DataFrame(
        rows,
        columns=[
            "subject",
            "visit",
            "n_nodes",
            "density",
            "mean_connected_weight",
            "global_shortest_path_efficiency",
            "global_navigation_efficiency",
            "navigation_success_rate",
            "spearman_shortest_efficiency_vs_fc",
        ],
    ).to_csv(output, sep="\t", index=False)
    _record(output, "structural-communication", list(manifest.weights) + list(manifest.lengths))
    print(f"Wrote communication metrics for {len(rows)} subject-visits")


def build_parser():
    parser = argparse.ArgumentParser(prog="assem-hcp")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory")
    p.add_argument("roots", nargs="+")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_inventory)
    p = sub.add_parser("find-copes")
    p.add_argument("root")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_find_copes)
    p = sub.add_parser("psc")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mean-scale", type=float, default=10000.0)
    p.set_defaults(func=cmd_psc)
    p = sub.add_parser("group-mean")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_group_mean)
    p = sub.add_parser("parcellate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_parcellate)
    p = sub.add_parser("rgb")
    p.add_argument("--manifest", required=True)
    p.add_argument("--contrasts", nargs=3, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--allow-surrogate-labels", action="store_true")
    p.set_defaults(func=cmd_rgb)
    p = sub.add_parser("connectivity")
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_connectivity)
    p = sub.add_parser("border-bins")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_border_bins)
    p = sub.add_parser("populate-simulation")
    p.add_argument("--values", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_populate_simulation)
    p = sub.add_parser("scene-files")
    p.add_argument("--scene", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_scene_files)
    p = sub.add_parser("extract-map")
    p.add_argument("--input", required=True)
    p.add_argument("--map-name")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_extract_map)
    p = sub.add_parser("roi-summary")
    p.add_argument("--manifest", required=True)
    p.add_argument("--rois", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_roi_summary)
    p = sub.add_parser("gradient-project")
    p.add_argument("--manifest", required=True)
    p.add_argument("--gradients", required=True)
    p.add_argument("--mask")
    p.add_argument("--mask-map")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_gradient_project)
    p = sub.add_parser("behavior-assoc")
    p.add_argument("--neural", required=True)
    p.add_argument("--neural-column", default="value")
    p.add_argument("--behavior", required=True)
    p.add_argument("--behavior-columns", nargs="+", required=True)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_behavior_assoc)
    p = sub.add_parser("residual-connectivity")
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--highpass-dct", type=float, default=0)
    p.set_defaults(func=cmd_residual_connectivity)
    p = sub.add_parser("roi-contrast")
    p.add_argument("--input", required=True)
    p.add_argument("--positive", required=True)
    p.add_argument("--negative", nargs="+", required=True)
    p.add_argument("--value-column", default="mean")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_roi_contrast)
    p = sub.add_parser("edge-score")
    p.add_argument("--edges", required=True)
    p.add_argument("--nodes", required=True)
    p.add_argument("--source-group", required=True)
    p.add_argument("--target-group", required=True)
    p.add_argument("--value-column", default="fisher_z")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_edge_score)
    p = sub.add_parser("longitudinal-model")
    p.add_argument("--input", required=True)
    p.add_argument("--subject", default="subject")
    p.add_argument("--visit", default="visit")
    p.add_argument("--age", default="age")
    p.add_argument(
        "--time",
        help="Optional elapsed-time column; use AABC days_from_V1 to avoid age_open truncation",
    )
    p.add_argument("--time-units-per-year", type=float, default=365.25)
    p.add_argument("--outcome", required=True)
    p.add_argument("--covariates", nargs="*", default=[])
    p.add_argument("--minimum-subjects", type=int, default=30)
    p.add_argument("--random-slope", action="store_true")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_longitudinal_model)
    p = sub.add_parser("structural-communication")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_structural_communication)
    return parser


def main():
    try:
        args = build_parser().parse_args()
        args.func(args)
    except (ValueError, TypeError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
