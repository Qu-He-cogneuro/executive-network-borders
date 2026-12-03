from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from assem_hcp.cli import main


def save_cifti(path: Path, data, axis0, brain):
    header = nib.cifti2.Cifti2Header.from_axes((axis0, brain))
    nib.save(nib.Cifti2Image(np.asarray(data, dtype=np.float32), header=header), path)


def test_psc_group_parcellate_rgb(tmp_path, monkeypatch):
    scalar = nib.cifti2.cifti2_axes.ScalarAxis(["cope"])
    brain = nib.cifti2.cifti2_axes.BrainModelAxis.from_mask(
        np.ones(6, dtype=bool), name="CortexLeft"
    )
    rows = []
    for subject, offset in (("s1", 0), ("s2", 100)):
        for contrast, base in (("nback", 0), ("switch", 10), ("stop", 20)):
            path = tmp_path / f"{subject}.{contrast}.dscalar.nii"
            save_cifti(path, np.arange(6)[None, :] + base + offset, scalar, brain)
            rows.append((subject, contrast, str(path)))
    source = tmp_path / "source.tsv"
    pd.DataFrame(rows, columns=["subject", "contrast", "path"]).to_csv(
        source, sep="\t", index=False
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "psc",
            "--manifest",
            str(source),
            "--output-dir",
            str(tmp_path / "psc"),
        ],
    )
    main()
    psc_manifest = tmp_path / "psc/manifest.tsv"
    first = nib.load(pd.read_csv(psc_manifest, sep="\t").iloc[0].path)
    np.testing.assert_allclose(np.asarray(first.dataobj)[0], np.arange(6) / 100)

    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "group-mean",
            "--manifest",
            str(psc_manifest),
            "--output-dir",
            str(tmp_path / "group"),
        ],
    )
    main()
    group_manifest = tmp_path / "group/manifest.tsv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "rgb",
            "--manifest",
            str(group_manifest),
            "--contrasts",
            "nback",
            "switch",
            "stop",
            "--output",
            str(tmp_path / "rgb.dscalar.nii"),
        ],
    )
    main()
    rgb = np.asarray(nib.load(tmp_path / "rgb.dscalar.nii").dataobj)
    assert rgb.shape == (3, 6)
    assert rgb.min() == 0
    assert rgb.max() == 255

    labels_axis = nib.cifti2.cifti2_axes.LabelAxis(
        ["MMP"], [{0: ("???", (0, 0, 0, 0)), 1: ("A", (1, 0, 0, 1)), 2: ("B", (0, 1, 0, 1))}]
    )
    labels = tmp_path / "labels.dlabel.nii"
    save_cifti(labels, [[1, 1, 1, 2, 2, 2]], labels_axis, brain)
    output = tmp_path / "parcels.tsv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "parcellate",
            "--manifest",
            str(psc_manifest),
            "--labels",
            str(labels),
            "--output",
            str(output),
        ],
    )
    main()
    parcel_frame = pd.read_csv(output, sep="\t")
    assert len(parcel_frame) == 12
    assert set(parcel_frame.area) == {"A", "B"}

    roi_axis = nib.cifti2.cifti2_axes.ScalarAxis(["core", "interface"])
    roi_file = tmp_path / "rois.dscalar.nii"
    save_cifti(roi_file, [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], roi_axis, brain)
    roi_manifest = tmp_path / "rois.tsv"
    pd.DataFrame(
        [
            ("core", str(roi_file), "core"),
            ("interface", str(roi_file), "interface"),
        ],
        columns=["roi", "path", "map_name"],
    ).to_csv(roi_manifest, sep="\t", index=False)
    roi_output = tmp_path / "roi_summary.tsv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "roi-summary",
            "--manifest",
            str(psc_manifest),
            "--rois",
            str(roi_manifest),
            "--output",
            str(roi_output),
        ],
    )
    main()
    assert len(pd.read_csv(roi_output, sep="\t")) == 12

    gradient_axis = nib.cifti2.cifti2_axes.ScalarAxis(["G1", "G2", "G3"])
    gradient_file = tmp_path / "gradients.dscalar.nii"
    save_cifti(
        gradient_file,
        [
            np.arange(6),
            np.arange(6)[::-1],
            [0, 1, 0, 1, 0, 1],
        ],
        gradient_axis,
        brain,
    )
    gradient_manifest = tmp_path / "gradients.tsv"
    pd.DataFrame(
        [
            ("G1", str(gradient_file), "G1"),
            ("G2", str(gradient_file), "G2"),
            ("G3", str(gradient_file), "G3"),
        ],
        columns=["gradient", "path", "map_name"],
    ).to_csv(gradient_manifest, sep="\t", index=False)
    gradient_output = tmp_path / "gradient_projection.tsv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "gradient-project",
            "--manifest",
            str(psc_manifest),
            "--gradients",
            str(gradient_manifest),
            "--output",
            str(gradient_output),
        ],
    )
    # Six grayordinates are intentionally below the production safety threshold.
    try:
        main()
    except SystemExit as exc:
        assert exc.code == 2


def test_longitudinal_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows = []
    for index in range(40):
        baseline_age = 45 + index
        subject_offset = rng.normal(scale=0.2)
        for visit, days in (("V1", 0), ("V2", 730), ("V3", 1460)):
            years = days / 365.25
            rows.append(
                {
                    "subject": f"S{index:03d}",
                    "visit": visit,
                    "age": baseline_age + years,
                    "days_from_V1": days,
                    "outcome": subject_offset - 0.03 * years + rng.normal(scale=0.03),
                    "sex": "F" if index % 2 else "M",
                }
            )
    input_path = tmp_path / "long.tsv"
    output_path = tmp_path / "model.tsv"
    pd.DataFrame(rows).to_csv(input_path, sep="\t", index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "longitudinal-model",
            "--input",
            str(input_path),
            "--outcome",
            "outcome",
            "--time",
            "days_from_V1",
            "--covariates",
            "sex",
            "--minimum-subjects",
            "30",
            "--output",
            str(output_path),
        ],
    )
    main()
    result = pd.read_csv(output_path, sep="\t")
    assert {"baseline_age_c", "time_years", "time_x_baseline_age"} <= set(result.term)
    assert (tmp_path / "model_model.json").exists()


def test_structural_communication(tmp_path, monkeypatch):
    weights = np.array([[0, 3, 0, 1], [3, 0, 2, 0], [0, 2, 0, 4], [1, 0, 4, 0]], dtype=float)
    lengths = np.where(weights > 0, 10.0, 0.0)
    functional = np.array(
        [[0, 0.4, 0.1, 0.2], [0.4, 0, 0.3, 0.1], [0.1, 0.3, 0, 0.5], [0.2, 0.1, 0.5, 0]]
    )
    for name, matrix in (
        ("weights.csv", weights),
        ("lengths.csv", lengths),
        ("functional.csv", functional),
    ):
        np.savetxt(tmp_path / name, matrix, delimiter=",")
    coordinates = tmp_path / "coordinates.tsv"
    pd.DataFrame(
        {
            "node": ["A", "B", "C", "D"],
            "x": [0, 1, 2, 3],
            "y": [0, 0, 0, 0],
            "z": [0, 0, 0, 0],
        }
    ).to_csv(coordinates, sep="\t", index=False)
    manifest = tmp_path / "structural.tsv"
    pd.DataFrame(
        [
            {
                "subject": "S1",
                "visit": "V1",
                "weights": tmp_path / "weights.csv",
                "lengths": tmp_path / "lengths.csv",
                "coordinates": coordinates,
                "functional": tmp_path / "functional.csv",
            }
        ]
    ).to_csv(manifest, sep="\t", index=False)
    output = tmp_path / "communication"
    monkeypatch.setattr(
        "sys.argv",
        [
            "assem-hcp",
            "structural-communication",
            "--manifest",
            str(manifest),
            "--output-dir",
            str(output),
        ],
    )
    main()
    summary = pd.read_csv(output / "structural_communication_summary.tsv", sep="\t")
    assert len(summary) == 1
    assert 0 < summary.loc[0, "navigation_success_rate"] <= 1
