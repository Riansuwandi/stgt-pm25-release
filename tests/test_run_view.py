import json
import re

import pytest

from stgt.run_view import (
    DIAGRAMS, METRICS, _legend_text, _stem, best_point, comma, load_curve, mean_curve, seed_best, tr,
)


def test_load_curve_and_best_epoch(tmp_path):
    rows = [
        {"epoch": 1, "val_macro_mae": 4.2},
        {"epoch": 2, "val_macro_mae": 4.0},
        {"epoch": 3, "val_macro_mae": 4.1},
    ]
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    epochs, values = load_curve(tmp_path)

    assert epochs == [1, 2, 3]
    assert best_point(epochs, values) == (2, 4.0)


def test_load_curve_train_loss_column(tmp_path):
    rows = [{"epoch": 1, "train_loss": 0.2, "val_macro_mae": 4.2}, {"epoch": 2, "train_loss": 0.1, "val_macro_mae": 4.3}]
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    assert load_curve(tmp_path, METRICS["loss"].key) == ([1, 2], [0.2, 0.1])


def test_legend_val_uses_best_loss_uses_final():
    epochs, values = [1, 2, 3], [0.3, 0.2, 0.1]

    assert _legend_text(METRICS["val"], "a", epochs, values, 2) == "a: best 0.200 (epoch 2)"
    assert _legend_text(METRICS["loss"], "a", epochs, values, 2) == "a: final 0.100 (epoch 3)"


def test_decimal_comma():
    assert comma(4.0653, lang="id") == "4,065"
    assert comma(4.0, 1, lang="id") == "4,0"


def test_each_phase2_diagram_has_reference():
    for diagram in DIAGRAMS["2"]:
        assert diagram.baseline in [run for _, run in diagram.series]


def _write_seed(root, group, curves):
    for s, values in enumerate(curves):
        run = root / f"{group}_s{s}"
        run.mkdir()
        rows = [{"epoch": i + 1, "val_macro_mae": v} for i, v in enumerate(values)]
        (run / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_mean_curve_truncated_to_shortest_seed(tmp_path):
    _write_seed(tmp_path, "a", [[4.0, 3.0, 9.0], [5.0, 4.0], [6.0, 5.0, 9.0, 9.0]])

    assert mean_curve(tmp_path, "a") == ([1, 2], [5.0, 4.0])


def test_seed_best_uses_each_seed_best_including_after_truncation(tmp_path):
    _write_seed(tmp_path, "a", [[4.0, 3.0], [5.0, 4.0], [6.0, 5.5, 2.0]])

    mean, sd = seed_best(tmp_path, "a")

    assert mean == pytest.approx(3.0)
    assert sd == pytest.approx(1.0)


def test_seed_legend_uses_mean_and_std():
    assert _legend_text(METRICS["val"], "a", [1], [4.0], 1, (3.9503, 0.0128)) == "a: 3.950 ± 0.013"
    assert _legend_text(METRICS["val"], "a", [1], [4.0], 1, (3.9503, 0.0128), "id") == "a: 3,950 ± 0,013"


def test_each_phase3_diagram_has_final_config_and_enough_linestyles():
    for diagram in DIAGRAMS["3"]:
        assert diagram.seeded
        assert diagram.baseline in [g for _, g in diagram.series]
        assert len(diagram.series) <= 6


def test_every_diagram_text_has_english_version():
    texts = [d.title for ds in DIAGRAMS.values() for d in ds]
    texts += [label for ds in DIAGRAMS.values() for d in ds for label, _ in d.series]
    leftover = [t for t in texts if re.search(r"\d,\d|\b(?:awal|spasial|Bobot|Tanpa|Dengan|Ablasi|saja)\b", tr(t, "en"))]

    assert leftover == []


def test_english_legend_uses_decimal_point():
    epochs, values = [1, 2], [0.3, 0.2]

    assert _legend_text(METRICS["val"], "0,3", epochs, values, 2, lang="en") == "0.3: best 0.200 (epoch 2)"
    assert _legend_text(METRICS["loss"], "a", epochs, values, 2, lang="en") == "a: final 0.200 (epoch 2)"


def test_english_file_names_have_no_indonesian_words():
    for diagram in [d for ds in DIAGRAMS.values() for d in ds]:
        assert not re.search("fase|jumlah|ablasi", _stem(diagram.name, "en"))
        assert _stem(diagram.name, "id") == diagram.name


def test_diagram_names_unique():
    names = [d.name for ds in DIAGRAMS.values() for d in ds]
    assert len(names) == len(set(names))
