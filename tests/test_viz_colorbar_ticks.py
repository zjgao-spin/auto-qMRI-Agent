"""Official colorbar tick steps and label formats for map comparison figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from auto_qmri.viz import (
    _error_tick_labels,
    _error_tick_values,
    _figure_height,
    _sequential_tick_labels,
    _sequential_tick_values,
)


def test_t1_truth_ticks_and_labels() -> None:
    ticks = _sequential_tick_values("T1 [s]", 0.0, 3.8)
    labels = _sequential_tick_labels("T1 [s]", ticks)
    assert ticks == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    assert labels == ["0.0", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0"]


def test_t1_error_sparse_integers() -> None:
    ticks = _error_tick_values("T1 [s]")
    labels = _error_tick_labels("T1 [s]", ticks)
    assert ticks == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert labels == ["−2", "−1", "0", "1", "2"]


def test_t2_error_two_decimals() -> None:
    ticks = _error_tick_values("T2 [s]")
    labels = _error_tick_labels("T2 [s]", ticks)
    assert 0.0 in ticks
    assert labels[3] == "0.00"


def test_mtr_and_mtsat_sequential_endpoints() -> None:
    mtr = _sequential_tick_values("MTR [%]", 1.0, 34.0)
    assert mtr[-1] == 35.0
    mtsat = _sequential_tick_values("MTsat [%]", 0.25, 1.75)
    labels = _sequential_tick_labels("MTsat [%]", mtsat)
    assert mtsat[-1] == 1.75
    assert labels[-1] == "1.75"
    assert "1.50" in labels


def test_qmt_f_three_decimal_steps() -> None:
    ticks = _sequential_tick_values("qMT F", 0.0, 0.15)
    labels = _sequential_tick_labels("qMT F", ticks)
    assert labels[0] == "0.000"
    assert labels[-1] == "0.150"
    assert labels[1] == "0.025"


def test_qmt_f_error_two_decimals() -> None:
    ticks = _error_tick_values("qMT F")
    labels = _error_tick_labels("qMT F", ticks)
    assert labels == ["−0.06", "−0.04", "−0.02", "0.00", "0.02", "0.04", "0.06"]


def test_qmt_kr_error_integer_tick_labels() -> None:
    ticks = _error_tick_values("qMT kr [1/s]")
    labels = _error_tick_labels("qMT kr [1/s]", ticks)
    assert labels == ["−10", "−5", "0", "5", "10"]


def test_qmt_figure_caption_three_lines() -> None:
    from auto_qmri.viz import QMT_FIGURE_CAPTION

    lines = [ln for ln in QMT_FIGURE_CAPTION.strip().split("\n") if ln.strip()]
    assert len(lines) == 3
    assert "F ±0.060" in lines[2]


def test_qmt_caption_line_step_is_readable_fraction() -> None:
    from auto_qmri.viz import _QMT_CAPTION_LINE_STEP_IN, _figure_height

    fig_h = _figure_height(3, "qmt", legend=True, caption=True)
    step_frac = _QMT_CAPTION_LINE_STEP_IN / fig_h
    assert step_frac > 0.012


def test_figure_height_qmt_smaller_extra_than_maps() -> None:
    maps_h = _figure_height(6, "maps", legend=True, caption=True)
    qmt_h = _figure_height(3, "qmt", legend=True, caption=True)
    assert maps_h > 16.8
    assert qmt_h < maps_h / 1.8
    assert qmt_h > 8.4