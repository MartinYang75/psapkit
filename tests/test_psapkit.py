from datetime import datetime, timedelta
from io import StringIO
import math
from pathlib import Path

import polars as pl
import pytest

from psapkit import (
    AbsorptionConfig, CANONICAL_FLAG_BITS, FlowCalibrationConfig, FlowSegment,
    ScreeningConfig, VIRKKULA2010_PARAMS, aggregate_meteo_hourly,
    apply_bond1999_correction, apply_virkkula2010_correction,
    build_integrated_hourly_dataset, compute_angstrom_exponents,
    compute_psap_absorption, compute_uv_wind,
    decode_flags_hex, decode_psap_hex, detect_rapid_transients, encode_flags_hex,
    interpolate_scattering_to_psap, process_l1_5_to_l2, process_l1_to_l1_5,
    process_raw_to_l1, run_psap_workflow,
)
from psapkit.absorption import MOD_40BIT
from psapkit.screening import TRANSIENT_DIAGNOSTIC_COLS


SAMPLE_DIR = Path(__file__).parents[1] / "examples" / "sample_data"
REAL_SAMPLES = (
    SAMPLE_DIR / "psap1_2013-01-01.raw",
    SAMPLE_DIR / "psap1_2015-01-01.ra5",
    SAMPLE_DIR / "psap1_2017-01-01.raw",
)


def test_hex_decode_and_bounds():
    decoded = decode_psap_hex("01,10,20,03,00")
    assert decoded["row_type"] == "BLUE"
    assert decoded["blue_ad_sample"] == 16


@pytest.mark.parametrize("path", REAL_SAMPLES, ids=lambda path: path.name)
def test_real_raw_samples_parse_to_l1(path):
    frame = process_raw_to_l1(path)
    assert frame.height == 1440
    assert frame["timestamp"].is_sorted()
    assert {"flow_lpm", "tr_green", "green_ad_sample"}.issubset(frame.columns)


def test_one_minute_assembly_from_memory():
    rows = []
    for second, payload in [(0, "00,00,100,20"), (1, "01,10,20,03,00"),
                            (2, "02,10,20,03,00"), (3, "03,10,20,03,00"),
                            (4, "04,00,10,20,30,40")]:
        rows.append(f'2020-01-01 00:00:{second:02d} x 1 1 1 0.9 0.9 0.9 1 x x x "{payload}"')
    frame = process_raw_to_l1(StringIO("\n".join(rows)))
    assert frame.height == 1
    assert frame["blue_ad_sample"][0] == 16


def l1_frame(n=20):
    timestamps = [datetime(2020, 1, 1) + timedelta(minutes=i) for i in range(n)]
    data = {"timestamp": timestamps, "flow_lpm": [1.] * n, "tr_blue": [.95-i*.001 for i in range(n)],
            "tr_green": [.95-i*.001 for i in range(n)], "tr_red": [.95-i*.001 for i in range(n)]}
    for band in ("blue", "green", "red"):
        data[f"{band}_ad_sample"] = [100000-i*200 for i in range(n)]
        data[f"{band}_ad_ref"] = [100000] * n
    return pl.DataFrame(data)


def test_spot_absorption_and_flow_calibration():
    output = process_l1_to_l1_5(l1_frame(), flow_config=FlowCalibrationConfig.disabled(), resolution="1m")
    assert "spot_id" in output.columns
    assert "tr_recomputed_green" in output.columns
    assert "sigma_0_green" in output.columns
    custom = FlowCalibrationConfig(segments=(FlowSegment(datetime(2019, 1, 1), 1., 0.),))
    calibrated = process_l1_to_l1_5(l1_frame(), flow_config=custom, resolution="1m")
    assert calibrated["fq"][1] == pytest.approx(1.)


def test_flow_regime_and_q_corrected_alias_and_screen_flag():
    raw = l1_frame(4).with_columns(pl.Series("flow_lpm", [1.0, .8, .6, 1.0]))
    default_gt05 = FlowCalibrationConfig.dome_c_default(regime="gt05")
    default_all = FlowCalibrationConfig.dome_c_default(regime="all")
    assert default_gt05.regime == "gt05"
    assert default_all.regime == "all"
    calibrated = process_l1_to_l1_5(raw, flow_config=default_all, resolution="1m")
    assert "flow_lpm_q_corrected" in calibrated.columns
    flagged = process_l1_5_to_l2(calibrated, config=ScreeningConfig(min_flow_lpm=.9, enable_transient_screening=False))
    assert flagged["flag_low_flow"].any()


def test_l2_without_and_with_meteo():
    stage = process_l1_to_l1_5(l1_frame(), flow_config=FlowCalibrationConfig.disabled(), resolution="1m")
    without = process_l1_5_to_l2(stage)
    assert not without["flag_wind_contam"].any()
    meteo = pl.DataFrame({"timestamp": stage["timestamp"], "wind_direction": [50.] * stage.height,
                          "wind_speed": [4.] * stage.height})
    with_meteo = process_l1_5_to_l2(stage, meteo_df=meteo)
    assert with_meteo["flag_wind_contam"].all()


@pytest.mark.parametrize("length", [12, 96, 900])
def test_multiscale_transients_stable_short_and_long(length):
    timestamps = [datetime(2021, 1, 1) + timedelta(hours=i) for i in range(length)]
    values = [0.01 + (0.001 if i % 17 == 0 else 0.) for i in range(length)]
    candidates = [True] * length
    if length > 30:
        for i in range(20, min(25, length)):
            candidates[i] = False
        if length > 40:
            values[min(30, length - 1)] = 0.05
    frame = pl.DataFrame({"timestamp": timestamps, "sigma_b1999_nsc_green": values,
                          "flag_base_candidate": candidates})
    result = detect_rapid_transients(frame)
    assert result.height == length
    assert "flag_rapid_transient" in result.columns
    for col in TRANSIENT_DIAGNOSTIC_COLS:
        assert col not in result.columns
    assert result["flag_rapid_transient"].null_count() == 0

    with_diag = detect_rapid_transients(frame, include_diagnostics=True)
    for col in (*TRANSIENT_DIAGNOSTIC_COLS, "flag_rapid_transient"):
        assert col in with_diag.columns


def test_transient_detector_configurable_windows_and_small_iforest_fallback():
    frame = pl.DataFrame({
        "timestamp": [datetime(2022, 1, 1) + timedelta(hours=i) for i in range(5)],
        "sigma_0_green": [0.01, 0.01, 0.03, 0.01, 0.01],
        "flag_base_candidate": [True] * 5,
    })
    cfg = ScreeningConfig(hampel_windows=(3, 5, 7), hampel_min_samples=(1, 2, 2), iforest_min_samples=8)
    result = detect_rapid_transients(frame, cfg)
    assert result.height == 5
    assert result["flag_rapid_transient"].dtype == pl.Boolean


def test_real_sample_hourly_count_inversion():
    frame = process_raw_to_l1(REAL_SAMPLES[0])
    hourly = compute_psap_absorption(frame, resolution="1h")
    assert hourly.height == 24
    assert hourly["n_valid"].max() >= 30
    assert hourly["sigma_0_green"].drop_nulls().len() >= 20


def test_hourly_absorption_uses_integrated_counts_and_wraparound():
    start = datetime(2022, 1, 1)
    n = 180
    timestamps = [start + timedelta(minutes=i) for i in range(n)]
    sample = [(MOD_40BIT - 3000 + i * 100) % MOD_40BIT for i in range(n)]
    ref = [(MOD_40BIT - 6000 + i * 200) % MOD_40BIT for i in range(n)]
    data = {"timestamp": timestamps, "flow_lpm": [1.] * n, "tr_blue": [.95] * n,
            "tr_green": [.95] * n, "tr_red": [.95] * n}
    for band in ("blue", "green", "red"):
        data[f"{band}_ad_sample"] = sample
        data[f"{band}_ad_ref"] = ref
    hourly = compute_psap_absorption(pl.DataFrame(data), resolution="1h")
    assert hourly.height >= 2
    assert hourly["n_valid"].max() >= 30
    assert hourly["sigma_0_green"].drop_nulls().len() > 0


def test_real_samples_hourly_outputs_have_one_day_each():
    for path in REAL_SAMPLES:
        hourly = compute_psap_absorption(process_raw_to_l1(path), resolution="1h")
        assert hourly.height == 24, path.name
        assert hourly["n_valid"].max() >= 30, path.name


def test_workflow_end_to_end_three_raw_files(tmp_path):
    raw_lines = []
    packets = [(0, "00,00,100,20"), (1, "01,10,20,03,00"), (2, "02,10,20,03,00"),
               (3, "03,10,20,03,00"), (4, "04,00,10,20,30,40")]
    for minute in range(20):
        for second, payload in packets:
            raw_lines.append(f'2020-01-01 00:{minute:02d}:{second:02d} x 1 1 1 0.9 0.9 0.9 1 x x x "{payload}"')
    text = "\n".join(raw_lines)
    for index in range(3):
        (tmp_path / f"sample_{index}.raw").write_text(text, encoding="latin-1")
    result = run_psap_workflow(tmp_path, flow_config=FlowCalibrationConfig.disabled(), resolution="1m")
    assert result.l1.height == result.l1_5.height == result.l2.height == 20
    assert "flag_rapid_transient" in result.l2.columns


def test_workflow_end_to_end_filelike():
    raw = []
    for minute in range(4):
        for second, payload in [(0, "00,00,100,20"), (1, "01,10,20,03,00"),
                                (2, "02,10,20,03,00"), (3, "03,10,20,03,00"),
                                (4, "04,00,10,20,30,40")]:
            raw.append(f'2020-01-01 00:{minute:02d}:{second:02d} x 1 1 1 0.9 0.9 0.9 1 x x x "{payload}"')
    result = run_psap_workflow(StringIO("\n".join(raw)), flow_config=FlowCalibrationConfig.disabled(), resolution="1m")
    assert result.l1.height == 4
    assert "flag_clean_psap" in result.l2.columns


def test_dome_c_flow_calibration_all_three_periods():
    from psapkit.calibration import apply_flow_calibration

    test_times = [
        datetime(2013, 1, 1),
        datetime(2013, 11, 15),
        datetime(2015, 1, 1),
        datetime(2017, 1, 1),
        datetime(2020, 1, 1),
    ]
    df = pl.DataFrame({
        "timestamp": test_times,
        "flow_lpm": [1.0, 1.0, 1.0, 1.0, 1.0],
        "sigma_0_green": [0.1] * 5,
        "sigma_b1999_nsc_green": [0.05] * 5,
        "sigma_b1999_green": [0.04] * 5,
        "sigma_v2010_green": [0.03] * 5,
    })
    cfg_gt05 = FlowCalibrationConfig.dome_c_default("gt05")
    assert len(cfg_gt05.segments) == 4
    out = apply_flow_calibration(df, cfg_gt05)
    base = datetime(2007, 9, 29)
    p1_s0, p1_i0, p1_sd, p1_id = 0.996529, 0.254283, -8.460121e-5, -1.026721e-5
    p1_hold_s = p1_s0 + p1_sd * 2239.0
    p1_hold_i = p1_i0 + p1_id * 2239.0
    expected_q = []
    for ts, (s0, i0, sd, id_) in zip(
        test_times,
        [
            (p1_s0, p1_i0, p1_sd, p1_id),
            (p1_hold_s, p1_hold_i, 0.0, 0.0),
            (p1_hold_s, p1_hold_i, 0.0, 0.0),
            (0.257567, 0.553518, 1.776495e-4, -9.579547e-5),
            (0.822336, 0.133159, 2.030047e-5, -2.328770e-5),
        ],
    ):
        nd = (ts - base).total_seconds() / 86400.0
        expected_q.append((s0 + sd * nd) * 1.0 + (i0 + id_ * nd))
    # Segment 2 freezes flow calibration exactly at the Period 1 endpoint
    assert expected_q[1] == pytest.approx(expected_q[2])
    for i, eq in enumerate(expected_q):
        assert out["flow_lpm_q_corrected"][i] == pytest.approx(eq)
        assert out["fq"][i] == pytest.approx(1.0 / eq)
        assert out["sigma_0_green_q_corrected"][i] == pytest.approx(0.1 / eq)
        assert out["sigma_b1999_nsc_green_q_corrected"][i] == pytest.approx(0.05 / eq)
    assert "sigma_b1999_green_q_corrected" not in out.columns
    assert "sigma_v2010_green_q_corrected" not in out.columns

    # Non-positive raw flows safely fall back to fq == 1.0 with no inf/nan
    bad_flow = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        "flow_lpm": [-0.05, 0.0],
        "sigma_0_green": [0.1, 0.1],
    })
    bad_out = apply_flow_calibration(bad_flow, cfg_gt05)
    assert bad_out["fq"].to_list() == pytest.approx([1.0, 1.0])
    assert all(math.isfinite(v) for v in bad_out["sigma_0_green_q_corrected"].to_list())


def test_l1_5_bond1999_and_clean_background_subset():
    result = run_psap_workflow(REAL_SAMPLES[0])
    assert result.l1_5.height == 24
    assert result.l1_5["fq"].drop_nulls().to_list() == pytest.approx([1.0] * result.l1_5["fq"].drop_nulls().len())
    assert "sigma_b1999_nsc_green" in result.l1_5.columns
    assert "sigma_b1999_green" not in result.l1_5.columns
    assert "flag_has_psap" in result.l2.columns
    assert "flag_spike_10m" in result.l2.columns
    # flag_clean_psap must always be a subset of flag_has_psap & ~flag_wind_contam & ~flag_tr_low
    invalid_clean = result.l2.filter(
        pl.col("flag_clean_psap") & (~(pl.col("flag_has_psap") & (~pl.col("flag_wind_contam")) & (~pl.col("flag_tr_low"))))
    )
    assert invalid_clean.height == 0

    cal_result = run_psap_workflow(REAL_SAMPLES[0], flow_config=FlowCalibrationConfig.dome_c_default())
    idx = cal_result.l1_5["sigma_0_green_q_corrected"].is_not_null()
    s0_cal = cal_result.l1_5.filter(idx)["sigma_0_green_q_corrected"][0]
    tr_g = cal_result.l1_5.filter(idx)["tr_recomputed_green"][0]
    nsc_g = cal_result.l1_5.filter(idx)["sigma_b1999_nsc_green"][0]
    assert nsc_g == pytest.approx(s0_cal / (1.5557 * tr_g + 1.0227))


def test_default_spot_area_dome_c_preset_and_hourly_default():
    assert AbsorptionConfig().spot_area_mm2 == pytest.approx(17.81)
    assert AbsorptionConfig.dome_c_default().spot_area_mm2 == pytest.approx(18.9)

    l1 = process_raw_to_l1(REAL_SAMPLES[0])
    hourly_default = compute_psap_absorption(l1)
    assert hourly_default.height == 24

    l15_default = process_l1_to_l1_5(l1)
    l15_manual = process_l1_to_l1_5(l1, spot_area_mm2=18.9)
    l15_preset = process_l1_to_l1_5(l1, absorption_config=AbsorptionConfig.dome_c_default())
    assert l15_default.height == l15_manual.height == l15_preset.height == 24

    ratio = (l15_manual["sigma_0_green"] / l15_default["sigma_0_green"]).drop_nulls()
    assert all(val == pytest.approx(18.9 / 17.81) for val in ratio.to_list())
    assert l15_manual["sigma_0_green"].drop_nulls().to_list() == pytest.approx(
        l15_preset["sigma_0_green"].drop_nulls().to_list()
    )

    wf_default = run_psap_workflow(REAL_SAMPLES[0], spot_area_mm2=18.9)
    assert wf_default.l1_5.height == 24
    assert wf_default.l1_5["sigma_0_green"].drop_nulls().to_list() == pytest.approx(
        l15_preset["sigma_0_green"].drop_nulls().to_list()
    )


def test_interpolate_scattering_preserves_original_wavelengths():
    # Row 0: normal 3-band L2 -> 450 uses (450,525), 525 & 635 use (525,635)
    # Row 1: negative (450,525) SAE (~ -0.906) and extreme (525,635) SAE (~ 9.20) test clamp_sae
    # Row 2: negative sca_450 falls back to default_sae=1.3 while preserving negative noise
    # Row 3: negative sca_525 -> 525 & 635 fall back to pairwise(450,635), 450 uses pairwise(450,635)
    # Row 4: negative sca_635 -> 525 falls back to pairwise(450,525), 635 preserves negative with default_sae
    # Decoy pre-truncation / pre-computed SAE columns must be completely ignored.
    df = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1, h) for h in range(5)],
        "SCA450_L2": [10.0, 10.0, -0.5, 10.0, 10.0],
        "SCA525_L2": [8.0, 11.5, 5.0, -0.2, 8.0],
        "SCA635_L2": [6.0, 2.0, 4.0, 6.0, -0.1],
        "BSC450_L2": [1.2, 2.4, 0.1, 1.0, 1.0],
        "BSC525_L2": [1.0, 2.0, 0.5, 0.2, 0.8],
        "BSC635_L2": [0.8, 1.6, 0.3, 0.6, 0.1],
        "sae_eff_450": [99.0, 99.0, 99.0, 99.0, 99.0],
        "sae_eff_525": [-50.0, -50.0, -50.0, -50.0, -50.0],
        "sae_eff_635": [25.0, 25.0, 25.0, 25.0, 25.0],
        "SAE_L2_450_635": [10.0] * 5,
        "SAE": [10.0] * 5,
    })
    out = interpolate_scattering_to_psap(df, clamp_sae=(0.0, 2.0), default_sae=1.3)
    for col in ("sca_450", "sca_525", "sca_635", "bsc_450", "bsc_525", "bsc_635", "sca_467_interp", "sca_530_interp", "sca_660_interp"):
        assert col in out.columns

    sae_450_525_r0 = -math.log(10.0 / 8.0) / math.log(450.0 / 525.0)
    sae_525_635_r0 = -math.log(8.0 / 6.0) / math.log(525.0 / 635.0)
    assert out["sca_467_interp"][0] == pytest.approx(10.0 * (467.0 / 450.0) ** (-sae_450_525_r0))
    assert out["sca_530_interp"][0] == pytest.approx(8.0 * (530.0 / 525.0) ** (-sae_525_635_r0))
    assert out["sca_660_interp"][0] == pytest.approx(6.0 * (660.0 / 635.0) ** (-sae_525_635_r0))

    # Row 1: explicit clamp_sae=(0.0, 2.0) clamps negative (450,525) to 0.0 and high (525,635) to 2.0
    assert out["sca_467_interp"][1] == pytest.approx(10.0)
    assert out["sca_530_interp"][1] == pytest.approx(11.5 * (530.0 / 525.0) ** (-2.0))
    assert out["sca_660_interp"][1] == pytest.approx(2.0 * (660.0 / 635.0) ** (-2.0))

    # Row 2: negative sca_450 ignores decoy sae_eff_450=99 and falls back to default_sae=1.3
    sae_525_635_r2 = -math.log(5.0 / 4.0) / math.log(525.0 / 635.0)
    assert out["sca_467_interp"][2] == pytest.approx(-0.5 * (467.0 / 450.0) ** (-1.3))
    assert out["sca_530_interp"][2] == pytest.approx(5.0 * (530.0 / 525.0) ** (-sae_525_635_r2))

    # Row 3: sca_525 <= 0 -> 450, 525, 635 all fall back to pairwise(450, 635)
    sae_450_635_r3 = -math.log(10.0 / 6.0) / math.log(450.0 / 635.0)
    assert out["sca_467_interp"][3] == pytest.approx(10.0 * (467.0 / 450.0) ** (-sae_450_635_r3))
    assert out["sca_530_interp"][3] == pytest.approx(-0.2 * (530.0 / 525.0) ** (-sae_450_635_r3))
    assert out["sca_660_interp"][3] == pytest.approx(6.0 * (660.0 / 635.0) ** (-sae_450_635_r3))

    # Row 4: sca_635 <= 0 -> 525 falls back to pairwise(450, 525), 635 falls back to default_sae=1.3
    assert out["sca_530_interp"][4] == pytest.approx(8.0 * (530.0 / 525.0) ** (-sae_450_525_r0))
    assert out["sca_660_interp"][4] == pytest.approx(-0.1 * (660.0 / 635.0) ** (-1.3))

    # Default clamp_sae=(-1.0, 3.0) preserves negative (450,525) SAE and clamps high (525,635) to 3.0
    out_default = interpolate_scattering_to_psap(df)
    sae_450_525_r1 = -math.log(10.0 / 11.5) / math.log(450.0 / 525.0)
    assert out_default["sca_467_interp"][1] == pytest.approx(10.0 * (467.0 / 450.0) ** (-sae_450_525_r1))
    assert out_default["sca_530_interp"][1] == pytest.approx(11.5 * (530.0 / 525.0) ** (-3.0))

    # Dropping decoy SAE columns produces bit-for-bit identical results
    out_no_decoy = interpolate_scattering_to_psap(df.drop(["sae_eff_450", "sae_eff_525", "sae_eff_635", "SAE_L2_450_635", "SAE"]))
    for c in ("sca_467_interp", "sca_530_interp", "sca_660_interp"):
        assert out_no_decoy[c].to_list() == pytest.approx(out_default[c].to_list())


def test_bond1999_with_and_without_scattering():
    df_no_sca = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1)],
        "tr_recomputed_blue": [0.9],
        "tr_recomputed_green": [0.8],
        "tr_recomputed_red": [0.85],
        "sigma_0_blue_q_corrected": [1.2],
        "sigma_0_green_q_corrected": [1.0],
        "sigma_0_red_q_corrected": [0.8],
    })
    out_nsc = apply_bond1999_correction(df_no_sca)
    assert "sigma_b1999_nsc_green" in out_nsc.columns
    assert "sigma_b1999_green" not in out_nsc.columns
    assert out_nsc["sigma_b1999_nsc_green"][0] == pytest.approx(1.0 / (1.5557 * 0.8 + 1.0227))

    df_with_sca = df_no_sca.vstack(pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 2)],
        "tr_recomputed_blue": [0.9, 0.9],
        "tr_recomputed_green": [0.8, 0.8],
        "tr_recomputed_red": [0.85, 0.85],
        "sigma_0_blue_q_corrected": [1.2, 1.2],
        "sigma_0_green_q_corrected": [1.0, 1.0],
        "sigma_0_red_q_corrected": [0.8, 0.8],
    })).with_columns([
        pl.Series("sca_467", [10.0, 0.0, None]),
        pl.Series("sca_530", [8.0, 0.0, None]),
        pl.Series("sca_660", [6.0, 0.0, None]),
    ])
    out_sc = apply_bond1999_correction(df_with_sca)
    expected_nsc = 1.0 / (1.5557 * 0.8 + 1.0227)
    expected_b = expected_nsc - 0.0164 * 8.0
    assert out_sc["sigma_b1999_green"][0] == pytest.approx(expected_b)
    assert out_sc["ssa_b1999_green"][0] == pytest.approx(8.0 / (8.0 + expected_b))
    assert out_sc["ssa_b1999_green"][1] is None
    assert out_sc["sigma_b1999_green"][2] is None
    assert out_sc["sigma_b1999_nsc_green"][2] == pytest.approx(expected_nsc)


def test_virkkula2010_five_param_iterative_convergence_and_null_sca():
    df = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1), datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 2)],
        "tr_recomputed_blue": [0.80, 0.80, 0.80],
        "tr_recomputed_green": [0.75, 0.75, 0.75],
        "tr_recomputed_red": [0.85, 0.85, 0.85],
        "sigma_0_blue_q_corrected": [2.0, 2.0, 2.0],
        "sigma_0_green_q_corrected": [1.5, 1.5, 1.5],
        "sigma_0_red_q_corrected": [1.0, 1.0, 1.0],
        "sca_467": [25.0, 0.0, None],
        "sca_530": [20.0, 0.0, None],
        "sca_660": [15.0, 0.0, None],
    })
    out_10 = apply_virkkula2010_correction(apply_bond1999_correction(df), AbsorptionConfig(v2010_max_iter=10))
    out_3 = apply_virkkula2010_correction(apply_bond1999_correction(df), AbsorptionConfig(v2010_max_iter=3))
    import math
    for band, sca_val, s0_val, tr_val in (("blue", 25.0, 2.0, 0.80), ("green", 20.0, 1.5, 0.75), ("red", 15.0, 1.0, 0.85)):
        sig10 = out_10[f"sigma_v2010_{band}"][0]
        sig3 = out_3[f"sigma_v2010_{band}"][0]
        assert abs(sig10 - sig3) < 1e-5
        w0 = sca_val / (sca_val + sig10)
        p = VIRKKULA2010_PARAMS[band]
        rhs = (p["k0"] + p["k1"] * (p["h0"] + p["h1"] * w0) * math.log(tr_val)) * s0_val - p["s"] * sca_val
        assert sig10 == pytest.approx(rhs, abs=1e-6)
        assert out_10[f"ssa_v2010_{band}"][0] == pytest.approx(w0)
        # Zero sca fallback still computes valid sigma_v2010 using omega0=0.95, ssa masked to null
        rhs_zero = (p["k0"] + p["k1"] * (p["h0"] + p["h1"] * 0.95) * math.log(tr_val)) * s0_val
        assert out_10[f"sigma_v2010_{band}"][1] == pytest.approx(rhs_zero, abs=1e-6)
        assert out_10[f"ssa_v2010_{band}"][1] is None
        # Null sca produces null sigma_v2010 and ssa_v2010 while preserving sigma_b1999_nsc
        assert out_10[f"sigma_v2010_{band}"][2] is None
        assert out_10[f"ssa_v2010_{band}"][2] is None
        assert out_10[f"sigma_b1999_nsc_{band}"][2] is not None


def test_wind_1m_vs_1h_epoch_sectors_and_pre_if_ordering():
    import math

    cfg = ScreeningConfig.dome_c_default()
    hours = [
        datetime(2013, 12, 31, 23, 0),
        datetime(2014, 1, 1, 0, 0),
        datetime(2014, 1, 1, 1, 0),
    ] + [datetime(2014, 1, 1, 2 + k, 0) for k in range(21)]
    ts_1m, ws_1m, wd_1m = [], [], []
    for h_idx, h_start in enumerate(hours):
        for m in range(60):
            ts_1m.append(h_start + timedelta(minutes=m))
            ws_1m.append(5.0)
            if h_idx in (0, 1):
                wd_1m.append(115.0)
            elif h_idx == 2:
                wd_1m.append(60.0 if m < 2 else 155.0)
            else:
                wd_1m.append(160.0)
    met_1m = compute_uv_wind(pl.DataFrame({"timestamp": ts_1m, "wind_speed": ws_1m, "wind_direction": wd_1m}))
    met_1h = aggregate_meteo_hourly(met_1m, wd_contam_sectors=cfg.wd_contam_sectors)

    psap_hourly = pl.DataFrame({
        "timestamp": hours,
        "flow_lpm": [1.0] * len(hours),
        "tr_recomputed_green": [0.95] * len(hours),
        "sigma_b1999_nsc_green": [0.50 if i == 2 else 0.01 + 0.0005 * (i % 3) for i in range(len(hours))],
    })
    l2_1m = process_l1_5_to_l2(psap_hourly, meteo_df=met_1h, config=cfg)
    assert l2_1m["flag_wd_contam_1m"][0] is False and l2_1m["flag_wd_contam_1h"][0] is False
    assert l2_1m["flag_wd_contam_1m"][1] is True and l2_1m["flag_wd_contam_1h"][1] is True
    assert l2_1m["flag_wd_contam_1m"][2] is True and l2_1m["flag_wd_contam_1h"][2] is False
    assert l2_1m["flag_wd_contam"][2] is True
    # Excluded before Isolation Forest runs
    assert l2_1m["flag_wind_contam"][2] is True
    assert l2_1m["flag_rapid_transient"][2] is False
    assert l2_1m["flag_clean_psap"][2] is False
    assert "flag_base_candidate" not in l2_1m.columns
    l2_1m_full = process_l1_5_to_l2(
        psap_hourly,
        meteo_df=met_1h,
        config=ScreeningConfig(wd_contam_sectors=cfg.wd_contam_sectors, compact_output=False),
    )
    assert l2_1m_full["flag_base_candidate"][2] is False
    for diag_col in TRANSIENT_DIAGNOSTIC_COLS:
        assert diag_col not in l2_1m.columns

    cfg_1h = ScreeningConfig(wd_contam_sectors=cfg.wd_contam_sectors, wd_contam_mode="1h")
    l2_1h = process_l1_5_to_l2(psap_hourly, meteo_df=met_1h, config=cfg_1h)
    assert l2_1h["flag_wd_contam_1m"][2] is True
    assert l2_1h["flag_wd_contam_1h"][2] is False
    assert l2_1h["flag_wd_contam"][2] is False
    assert not math.isnan(l2_1h["ws"][2])


def test_separate_blacklists_half_open_and_scope():
    hours = [datetime(2020, 1, 1, h, 0) for h in range(6)]
    df = pl.DataFrame({
        "timestamp": hours,
        "flow_lpm": [1.0] * 6,
        "tr_recomputed_green": [0.95] * 6,
        "sigma_0_green": [0.02] * 6,
        "sca_450": [10.0] * 6,
        "sca_525": [8.0] * 6,
        "sca_635": [6.0] * 6,
        "major_state": ["00", "00", "00", "00", "01", "00"],
    })
    psap_bl = pl.DataFrame({
        "start_time": [datetime(2020, 1, 1, 3, 0)],
        "end_time": [datetime(2020, 1, 1, 4, 0)],
        "scope": ["ambient_only"],
    })
    nephe_bl = pl.DataFrame({
        "start_time": [datetime(2020, 1, 1, 4, 0), datetime(2020, 1, 1, 5, 0)],
        "end_time": [datetime(2020, 1, 1, 5, 0), datetime(2020, 1, 1, 6, 0)],
        "scope": ["ambient_only", "all_including_cal"],
    })
    out = process_l1_5_to_l2(
        df,
        config=ScreeningConfig(
            psap_blacklist=psap_bl,
            nephe_blacklist=nephe_bl,
            enable_transient_screening=False,
        ),
    )
    # Half-open [03:00, 04:00) flags hour 3 only, leaving hours 2 and 4 False
    assert out["flag_psap_blacklist"].to_list() == [False, False, False, True, False, False]
    # Hour 4 has major_state='01' with scope='ambient_only' -> skipped; Hour 5 ambient -> flagged
    assert out["flag_nephe_blacklist"].to_list() == [False, False, False, False, False, True]
    assert out["flag_clean_nephe"][3] is True
    assert out["flag_clean_psap"][3] is False
    assert out["flag_clean_psap"][5] is True
    assert out["flag_clean_nephe"][5] is False


def test_flags_hex_roundtrip_and_zero_transient_diagnostics():
    assert ScreeningConfig().pack_flags_hex is False
    assert len(CANONICAL_FLAG_BITS) == 18
    assert len(set(CANONICAL_FLAG_BITS)) == 18

    row = {name: (name in {"flag_has_psap", "flag_has_nephe", "flag_has_meteo"}) for name in CANONICAL_FLAG_BITS}
    df = pl.DataFrame([row])
    encoded = encode_flags_hex(df, drop_bool_cols=True)
    assert encoded["qc_flags_hex"][0] == "00007"
    assert all(c not in encoded.columns for c in CANONICAL_FLAG_BITS)
    decoded_df = decode_flags_hex(encoded)
    decoded_series = decode_flags_hex(encoded["qc_flags_hex"])
    for name in CANONICAL_FLAG_BITS:
        expected = name in {"flag_has_psap", "flag_has_nephe", "flag_has_meteo"}
        assert decoded_df[name][0] is expected
        assert decoded_series[name][0] is expected

    # Missing flag columns (e.g., standalone PSAP without Nephe) & null booleans encode cleanly to False (0)
    partial_df = pl.DataFrame({
        "flag_has_psap": [True, None],
        "flag_has_meteo": [False, True],
        "flag_low_flow": [None, None],
    })
    partial_enc = encode_flags_hex(partial_df)
    partial_dec = decode_flags_hex(partial_enc["qc_flags_hex"])
    assert partial_dec["flag_has_psap"].to_list() == [True, False]
    assert partial_dec["flag_has_meteo"].to_list() == [False, True]
    assert partial_dec["flag_low_flow"].to_list() == [False, False]
    assert partial_dec["flag_clean_joint"].to_list() == [False, False]

    df_l15 = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1, h) for h in range(4)],
        "flow_lpm": [1.0] * 4,
        "tr_recomputed_green": [0.95] * 4,
        "sigma_0_green": [0.01] * 4,
    })
    # Default ScreeningConfig omits qc_flags_hex
    out_default = process_l1_5_to_l2(df_l15)
    assert "qc_flags_hex" not in out_default.columns

    # Standalone PSAP L2 hex packing & lossless roundtrip
    out_st_hex = process_l1_5_to_l2(df_l15, config=ScreeningConfig(pack_flags_hex=True))
    assert "qc_flags_hex" in out_st_hex.columns
    st_dec = decode_flags_hex(out_st_hex["qc_flags_hex"])
    for name in CANONICAL_FLAG_BITS:
        expected = out_st_hex[name].to_list() if name in out_st_hex.columns else [False] * 4
        assert st_dec[name].to_list() == expected

    out = process_l1_5_to_l2(df_l15, config=ScreeningConfig(pack_flags_hex=True, drop_packed_flags=True))
    assert "qc_flags_hex" in out.columns
    for c in (*TRANSIENT_DIAGNOSTIC_COLS, *CANONICAL_FLAG_BITS):
        assert c not in out.columns


def test_build_integrated_hourly_dataset_end_to_end():
    psap_df = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1, h) for h in range(4)],
        "spot_id": [1] * 4,
        "flow_lpm": [1.0] * 4,
        "flow_lpm_q_corrected": [1.02] * 4,
        "tr_recomputed_blue": [0.92] * 4,
        "tr_recomputed_green": [0.90] * 4,
        "tr_recomputed_red": [0.94] * 4,
        "sigma_0_blue": [0.045] * 4,
        "sigma_0_green": [0.036] * 4,
        "sigma_0_red": [0.027] * 4,
        "sigma_0_blue_q_corrected": [0.05] * 4,
        "sigma_0_green_q_corrected": [0.04] * 4,
        "sigma_0_red_q_corrected": [0.03] * 4,
    })
    nephe_df = pl.DataFrame({
        "date_time": [datetime(2020, 1, 1, h) for h in range(1, 5)],
        "SCA450_L2": [10.0, 10.0, 10.0, 10.0],
        "SCA525_L2": [8.0, 8.0, 8.0, 8.0],
        "SCA635_L2": [6.0, 6.0, 6.0, 6.0],
        "BSC450_L2": [1.0, 1.0, 1.0, 1.0],
        "BSC525_L2": [0.8, 0.8, 0.8, 0.8],
        "BSC635_L2": [0.6, 0.6, 0.6, 0.6],
        "sae_eff_450": [1.2] * 4,
        "sae_eff_525": [1.3] * 4,
        "sae_eff_635": [1.4] * 4,
        "RH_mean": [12.3, 45.6, 22.0, 31.5],
        "n_zero_rows": [0, 0, 200, 180],
        "n_span_rows": [0, 0, 0, 150],
        "l2_qc_flag": [0, 0, 0, 0],
        "flag_bsc_gt_sca": [False, False, False, False],
        "is_rayleigh_leak_suspect": [False, True, False, False],
    })
    meteo_df = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1, h) for h in range(5)],
        "ws": [5.0] * 5,
        "wd": [200.0] * 5,
        "temp": [-30.0] * 5,
        "pressure": [650.0] * 5,
        "has_wd_contam_1m": [False] * 5,
    })
    scr_cfg = ScreeningConfig(
        psap_blacklist=pl.DataFrame({"start_time": [datetime(2020, 1, 1, 1)], "end_time": [datetime(2020, 1, 1, 2)]}),
        nephe_blacklist=pl.DataFrame({"start_time": [datetime(2020, 1, 1, 2)], "end_time": [datetime(2020, 1, 1, 3)]}),
        enable_transient_screening=False,
    )
    out = build_integrated_hourly_dataset(psap_df, nephe_df=nephe_df, meteo_df=meteo_df, screening_config=scr_cfg)
    assert out.height == 5
    for col in (
        "timestamp", "sca_450", "sca_525", "sca_635", "bsc_450", "bsc_525", "bsc_635",
        "sca_467_interp", "sca_530_interp", "sca_660_interp",
        "sigma_b1999_nsc_green", "sigma_b1999_green",
        "sigma_v2010_green", "sae_450_635",
        "aae_b1999_nsc_467_660", "aae_b1999_467_660", "aae_v2010_467_660",
        "ws", "wd", "temp", "pressure", "aurora_rh",
        "flag_had_zero_check", "flag_had_span_check",
        "flag_clean_psap", "flag_clean_nephe", "flag_clean_joint",
    ):
        assert col in out.columns
    assert out.columns.index("sigma_0_blue") < out.columns.index("sigma_0_blue_q_corrected")
    for col in (*TRANSIENT_DIAGNOSTIC_COLS, "fq", "q_corrected", "flag_manual_blacklist", "date_time", "sae_450_525", "sae_525_635"):
        assert col not in out.columns
    assert not any("_24h" in c for c in out.columns)
    # Raw aurora_rh is preserved untouched & zero/span presence flags remain non-destructive
    assert out["aurora_rh"][0] is None
    assert out["aurora_rh"][1] == pytest.approx(12.3)
    assert out["aurora_rh"][2] == pytest.approx(45.6)
    assert out["aurora_rh"][4] == pytest.approx(31.5)
    assert out["flag_had_zero_check"].to_list() == [False, False, False, True, True]
    assert out["flag_had_span_check"].to_list() == [False, False, False, False, True]
    # Hour 0: PSAP only
    assert out["flag_has_psap"][0] is True and out["flag_has_nephe"][0] is False
    assert out["sigma_b1999_nsc_green"][0] is not None and out["sigma_v2010_green"][0] is None
    # Hour 1: PSAP blacklisted -> clean_nephe survives, clean_psap & clean_joint False
    assert out["flag_clean_psap"][1] is False and out["flag_clean_nephe"][1] is True and out["flag_clean_joint"][1] is False
    # Hour 2: Nephe blacklisted + rayleigh leak -> clean_psap survives, clean_nephe & clean_joint False
    assert out["flag_clean_psap"][2] is True and out["flag_clean_nephe"][2] is False and out["flag_clean_joint"][2] is False
    # Hour 3: Both clean -> clean_joint True even though flag_had_zero_check=True
    assert out["flag_clean_nephe"][3] is True and out["flag_clean_joint"][3] is True
    # Hour 4: Aurora only (clean even though flag_had_zero_check=True and flag_had_span_check=True)
    assert out["flag_has_psap"][4] is False and out["flag_has_nephe"][4] is True and out["flag_clean_nephe"][4] is True and out["flag_clean_joint"][4] is False
    assert "qc_flags_hex" not in out.columns

    # Integrated L2 roundtrip verification when pack_flags_hex=True
    out_hex = build_integrated_hourly_dataset(
        psap_df,
        nephe_df=nephe_df,
        meteo_df=meteo_df,
        screening_config=ScreeningConfig(
            psap_blacklist=scr_cfg.psap_blacklist,
            nephe_blacklist=scr_cfg.nephe_blacklist,
            enable_transient_screening=False,
            pack_flags_hex=True,
        ),
    )
    assert "qc_flags_hex" in out_hex.columns
    dec_int = decode_flags_hex(out_hex["qc_flags_hex"])
    for bit_col in CANONICAL_FLAG_BITS:
        assert bit_col in out_hex.columns
        assert dec_int[bit_col].to_list() == out_hex[bit_col].to_list()


def test_compute_angstrom_exponents_sae_and_aae():
    import math

    sae_true = 1.6
    aae_true = 1.2
    sca_525 = 2.0
    sca_450 = sca_525 * (525.0 / 450.0) ** sae_true
    sca_635 = sca_525 * (525.0 / 635.0) ** sae_true

    sig_r = 0.02
    sig_b = sig_r * (660.0 / 467.0) ** aae_true

    # Extreme steep SAE (> 3.0) at low positive scattering must remain unclipped
    sae_extreme_hi = -math.log(0.45 / 0.30) / math.log(450.0 / 635.0)

    df = pl.DataFrame({
        # Row 0: nominal channels above 1.0
        # Row 1: sub-1.0 positive channels (450=0.45, 635=0.30) -> computed & unclipped under default (> 0.0)
        # Row 2: zero/negative scattering -> must stay None
        "sca_450": [sca_450, 0.45, 0.0],
        "sca_525": [sca_525, 0.10, 0.2],
        "sca_635": [sca_635, 0.30, -0.1],
        "sigma_b1999_nsc_blue": [sig_b, sig_b, sig_b],
        "sigma_b1999_nsc_red": [sig_r, 0.0, sig_r],
        "sigma_b1999_blue": [sig_b, sig_b, sig_b],
        "sigma_b1999_red": [sig_r, -0.002, sig_r],
        "sigma_v2010_blue": [sig_b, float("nan"), sig_b],
        "sigma_v2010_red": [sig_r, sig_r, sig_r],
    })
    out_default = compute_angstrom_exponents(df)
    assert "sae_450_525" not in out_default.columns
    assert "sae_525_635" not in out_default.columns
    assert out_default["sae_450_635"][0] == pytest.approx(sae_true, abs=1e-9)
    assert out_default["aae_b1999_nsc_467_660"][0] == pytest.approx(aae_true, abs=1e-9)
    assert out_default["aae_b1999_467_660"][0] == pytest.approx(aae_true, abs=1e-9)
    assert out_default["aae_v2010_467_660"][0] == pytest.approx(aae_true, abs=1e-9)

    assert out_default["sae_450_635"][1] == pytest.approx(sae_extreme_hi, abs=1e-9)
    assert out_default["sae_450_635"][2] is None
    assert out_default["aae_b1999_nsc_467_660"][1] is None
    assert out_default["aae_b1999_467_660"][1] is None
    assert out_default["aae_v2010_467_660"][1] is None

    # Explicit min_sca_for_sae=1.0 still applies >= 1.0 gate when requested
    out_strict = compute_angstrom_exponents(df, min_sca_for_sae=1.0)
    assert out_strict["sae_450_635"][1] is None

    # SSA > 1.0 under slight negative absorption must NOT be clipped to [0, 1]
    neg_abs = pl.DataFrame({
        "timestamp": [datetime(2020, 1, 1)],
        "tr_recomputed_blue": [0.95], "tr_recomputed_green": [0.95], "tr_recomputed_red": [0.95],
        "sigma_0_blue_q_corrected": [0.001], "sigma_0_green_q_corrected": [0.001], "sigma_0_red_q_corrected": [0.001],
        "sca_467_interp": [1.0], "sca_530_interp": [1.0], "sca_660_interp": [1.0],
    })
    b_res = apply_bond1999_correction(neg_abs)
    v_res = apply_virkkula2010_correction(b_res)
    assert b_res["sigma_b1999_green"][0] < 0.0
    assert v_res["sigma_v2010_green"][0] < 0.0
    assert b_res["ssa_b1999_green"][0] > 1.0
    assert v_res["ssa_v2010_green"][0] > 1.0


def test_transient_detection_uses_nsc_and_ignores_aurora_scattering():
    hours = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(48)]
    base_nsc = [0.02 + 0.0004 * (i % 3) for i in range(48)]
    meteo_df = pl.DataFrame({
        "timestamp": hours,
        "ws": [5.0] * 48,
        "wd": [200.0] * 48,
        "temp": [-30.0] * 48,
        "pressure": [650.0] * 48,
        "has_wd_contam_1m": [False] * 48,
    })

    # Inject a huge fake ~35% scattering-subtraction step in sigma_b1999_green
    # across an Aurora gap boundary while sigma_b1999_nsc_green stays completely smooth.
    psap_only = pl.DataFrame({
        "timestamp": hours,
        "flow_lpm_q_corrected": [1.0] * 48,
        "tr_recomputed_green": [0.95] * 48,
        "sigma_b1999_nsc_green": base_nsc,
    })
    psap_with_aurora = psap_only.with_columns([
        pl.Series("sca_450", [None if i < 24 else 15.0 for i in range(48)], dtype=pl.Float64),
        pl.Series("sca_525", [None if i < 24 else 12.0 for i in range(48)], dtype=pl.Float64),
        pl.Series("sca_635", [None if i < 24 else 9.0 for i in range(48)], dtype=pl.Float64),
        pl.Series(
            "sigma_b1999_green",
            [base_nsc[i] if i < 24 else base_nsc[i] * 0.55 - 0.12 for i in range(48)],
            dtype=pl.Float64,
        ),
    ])

    cfg = ScreeningConfig()
    out_standalone = process_l1_5_to_l2(psap_only, meteo_df=meteo_df, config=cfg)
    out_integrated = process_l1_5_to_l2(psap_with_aurora, meteo_df=meteo_df, config=cfg)

    assert out_standalone["flag_rapid_transient"].to_list() == out_integrated["flag_rapid_transient"].to_list()
    assert out_standalone["flag_clean_psap"].to_list() == out_integrated["flag_clean_psap"].to_list()
    assert sum(out_integrated["flag_rapid_transient"].to_list()) == 0

    # When sigma_b1999_nsc_green has a real spike, both standalone and integrated flag identically
    spiked_nsc = list(base_nsc)
    spiked_nsc[30] = 0.60
    spiked_standalone = process_l1_5_to_l2(
        psap_only.with_columns(pl.Series("sigma_b1999_nsc_green", spiked_nsc)),
        meteo_df=meteo_df,
        config=cfg,
    )
    spiked_integrated = process_l1_5_to_l2(
        psap_with_aurora.with_columns(pl.Series("sigma_b1999_nsc_green", spiked_nsc)),
        meteo_df=meteo_df,
        config=cfg,
    )
    assert spiked_standalone["flag_rapid_transient"].to_list() == spiked_integrated["flag_rapid_transient"].to_list()
    assert spiked_standalone["flag_rapid_transient"][30] is True

    # Aurora-only rows inside a PSAP outage gap must never alter PSAP near_contam_24h or transient flags
    gap_indices = {24, 25, 26, 27}
    psap_gapped = pl.DataFrame({
        "timestamp": [hours[i] for i in range(48) if i not in gap_indices],
        "flow_lpm_q_corrected": [1.0] * (48 - len(gap_indices)),
        "tr_recomputed_green": [0.95] * (48 - len(gap_indices)),
        "sigma_b1999_nsc_green": [0.06 if i in (22, 23) else base_nsc[i] for i in range(48) if i not in gap_indices],
    })
    nephe_with_outage_fill = pl.DataFrame({
        "timestamp": hours,
        "sca_450": [15.0] * 48,
        "sca_525": [12.0] * 48,
        "sca_635": [9.0] * 48,
    })
    gap_st = process_l1_5_to_l2(psap_gapped, meteo_df=meteo_df, config=cfg)
    gap_int = build_integrated_hourly_dataset(
        psap_df=psap_gapped,
        nephe_df=nephe_with_outage_fill,
        meteo_df=meteo_df,
        screening_config=cfg,
    ).join(gap_st.select("timestamp"), on="timestamp", how="inner")
    assert gap_st["flag_rapid_transient"].to_list() == gap_int["flag_rapid_transient"].to_list()
    assert gap_st["flag_clean_psap"].to_list() == gap_int["flag_clean_psap"].to_list()


def test_standalone_psap_l2_schema_clean_no_nephe_cols():
    hours = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(6)]
    psap_l15 = pl.DataFrame({
        "timestamp": hours,
        "spot_id": [1] * 6,
        "flow_lpm": [1.0] * 6,
        "flow_lpm_q_corrected": [1.02] * 6,
        "fq": [0.98] * 6,
        "tr_recomputed_blue": [0.95] * 6,
        "tr_recomputed_green": [0.95] * 6,
        "tr_recomputed_red": [0.95] * 6,
        "sigma_0_blue": [0.05] * 6,
        "sigma_0_green": [0.04] * 6,
        "sigma_0_red": [0.03] * 6,
        "sigma_0_blue_q_corrected": [0.049] * 6,
        "sigma_0_green_q_corrected": [0.039] * 6,
        "sigma_0_red_q_corrected": [0.029] * 6,
        "sigma_b1999_nsc_blue": [0.020] * 6,
        "sigma_b1999_nsc_green": [0.015] * 6,
        "sigma_b1999_nsc_red": [0.010] * 6,
    })
    meteo_df = pl.DataFrame({
        "timestamp": hours,
        "ws": [5.0] * 6,
        "wd": [200.0] * 6,
        "temp": [-30.0] * 6,
        "pressure": [650.0] * 6,
        "has_wd_contam_1m": [False] * 6,
    })

    out = process_l1_5_to_l2(psap_l15, meteo_df=meteo_df, config=ScreeningConfig(enable_transient_screening=False))
    assert len(out.columns) == 33
    assert "flag_clean_psap" in out.columns
    assert "aae_b1999_nsc_467_660" in out.columns
    assert "flow_lpm_q_corrected" in out.columns
    for forbidden in (
        "sca_450", "sca_525", "sca_635", "bsc_450", "sca_467_interp",
        "sigma_b1999_green", "sigma_v2010_green", "ssa_b1999_green",
        "sae_450_525", "aae_b1999_467_660", "aae_v2010_467_660", "aurora_rh",
        "flag_has_nephe", "flag_nephe_blacklist", "flag_bsc_gt_sca",
        "flag_rayleigh_leak", "flag_had_zero_check", "flag_had_span_check",
        "flag_clean_nephe", "flag_clean_joint",
        "flag_clean_background", "flag_manual_blacklist", "flag_base_candidate", "fq",
    ):
        assert forbidden not in out.columns

    out_hex = process_l1_5_to_l2(
        psap_l15,
        meteo_df=meteo_df,
        config=ScreeningConfig(enable_transient_screening=False, pack_flags_hex=True),
    )
    assert len(out_hex.columns) == 34
    assert "qc_flags_hex" in out_hex.columns

    out_full = process_l1_5_to_l2(
        psap_l15,
        meteo_df=meteo_df,
        config=ScreeningConfig(enable_transient_screening=False, compact_output=False),
    )
    assert "flag_clean_background" in out_full.columns
    assert "flag_base_candidate" in out_full.columns
    assert "flag_transient" in out_full.columns
    assert "fq" in out_full.columns


def test_24h_centered_intensive_aops_and_bsc_gt_sca_blocking():
    import math

    # 36 clean-baseline hours + 14 sparse tail hours (days separated by a gap so rolling windows isolate)
    hours = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(36)]
    sparse_hours = [datetime(2020, 2, 1) + timedelta(hours=i) for i in range(10)]
    all_hours = hours + sparse_hours
    n = len(all_hours)

    # Set clean baselines; include legitimate negative noise at hour 6 (-0.004) in PSAP,
    # huge pollution spike at hour 5 (wind contaminated -> excluded from 24h window!),
    # hour 10 PSAP-blacklisted (Nephe stays clean!), hour 14 flag_bsc_gt_sca=True (sca/bsc preserved, joint blocked!).
    k_b = 1.5557 * 0.90 + 1.0227
    s0_blue = [0.05 * k_b] * n
    s0_green = [0.04 * k_b] * n
    s0_red = [0.025 * k_b] * n
    s0_blue[0] = 0.08 * k_b
    s0_green[0] = 0.06 * k_b
    s0_red[0] = 0.03 * k_b
    s0_blue[23] = 0.07 * k_b
    s0_green[23] = 0.05 * k_b
    s0_red[23] = 0.028 * k_b
    s0_blue[24] = 0.20 * k_b  # outside hour 12's [0..23] window, inside hour 13's [1..24] window
    s0_green[24] = 0.16 * k_b
    s0_red[24] = 0.08 * k_b
    # Clean hour 6 has valid negative noise (must NOT be clipped to 0 before averaging)
    s0_blue[6] = -0.004 * k_b
    s0_red[6] = -0.004 * k_b
    # Contaminated wind hour 5 has giant spike (must NOT enter neighbor 24h average)
    s0_blue[5] = 50.0 * k_b
    s0_green[5] = 40.0 * k_b
    s0_red[5] = 30.0 * k_b

    sca_450 = [1.0] * n
    sca_525 = [0.8] * n
    sca_635 = [0.5] * n
    sca_450[5], sca_525[5], sca_635[5] = 500.0, 400.0, 300.0
    bsc_450 = [0.12] * n
    bsc_525 = [0.10] * n
    bsc_635 = [0.07] * n
    bsc_450[14], bsc_525[14], bsc_635[14] = 4.5, 4.3, 4.2  # shutter-stick glitch

    psap_df = pl.DataFrame({
        "timestamp": all_hours,
        "spot_id": [1] * n,
        "flow_lpm": [1.0] * n,
        "flow_lpm_q_corrected": [1.0] * n,
        "tr_recomputed_blue": [0.90] * n,
        "tr_recomputed_green": [0.90] * n,
        "tr_recomputed_red": [0.90] * n,
        "sigma_0_blue": s0_blue,
        "sigma_0_green": s0_green,
        "sigma_0_red": s0_red,
        "sigma_0_blue_q_corrected": s0_blue,
        "sigma_0_green_q_corrected": s0_green,
        "sigma_0_red_q_corrected": s0_red,
        "sigma_b1999_nsc_blue": [v / k_b for v in s0_blue],
        "sigma_b1999_nsc_green": [v / k_b for v in s0_green],
        "sigma_b1999_nsc_red": [v / k_b for v in s0_red],
    })
    nephe_df = pl.DataFrame({
        "date_time": all_hours,
        "SCA450_L2": sca_450,
        "SCA525_L2": sca_525,
        "SCA635_L2": sca_635,
        "BSC450_L2": bsc_450,
        "BSC525_L2": bsc_525,
        "BSC635_L2": bsc_635,
        "sae_eff_450": [1.5] * n,
        "sae_eff_525": [1.5] * n,
        "sae_eff_635": [1.5] * n,
        "RH_mean": [10.0] * n,
        "n_zero_rows": [0] * n,
        "n_span_rows": [0] * n,
        "l2_qc_flag": [0] * n,
        "flag_bsc_gt_sca": [i == 14 for i in range(n)],
        "is_rayleigh_leak_suspect": [False] * n,
    })
    meteo_df = pl.DataFrame({
        "timestamp": all_hours,
        "ws": [5.0] * n,
        "wd": [30.0 if i == 5 else 200.0 for i in range(n)],
        "temp": [-30.0] * n,
        "pressure": [650.0] * n,
        "has_wd_contam_1m": [i == 5 for i in range(n)],
    })
    cfg = ScreeningConfig(
        psap_blacklist=pl.DataFrame({"start_time": [all_hours[10]], "end_time": [all_hours[11]]}),
        enable_transient_screening=False,
    )

    out_int = build_integrated_hourly_dataset(psap_df, nephe_df=nephe_df, meteo_df=meteo_df, screening_config=cfg)
    out_st = process_l1_5_to_l2(psap_df, meteo_df=meteo_df, config=cfg)

    # Zero *_24h extensive cols and zero sae_450_525 / sae_525_635
    assert not any("_24h" in c for c in out_int.columns)
    assert not any("_24h" in c for c in out_st.columns)
    assert "sae_450_525" not in out_int.columns and "sae_525_635" not in out_int.columns

    # Exact standalone vs integrated parity on aae_b1999_nsc_467_660
    assert out_st["aae_b1999_nsc_467_660"].to_list() == pytest.approx(
        out_int["aae_b1999_nsc_467_660"].to_list(), nan_ok=True
    )

    # At hour 12 ([t-12h..t+11h] = 0..23): clean PSAP excludes hour 5 (wind) and hour 10 (bl), includes 0..23 (incl -0.004 at hr 6 and hr 14!)
    clean_psap_0_23 = [i for i in range(24) if i not in (5, 10)]
    b_nsc_mean_12 = sum(s0_blue[i] / k_b for i in clean_psap_0_23) / len(clean_psap_0_23)
    r_nsc_mean_12 = sum(s0_red[i] / k_b for i in clean_psap_0_23) / len(clean_psap_0_23)
    expected_aae_nsc_12 = -math.log(b_nsc_mean_12 / r_nsc_mean_12) / math.log(467.0 / 660.0)
    assert out_int["aae_b1999_nsc_467_660"][12] == pytest.approx(expected_aae_nsc_12, abs=1e-9)

    # Joint 24h mean at hour 12 also excludes hour 14 (flag_bsc_gt_sca=True);
    # 525->530 interpolation uses pairwise L2 SAE(525, 635) and ignores sae_eff_525=1.5.
    clean_joint_0_23 = [i for i in range(24) if i not in (5, 10, 14)]
    sae_525_635 = -math.log(0.8 / 0.5) / math.log(525.0 / 635.0)
    sca530_12 = 0.8 * (530.0 / 525.0) ** (-sae_525_635)
    sig_g_12 = sum(out_int["sigma_v2010_green"][i] for i in clean_joint_0_23) / len(clean_joint_0_23)
    assert out_int["ssa_v2010_green"][12] == pytest.approx(sca530_12 / (sca530_12 + sig_g_12), abs=1e-9)

    # At hour 13 ([1..24]): skips hour 0 and picks up hour 24 -> strictly shifts mean vs hour 12
    assert out_int["aae_b1999_nsc_467_660"][13] > out_int["aae_b1999_nsc_467_660"][12]

    # Contaminated hour 5: all intensive AOPs nulled
    for c in ("aae_b1999_nsc_467_660", "sae_450_635", "ssa_v2010_green", "aae_b1999_467_660", "aae_v2010_467_660"):
        assert out_int[c][5] is None

    # PSAP-blacklisted hour 10: sae_450_635 survives (flag_clean_nephe=True), PSAP & joint AOPs nulled
    assert out_int["flag_clean_nephe"][10] is True and out_int["flag_clean_psap"][10] is False
    assert out_int["sae_450_635"][10] is not None
    assert out_int["aae_b1999_nsc_467_660"][10] is None
    assert out_int["ssa_v2010_green"][10] is None

    # flag_bsc_gt_sca=True at hour 14: sca/bsc preserved for audit, downstream joint columns nulled
    assert out_int["flag_bsc_gt_sca"][14] is True
    assert out_int["sca_525"][14] == pytest.approx(0.8)
    assert out_int["bsc_525"][14] == pytest.approx(4.3)
    assert out_int["flag_clean_nephe"][14] is False and out_int["flag_clean_joint"][14] is False
    for blocked in (
        "sigma_b1999_green", "sigma_v2010_green", "ssa_b1999_green",
        "ssa_v2010_green", "sae_450_635", "aae_b1999_467_660", "aae_v2010_467_660",
    ):
        assert out_int[blocked][14] is None

    # Isolated 10-hour sparse block (2020-02-01, < 12 clean hours): min_samples=12 yields None
    for i in range(36, n):
        assert out_int["aae_b1999_nsc_467_660"][i] is None
        assert out_int["sae_450_635"][i] is None
        assert out_int["ssa_v2010_green"][i] is None


def test_default_tr_screening_excludes_low_transmittance():
    assert ScreeningConfig().enable_tr_screening is True
    ts = [datetime(2021, 1, 1, h) for h in range(4)]
    df_l15 = pl.DataFrame({
        "timestamp": ts,
        "flow_lpm_q_corrected": [1.0] * 4,
        "tr_recomputed_blue": [0.90, 0.69, 0.80, 0.92],
        "tr_recomputed_green": [0.92, 0.72, 0.85, 0.65],
        "tr_recomputed_red": [0.95, 0.75, 0.88, 0.72],
        "sigma_0_blue_q_corrected": [0.02] * 4,
        "sigma_0_green_q_corrected": [0.015] * 4,
        "sigma_0_red_q_corrected": [0.01] * 4,
        "sigma_b1999_nsc_blue": [0.01] * 4,
        "sigma_b1999_nsc_green": [0.008] * 4,
        "sigma_b1999_nsc_red": [0.006] * 4,
    })

    out_default = process_l1_5_to_l2(df_l15, config=ScreeningConfig(enable_transient_screening=False))
    assert out_default["flag_tr_low"].to_list() == [False, True, False, True]
    assert out_default["flag_clean_psap"].to_list() == [True, False, True, False]

    out_opt_out = process_l1_5_to_l2(
        df_l15,
        config=ScreeningConfig(enable_transient_screening=False, enable_tr_screening=False),
    )
    assert out_opt_out["flag_tr_low"].to_list() == [False, True, False, True]
    assert out_opt_out["flag_clean_psap"].to_list() == [True, True, True, True]


def test_clean_nephe_excludes_psap_ambient_spikes_and_transients():
    # Verify flag_clean_nephe excludes PSAP ambient pollution indicators
    # (flag_spike_10m, flag_rapid_transient) without blocking pure-Aurora
    # hours (PSAP missing) or PSAP-only instrument conditions (Tr < 0.70, low flow).
    n = 48
    t0 = datetime(2020, 3, 1, 0)
    all_hours = [t0 + timedelta(hours=i) for i in range(n)]
    k_b = 1.0227 + 1.5557 * 0.90

    # Hours 0..29 have PSAP + Aurora; hours 30..47 are Aurora-only (PSAP missing)
    s0_green = [0.01 * k_b if i < 30 else None for i in range(n)]
    s0_blue = [0.015 * k_b if i < 30 else None for i in range(n)]
    s0_red = [0.006 * k_b if i < 30 else None for i in range(n)]
    s0_green[16] = 1.5 * k_b  # abrupt local plume triggering flag_rapid_transient
    s0_blue[16] = 2.0 * k_b
    s0_red[16] = 1.0 * k_b

    spike_10m = [False if i < 30 else None for i in range(n)]
    spike_10m[8] = True  # 10-min sub-hourly ambient spike

    tr_b = [0.90 if i < 30 else None for i in range(n)]
    tr_g = [0.90 if i < 30 else None for i in range(n)]
    tr_r = [0.90 if i < 30 else None for i in range(n)]
    tr_b[20] = 0.60  # PSAP-only Tr < 0.70

    flow = [1.0 if i < 30 else None for i in range(n)]
    flow[21] = 0.2  # PSAP-only low flow

    sca_450 = [1.0] * n
    sca_525 = [0.8] * n
    sca_635 = [0.6] * n
    # Huge plumes co-occurring with PSAP spike_10m (hr 8) and rapid_transient (hr 16)
    sca_450[8], sca_525[8], sca_635[8] = 500.0, 400.0, 50.0
    sca_450[16], sca_525[16], sca_635[16] = 800.0, 600.0, 100.0

    psap_df = pl.DataFrame({
        "timestamp": all_hours,
        "spot_id": [1 if i < 30 else None for i in range(n)],
        "flow_lpm": flow,
        "flow_lpm_q_corrected": flow,
        "spike_10m": spike_10m,
        "tr_recomputed_blue": tr_b,
        "tr_recomputed_green": tr_g,
        "tr_recomputed_red": tr_r,
        "sigma_0_blue": s0_blue,
        "sigma_0_green": s0_green,
        "sigma_0_red": s0_red,
        "sigma_0_blue_q_corrected": s0_blue,
        "sigma_0_green_q_corrected": s0_green,
        "sigma_0_red_q_corrected": s0_red,
        "sigma_b1999_nsc_blue": [v / k_b if v is not None else None for v in s0_blue],
        "sigma_b1999_nsc_green": [v / k_b if v is not None else None for v in s0_green],
        "sigma_b1999_nsc_red": [v / k_b if v is not None else None for v in s0_red],
    })
    nephe_df = pl.DataFrame({
        "date_time": all_hours,
        "SCA450_L2": sca_450,
        "SCA525_L2": sca_525,
        "SCA635_L2": sca_635,
        "BSC450_L2": [0.12] * n,
        "BSC525_L2": [0.10] * n,
        "BSC635_L2": [0.08] * n,
        "RH_mean": [10.0] * n,
        "n_zero_rows": [0] * n,
        "n_span_rows": [0] * n,
        "l2_qc_flag": [0] * n,
        "flag_bsc_gt_sca": [False] * n,
        "is_rayleigh_leak_suspect": [False] * n,
    })
    meteo_df = pl.DataFrame({
        "timestamp": all_hours,
        "ws": [5.0] * n,
        "wd": [200.0] * n,
        "temp": [-30.0] * n,
        "pressure": [650.0] * n,
        "has_wd_contam_1m": [False] * n,
    })

    out = build_integrated_hourly_dataset(
        psap_df,
        nephe_df=nephe_df,
        meteo_df=meteo_df,
        screening_config=ScreeningConfig(enable_transient_screening=True),
    )

    # 1) spike_10m (hr 8) and rapid_transient (hr 16) exclude flag_clean_nephe and null sae_450_635
    assert out["flag_spike_10m"][8] is True
    assert out["flag_clean_nephe"][8] is False
    assert out["sae_450_635"][8] is None

    assert out["flag_rapid_transient"][16] is True
    assert out["flag_clean_nephe"][16] is False
    assert out["sae_450_635"][16] is None

    # 2) Neighboring clean hours (e.g. hr 12 covering [0..23]) do NOT ingest hrs 8/16 into 24-h sae_450_635
    expected_clean_sae = -math.log(1.0 / 0.6) / math.log(450.0 / 635.0)
    assert out["flag_clean_nephe"][12] is True
    assert out["sae_450_635"][12] == pytest.approx(expected_clean_sae, abs=1e-9)

    # 3) PSAP-only instrument conditions (Tr < 0.70 at hr 20, low flow at hr 21) leave flag_clean_nephe True
    assert out["flag_tr_low"][20] is True and out["flag_clean_psap"][20] is False
    assert out["flag_clean_nephe"][20] is True
    assert out["flag_low_flow"][21] is True and out["flag_clean_psap"][21] is False
    assert out["flag_clean_nephe"][21] is True

    # 4) PSAP-missing hours (30..47) retain flag_clean_nephe True and compute clean sae_450_635
    for i in range(30, n):
        assert out["flag_has_psap"][i] is False
        assert out["flag_spike_10m"][i] is False
        assert out["flag_rapid_transient"][i] is False
        assert out["flag_clean_nephe"][i] is True
    assert out["sae_450_635"][35] == pytest.approx(expected_clean_sae, abs=1e-9)


def test_non_destructive_low_flow_hourly_preservation():
    """Low-flow hours stay as rows in L1.5/L2 with null optics and block cross-hour diffs."""
    n = 300  # 5 hours (00:00 .. 04:59)
    timestamps = [datetime(2020, 1, 1) + timedelta(minutes=i) for i in range(n)]
    tr_vals = [0.95 - 0.0001 * i for i in range(n)]
    flow_low = [0.30 if 120 <= i < 180 else 1.0 for i in range(n)]

    # Build cumulative AD counts matching tr_vals on normal minutes; inject
    # extreme counter jumps during the low-flow hour to prove _r0 stays clean.
    ref_base, sig_base = 1000, 1000
    refs, sigs = [ref_base], [sig_base]
    for i in range(1, n):
        if 120 <= i < 180:
            d_ref, d_sig = 1000, 50000
        else:
            d_ref = 10000
            d_sig = int(round(d_ref * tr_vals[i]))
        refs.append(refs[-1] + d_ref)
        sigs.append(sigs[-1] + d_sig)

    raw_low = pl.DataFrame({
        "timestamp": timestamps,
        "flow_lpm": flow_low,
        "tr_blue": tr_vals,
        "tr_green": tr_vals,
        "tr_red": tr_vals,
        "blue_ad_sample": sigs, "blue_ad_ref": refs,
        "green_ad_sample": sigs, "green_ad_ref": refs,
        "red_ad_sample": sigs, "red_ad_ref": refs,
    })

    # Clean control (without the corrupted low-flow hour) to verify _r0 is untouched
    refs_c, sigs_c = [ref_base], [sig_base]
    for i in range(1, n):
        d_ref = 10000
        d_sig = int(round(d_ref * tr_vals[i]))
        refs_c.append(refs_c[-1] + d_ref)
        sigs_c.append(sigs_c[-1] + d_sig)
    raw_ctrl = raw_low.with_columns([
        pl.Series("flow_lpm", [1.0] * n),
        pl.Series("blue_ad_sample", sigs_c), pl.Series("blue_ad_ref", refs_c),
        pl.Series("green_ad_sample", sigs_c), pl.Series("green_ad_ref", refs_c),
        pl.Series("red_ad_sample", sigs_c), pl.Series("red_ad_ref", refs_c),
    ])

    l15 = process_l1_to_l1_5(raw_low, flow_config=FlowCalibrationConfig.disabled(), resolution="1h")
    l15_ctrl = process_l1_to_l1_5(raw_ctrl, flow_config=FlowCalibrationConfig.disabled(), resolution="1h")

    assert l15.height == 5
    # Hour 1 (before low-flow hour) reproduces control tr_recomputed exactly (_r0 uncontaminated)
    assert l15["tr_recomputed_green"][1] == pytest.approx(l15_ctrl["tr_recomputed_green"][1], abs=1e-9)
    # Hour 2 (02:00, low-flow) is preserved non-destructively with null optical inversions
    assert l15["flow_lpm"][2] == pytest.approx(0.30)
    assert l15["n_valid"][2] == 0
    assert l15["tr_green"][2] is not None
    for band in ("blue", "green", "red"):
        assert l15[f"tr_recomputed_{band}"][2] is None
        assert l15[f"sigma_0_{band}"][2] is None
    # Hour 3 (03:00, first normal hour after low-flow) does NOT difference across hour 2
    assert l15["sigma_0_green"][3] is None
    # Hour 4 (04:00) resumes valid positive absorption differencing
    assert l15["sigma_0_green"][4] is not None and l15["sigma_0_green"][4] > 0

    # L2 flags hour 2 cleanly
    l2 = process_l1_5_to_l2(l15, config=ScreeningConfig(enable_transient_screening=False))
    assert l2.height == 5
    assert l2["flag_low_flow"][2] is True
    assert l2["flag_has_psap"][2] is False
    assert l2["flag_clean_psap"][2] is False
    assert l2["flag_low_flow"][3] is False
    assert l2["flag_clean_psap"][4] is True
