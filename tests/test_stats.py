import numpy as np
import pytest

from splitdecision import (cuped_adjust, mean_test, proportion_test, required_sample_size,
                           sample_ratio_mismatch, verdict)


def test_proportion_test_matches_known_example():
    r = proportion_test(200, 2000, 260, 2000)
    assert r["rate_a"] == pytest.approx(0.10)
    assert r["rel_lift"] == pytest.approx(0.30)
    assert r["p_value"] < 0.01 and r["significant"]


def test_no_difference_is_not_significant():
    r = proportion_test(100, 1000, 101, 1000)
    assert not r["significant"]
    assert "No clear winner" in verdict(r)


def test_sample_size_textbook_value():
    # 10% baseline, 10% relative lift, 80% power, alpha .05 -> about 14,750 per arm
    assert 14_000 < required_sample_size(0.10, 0.10) < 15_500


def test_srm_flags_broken_split():
    assert sample_ratio_mismatch(5000, 5000)["mismatch"] is False
    assert sample_ratio_mismatch(5000, 5600)["mismatch"] is True


def test_cuped_keeps_mean_and_cuts_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 5000)
    y = x * 0.8 + rng.normal(0, 3, 5000)
    adj = cuped_adjust(y, x)
    assert adj.mean() == pytest.approx(y.mean())
    assert adj.var() < 0.2 * y.var()


def test_mean_test_detects_shift():
    rng = np.random.default_rng(1)
    r = mean_test(rng.normal(10, 2, 2000), rng.normal(10.5, 2, 2000))
    assert r["significant"] and r["abs_lift"] > 0
