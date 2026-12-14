"""Split Decision: streamlit run app.py"""
import pandas as pd
import streamlit as st

from splitdecision import (cuped_adjust, mean_test, proportion_test, required_sample_size,
                           sample_ratio_mismatch, verdict)

st.set_page_config(page_title="Split Decision", layout="centered")
st.title("Split Decision")
st.caption("Upload an A/B test export and get a result you can explain in one sentence.")

tab_analyze, tab_plan = st.tabs(["Analyze a test", "Plan a test"])

with tab_plan:
    base = st.number_input("Baseline conversion rate", 0.001, 0.999, 0.10, step=0.01)
    mde = st.number_input("Smallest lift worth detecting (relative)", 0.01, 2.0, 0.10, step=0.01)
    power = st.slider("Power", 0.5, 0.95, 0.8)
    n = required_sample_size(base, mde, power=power)
    st.metric("Users needed per variant", f"{n:,}")
    daily = st.number_input("Users per day entering the test", 1, 10_000_000, 1000)
    st.write(f"At {daily:,} users a day, that's about **{(2 * n / daily):.0f} days**.")

with tab_analyze:
    file = st.file_uploader("CSV with columns: variant, converted (0/1), optional revenue and pre_revenue",
                            type="csv")
    if file is None:
        st.info("No file? Try sample_data/synthetic_checkout_test.csv (made-up data).")
        st.stop()
    df = pd.read_csv(file)
    variants = sorted(df["variant"].unique())
    if len(variants) != 2:
        st.error(f"Expected 2 variants, found {variants}. Multi-arm tests are on the roadmap.")
        st.stop()
    a, b = variants
    ga, gb = df[df.variant == a], df[df.variant == b]

    srm = sample_ratio_mismatch(len(ga), len(gb))
    if srm["mismatch"]:
        st.error(f"Sample ratio mismatch (p = {srm['p_value']:.4f}). Check assignment first.")

    res = proportion_test(ga.converted.sum(), len(ga), gb.converted.sum(), len(gb))
    st.subheader("Conversion")
    st.success(verdict(res, srm, "conversion"))
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{a} rate", f"{res['rate_a']:.2%}")
    c2.metric(f"{b} rate", f"{res['rate_b']:.2%}", f"{res['rel_lift']:+.1%}")
    c3.metric("p-value", f"{res['p_value']:.4f}")
    st.caption(f"95% CI for the difference: {res['ci_low']:+.2%} to {res['ci_high']:+.2%}")

    if "revenue" in df:
        st.subheader("Revenue per user")
        raw = mean_test(ga.revenue, gb.revenue)
        st.write(verdict(raw, srm, "revenue per user"))
        if "pre_revenue" in df:
            adj = cuped_adjust(df.revenue, df.pre_revenue)
            df = df.assign(rev_cuped=adj)
            cup = mean_test(df[df.variant == a].rev_cuped, df[df.variant == b].rev_cuped)
            width_raw = raw["ci_high"] - raw["ci_low"]
            width_cup = cup["ci_high"] - cup["ci_low"]
            st.write(f"With CUPED (pre-period adjustment): {verdict(cup, srm, 'revenue per user')}")
            st.caption(f"CUPED narrowed the confidence interval by {1 - width_cup / width_raw:.0%}.")
