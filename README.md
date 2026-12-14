# Split Decision

**An A/B test calculator that gives you a sentence, not just a p-value.** Upload a test export and Split Decision checks the traffic split, runs the right test, applies CUPED variance reduction, and writes a one-line verdict a stakeholder can read.

Status: about 70% built. Stats engine, planner and analyzer work with tests. See the roadmap.

## Why
Most student clubs, small startups and class projects run "A/B tests" by eyeballing two numbers. Common mistakes: stopping too early, ignoring a broken 50/50 split, and not knowing how many users they need. This tool catches those.

## What works today
- **Plan a test**: sample size per variant from baseline rate, minimum detectable effect and power, plus days to run.
- **Analyze a test**:
  - Sample ratio mismatch check (chi-square) that blocks the readout if assignment is broken
  - Two-proportion z-test with confidence interval for conversion
  - Welch's t-test for revenue or time metrics
  - CUPED adjustment using a pre-experiment covariate, with how much it narrowed the interval
  - Plain-English verdict ("Ship B", "Keep A", "No clear winner yet")
- **Tests** check the math against known values (`pytest`).
- Synthetic demo data in `sample_data/` (clearly labeled, made up).

## Run it
```bash
pip install -r requirements.txt
python sample_data/make_sample.py
streamlit run app.py
pytest -q
```

## Roadmap (the other 30%)
- [ ] Multi-arm tests with a multiple-comparison correction
- [ ] Sequential testing so people can peek safely
- [ ] Segment breakdown (mobile vs desktop) with a warning about fishing
- [ ] Export a one-page PDF readout
- [ ] Deploy on Streamlit Community Cloud

## Getting real users
Good first users: classmates in statistics or analytics courses, and club e-boards testing two Instagram post formats or two email subject lines. Ask 10 to 15 of them to run one real test through it and log results and bugs in `docs/testing-log.md`.
