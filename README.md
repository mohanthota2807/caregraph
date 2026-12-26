# CareGraph

A local research application for replaying de-identified ICU records and exploring hypothetical hospital resource constraints. FastAPI serves a responsive browser client, PostgreSQL stores stay snapshots and scenario history, and PyTorch scores hypothetical changes on the CPU.

![Clinical dashboard and simulated capacity](overview.png)

## Quick start

Use 64-bit Python 3.11, curl, and a local PostgreSQL installation or the Windows embedded PostgreSQL package in requirements.txt. On Windows PowerShell, run these commands from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe fetch.py
.venv\Scripts\python.exe benchmark.py
.venv\Scripts\python.exe cohort.py
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe launch.py
```

The first run downloads public data and trains the models. Reopen with **Start CareGraph.cmd** or launch.py. The dashboard is at http://127.0.0.1:8787 and the API explorer is at /docs. Run `python -m unittest -v` with the installed environment and running database to check replay, input bounds and allocation constraints.

On other systems use a Python virtual environment, set CAREGRAPH_DSN to a dedicated writable PostgreSQL database, and use the commands above with the environment's Python executable. Training replaces cg_stay and preserves cg_run. The Windows default cluster listens only on 127.0.0.1 port 55439 with SCRAM authentication. Keep the entire data directory private, including the generated password. Close the foreground API with Ctrl+C. The embedded database may remain running. Use pg_ctl -D data/pg stop from the embedded pginstall/bin directory with an absolute cluster path to stop it.

## Workflow

1. Review the latest eligible six-hour window for each held-out stay, then select an earlier ICU hour. Each row is a separate historical stay, not a simultaneous census.
2. Inspect measurements and context edges. Hypothetical measurements replace the most recent hour in memory. Sensitivity replaces each observed signal with its training mean while preserving missingness. These comparisons do not establish causation.
3. Choose the replay hour, admissions, elective delays, discharges, reserves and physical capacities. Compare the baseline, unoptimized scenario and plan. Save a run to PostgreSQL, revisit it under Saved runs or print the comparison.
4. Inspect the evaluation view for sample sizes, discrimination and Brier scores. See [aggregate results](evaluation.json).

## Data and methods

- Johnson, Pollard, Badawi and Raffa, [eICU Collaborative Research Database Demo 2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/). The loader verifies six table digests. Adults with at least three hourly oxygen readings in a six-hour window enter the cohort. Hourly features use the last eligible value. Missing inputs are mean-filled after scaling and paired with observation masks. Age is included. Medication orders, history and diagnoses are contextual. They are not model inputs.
- Silva et al., [PhysioNet Challenge 2012 v1.0.0](https://physionet.org/content/challenge-2012/1.0.0/). A separate XGBoost benchmark on Set A uses first-day features and an 80/20 record split to predict in-hospital mortality and length of stay above seven days. It does not drive the eICU dashboard.
- Follow each PhysioNet page's attribution and data license terms. Source records, trained weights, credentials and PostgreSQL storage are excluded from version control.

Training uses 15,089 windows from 1,696 eICU patients. A patient-group split holds out 340 patients, 412 stays and 2,964 windows. Nine heads predict four event horizons, four continued-ICU-occupancy horizons and total ICU length of stay above seven days. An XGBoost baseline is compared with two GRUs and two LSTMs. The equal-weight neural ensemble achieved internal event AUROCs of 0.778, 0.738, 0.730 and 0.698 at 6, 12, 24 and 48 hours. These correlated windows are not independent trials. Spread is the range of the neural predictions, not a confidence interval.

An event means two SpO₂ readings below 90% five minutes apart or recorded ICU death within the horizon. Missing events and discharge without a recorded event count as negative. This operational proxy may capture artifacts and misses other deterioration. The ICU cohort cannot establish ward-to-ICU transfer probability. Independent heads may yield non-monotone forecasts.

## Hospital simulation

The first 20 eligible stays by ID at the chosen hour form a hypothetical census. Continued ICU occupancy is summed. Additional arrivals and transfers, ward exits, staffing ratios and equipment use are explicit planning assumptions in app.py, not fitted hospital policies. The discrete optimizer enumerates allowable extra delays, 0–6 extra nurses and 0–3 ward-to-emergency bay conversions. For each independent horizon it minimizes weighted unmet resource units and change costs. Remaining shortages are shown. Resource coverage does not constitute a feasible patient-level assignment.

## Scope

Single-user, loopback-only research software. No user authentication, live EHR integration, hospital deployment, external validation or clinical clearance. Do not expose it to a network or enter identifiable records. The included analysis is retrospective and cannot establish safety or effectiveness in care.
