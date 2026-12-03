# Bunawan Farmer Assistance & Agricultural Information Management System

Streamlit + Plotly + SQLite. Records management (add / view / edit / delete / search / import / export) plus
data mining (priority rules, Decision Tree, Random Forest, K-Means) and a decision support dashboard.

Files
- app.py            main Streamlit app (pages, forms, KPIs)
- config.py         shared constants (columns, allowed values)
- db.py             SQLite storage + CRUD + validation (swap to MySQL/PostgreSQL here)
- mining.py         preprocessing, documented priority rules, models, clustering, decision support
- report.py         HTML / Markdown report builder
- deliverables.py   capstone deliverables page
- generate_data.py  synthetic data generator (300 anonymous farmers)
- bunawan_farmers.csv  sample CSV (same data) - handy for testing the importer
- requirements.txt

## Run locally
1. Install Python 3.10+ and open a terminal in this folder.
2. python -m venv .venv
   - Windows: .venv\Scripts\activate
   - Mac/Linux: source .venv/bin/activate
3. pip install -r requirements.txt
4. streamlit run app.py        # opens http://localhost:8501
On the first run the app creates farmers.db and loads 300 SYNTHETIC farmers (ids SYN-0001 ...).
(Optional) python generate_data.py recreates bunawan_farmers.csv.

## Load your real data
1. Remove names, contact numbers, addresses and ID numbers from your file (the importer REFUSES files with such columns).
2. Required columns: barangay, age_group (18-29, 30-39, 40-49, 50-59, 60+), sex, farm_size_ha, crop_type,
   land_tenure (Owner/Tenant/Lessee), years_farming, assistance_type (Seeds/Fertilizer/Equipment/Training/None),
   assistance_year (blank when None), assistance_count (0 when None). farmer_id is optional.
3. Records Management -> Import / Export -> upload the CSV -> choose "Replace ALL existing records".
Use Blank template to get the right header row. Export a CSV backup regularly.

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new PUBLIC repository (e.g. bunawan-farmer-system).
2. Upload app.py, config.py, db.py, mining.py, report.py, deliverables.py, generate_data.py, requirements.txt
   (do NOT upload farmers.db or real data to a public repo).
3. Go to share.streamlit.io and sign in with GitHub.
4. Click "Create app" -> pick the repo, branch main, main file path app.py.
5. (Advanced settings) choose Python 3.11 -> Deploy and wait for the build.
6. IMPORTANT: on Streamlit Community Cloud the SQLite file is temporary and resets when the app restarts or
   sleeps, and all visitors share it. Use it for demos; for permanent storage connect MySQL/PostgreSQL
   (edit db.py) and keep real data in a private deployment.

## Priority rule (shown in the app)
Points: farm size <= 1 ha = 2, 1-2 ha = 1; Tenant = 2, Lessee = 1; no assistance = 3, one time = 1; age 60+ = 1.
High = 6+, Medium = 3-5, Low = 0-2.
