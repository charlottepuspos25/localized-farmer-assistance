"""
app.py - Localized Farmer Assistance and Agricultural Information Management System with
Data Mining-Based Assistance Prioritization and an Interactive Decision Support Dashboard
(Bunawan, Agusan del Sur)   -   Streamlit + Plotly + SQLite

Run:  streamlit run app.py
Files: config.py (constants) | db.py (SQLite + CRUD) | mining.py (rules, models, clusters)
       report.py (HTML/Markdown report) | deliverables.py (capstone checklist) | generate_data.py
"""
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config as C
import db
import deliverables
import mining as M
import report as RP
from generate_data import generate_synthetic_data

st.set_page_config(page_title="Bunawan Farmer Assistance System", page_icon="🌾", layout="wide")

PRIORITY_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a202", "High": "#d1495b"}
PAGES = ["1 Records Management", "2 Data Exploration", "3 Data Mining Analysis", "4 Interactive Visualization",
         "5 Interpretation & Insights", "6 Decision Support", "7 Reporting", "8 Capstone Deliverables"]


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def flash(kind: str, msg: str):
    """Show a message after the next rerun (used after database changes)."""
    st.session_state["flash"] = (kind, msg)


def changed():
    """Call after any database change: refreshes cached data and reruns the page."""
    st.session_state["ver"] = st.session_state.get("ver", 0) + 1
    st.rerun()


# ----------------------------------------------------------------------------
# DATABASE BOOT + DATA LOADING
# ----------------------------------------------------------------------------
@st.cache_resource
def boot() -> bool:
    db.init_db(generate_synthetic_data)         # creates farmers.db and seeds demo data on the very first run
    return True


boot()
st.session_state.setdefault("ver", 0)


@st.cache_data(show_spinner=False)
def load_records(version: int) -> pd.DataFrame:
    return db.read_all()


raw = load_records(st.session_state["ver"])
has_data = len(raw) > 0
df = M.preprocess(raw) if has_data else pd.DataFrame()
ready = has_data and M.is_ready(df)

# ----------------------------------------------------------------------------
# SIDEBAR: NAVIGATION + FILTERS
# ----------------------------------------------------------------------------
st.sidebar.title("🌾 Farmer Assistance System")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
if has_data and db.is_demo(raw):
    st.sidebar.info("The database currently holds SYNTHETIC demo data. Import your real CSV in Records Management.")

dff = df.copy()
if has_data:
    st.sidebar.header("Filters")
    f_brgy = st.sidebar.multiselect("Barangay", sorted(df["barangay"].unique()))
    f_age = st.sidebar.multiselect("Age group", [a for a in C.AGE_ORDER if a in set(df["age_group"])])
    f_crop = st.sidebar.multiselect("Crop type", sorted(df["crop_type"].unique()))
    f_ten = st.sidebar.multiselect("Land tenure", sorted(df["land_tenure"].unique()))
    f_asst = st.sidebar.multiselect("Assistance type", sorted(df["assistance_type"].unique()))
    st.sidebar.caption("Empty filter = all values. Models are trained on all records.")
    for col, sel in [("barangay", f_brgy), ("age_group", f_age), ("crop_type", f_crop),
                     ("land_tenure", f_ten), ("assistance_type", f_asst)]:
        if sel:
            dff = dff[dff[col].isin(sel)]
    with st.sidebar.expander("Model settings"):
        depth = st.slider("Decision Tree max depth", 2, 8, 4)
else:
    depth = 4

res = M.train_models(df, depth) if ready else None
km = M.run_kmeans(df) if ready else None
best = res["metrics"].sort_values("Accuracy", ascending=False).iloc[0] if ready else None
bprio = pd.DataFrame()
if has_data and not dff.empty:
    bprio = M.barangay_priority(dff)
    bprio["recommended_action"] = bprio.apply(lambda r: M.recommend(r, dff), axis=1)

# ----------------------------------------------------------------------------
# HEADER + KPI CARDS
# ----------------------------------------------------------------------------
st.title("Farmer Assistance & Agricultural Information Management - Bunawan, Agusan del Sur")
st.caption("Anonymised records + data mining-based assistance prioritization for the Municipal Agriculture Office (MAO)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total farmers", f"{len(dff):,}")
k2.metric("% assisted", f"{dff['assisted'].mean() * 100:.1f}%" if len(dff) else "-")
k3.metric("High-priority farmers", f"{int((dff['priority_level'] == 'High').sum()):,}" if len(dff) else "-")
k4.metric(f"Best model accuracy ({best['Model']})" if ready else "Best model accuracy",
          f"{best['Accuracy'] * 100:.1f}%" if ready else "needs 40+ records")

if "flash" in st.session_state:
    kind, msg = st.session_state.pop("flash")
    getattr(st, kind)(msg)
st.divider()


# ----------------------------------------------------------------------------
# PAGE 1: RECORDS MANAGEMENT (CRUD, search, import/export)
# ----------------------------------------------------------------------------
def record_form(key: str, defaults: dict, submit_label: str):
    """Shared add/edit form. Returns (submitted, record_dict)."""
    brg_opts = sorted(set(C.BARANGAYS) | (set(raw["barangay"].dropna()) if has_data else set()))
    with st.form(key, clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        brgy = c1.selectbox("Barangay", brg_opts, index=brg_opts.index(defaults["barangay"])
                            if defaults["barangay"] in brg_opts else 0)
        other = c1.text_input("Other barangay (optional, overrides the list)")
        age = c1.selectbox("Age group", C.AGE_ORDER, index=C.AGE_ORDER.index(defaults["age_group"]))
        sex = c2.selectbox("Sex", C.SEXES, index=C.SEXES.index(defaults["sex"]))
        size = c2.number_input("Farm size (ha)", 0.01, 500.0, float(defaults["farm_size_ha"]), 0.25)
        crop = c2.selectbox("Crop type", C.CROPS, index=C.CROPS.index(defaults["crop_type"]))
        ten = c3.selectbox("Land tenure", C.TENURES, index=C.TENURES.index(defaults["land_tenure"]))
        years = c3.number_input("Years farming", 0, 70, int(defaults["years_farming"]))
        atype = c3.selectbox("Assistance type", C.ASSIST_TYPES, index=C.ASSIST_TYPES.index(defaults["assistance_type"]))
        ayear = c1.number_input("Assistance year (ignored if None)", 1990, 2100, int(defaults["assistance_year"]))
        acount = c2.number_input("Assistance count (0 if None)", 0, 50, int(defaults["assistance_count"]))
        submitted = st.form_submit_button(submit_label)
    rec = {"barangay": (other.strip().title() if other.strip() else brgy), "age_group": age, "sex": sex,
           "farm_size_ha": size, "crop_type": crop, "land_tenure": ten, "years_farming": years,
           "assistance_type": atype, "assistance_year": None if atype == "None" else ayear,
           "assistance_count": 0 if atype == "None" else acount}
    return submitted, rec


def page_records():
    st.subheader("Records management (anonymised fields only)")
    st.caption("No names or contact details are stored. farmer_id is an anonymous code.")
    t_view, t_add, t_edit, t_del, t_io = st.tabs(["View & search", "Add", "Edit", "Delete", "Import / Export"])
    now = int(pd.Timestamp.now().year)

    with t_view:
        q = st.text_input("Search (farmer_id or barangay)")
        view = raw[raw["farmer_id"].isin(dff["farmer_id"])] if has_data else raw
        if q.strip():
            m = view["farmer_id"].str.contains(q.strip(), case=False, na=False) | \
                view["barangay"].str.contains(q.strip(), case=False, na=False)
            view = view[m]
        st.caption(f"Showing {len(view)} of {len(raw)} records (sidebar filters apply). Blank cells are missing values.")
        st.dataframe(view, hide_index=True)

    with t_add:
        d0 = {"barangay": C.BARANGAYS[0], "age_group": "40-49", "sex": "Male", "farm_size_ha": 1.0, "crop_type": "Rice",
              "land_tenure": "Owner", "years_farming": 10, "assistance_type": "None", "assistance_year": now,
              "assistance_count": 0}
        submitted, rec = record_form("add_form", d0, "Add record")
        if submitted:
            errs = db.validate_record(rec)
            if errs:
                for e in errs:
                    st.error(e)
            else:
                new_id = db.next_id()
                try:
                    db.insert_row({"farmer_id": new_id, **rec})
                except sqlite3.IntegrityError:
                    st.error("That farmer_id already exists.")
                else:
                    _, pts, lvl = M.priority_breakdown(rec)
                    flash("success", f"Added {new_id}. Rule-based priority: {lvl} ({pts} points).")
                    changed()

    with t_edit:
        if not has_data:
            st.info("No records to edit.")
        else:
            fid = st.selectbox("Choose a farmer_id", raw["farmer_id"].tolist())
            row = raw[raw["farmer_id"] == fid].iloc[0]
            n = M.clean_text(raw[raw["farmer_id"] == fid]).iloc[0]
            gaps = [c for c in C.DATA_COLUMNS if pd.isna(n[c]) and not (c == "assistance_year" and n["assistance_type"] == "None")]
            if gaps:
                st.caption("Missing in this record (prefilled with defaults - complete them): " + ", ".join(gaps))
            d0 = {"barangay": n["barangay"] if pd.notna(n["barangay"]) else C.BARANGAYS[0],
                  "age_group": n["age_group"] if n["age_group"] in C.AGE_ORDER else "40-49",
                  "sex": n["sex"] if n["sex"] in C.SEXES else "Male",
                  "farm_size_ha": n["farm_size_ha"] if pd.notna(n["farm_size_ha"]) else 1.0,
                  "crop_type": n["crop_type"] if n["crop_type"] in C.CROPS else "Rice",
                  "land_tenure": n["land_tenure"] if n["land_tenure"] in C.TENURES else "Owner",
                  "years_farming": n["years_farming"] if pd.notna(n["years_farming"]) else 10,
                  "assistance_type": n["assistance_type"] if n["assistance_type"] in C.ASSIST_TYPES else "None",
                  "assistance_year": n["assistance_year"] if pd.notna(n["assistance_year"]) else now,
                  "assistance_count": n["assistance_count"] if pd.notna(n["assistance_count"]) else 0}
            submitted, rec = record_form(f"edit_form_{fid}", d0, "Save changes")
            if submitted:
                errs = db.validate_record(rec)
                if errs:
                    for e in errs:
                        st.error(e)
                else:
                    db.update_row(fid, rec)
                    flash("success", f"Updated {fid}.")
                    changed()

    with t_del:
        if not has_data:
            st.info("No records to delete.")
        else:
            ids = st.multiselect("Select farmer_id(s) to delete", raw["farmer_id"].tolist())
            sure = st.checkbox("I understand deleted records cannot be recovered (export a CSV backup first).")
            if st.button("Delete selected", disabled=not (ids and sure)):
                n_del = db.delete_rows(ids)
                flash("success", f"Deleted {n_del} record(s).")
                changed()

    with t_io:
        st.markdown("**Import CSV**")
        st.caption("Required columns: " + ", ".join(C.DATA_COLUMNS) + ". farmer_id is optional (new codes are created). "
                   "Files containing columns that look like names, contacts or addresses are refused.")
        up = st.file_uploader("Choose a CSV file", type="csv", key="import_csv")
        if up is not None:
            try:
                new = pd.read_csv(up, keep_default_na=False, na_values=C.NA_VALUES)
            except Exception as ex:                                  # unreadable file
                new = None
                st.error(f"Could not read the file: {ex}")
            if new is not None:
                pii = db.find_pii_columns(new.columns)
                miss_cols = [c for c in C.DATA_COLUMNS if c not in new.columns]
                if pii:
                    st.error("Import blocked: these columns look like personal identifiers - remove them first: "
                             + ", ".join(pii))
                elif miss_cols:
                    st.error("Missing required columns: " + ", ".join(miss_cols))
                else:
                    st.success(f"File looks valid: {len(new)} rows. Preview:")
                    st.dataframe(new.head(8), hide_index=True)
                    mode = st.radio("Import mode", ["Add to existing records (skip duplicate farmer_ids)",
                                                    "Replace ALL existing records"])
                    replace = mode.startswith("Replace")
                    ok = st.checkbox("Yes, replace everything") if replace else True
                    if st.button("Import now", disabled=not ok):
                        if replace:
                            flash("success", f"Replaced all records with {db.replace_all(new)} imported rows.")
                        else:
                            a, s = db.append_df(new)
                            flash("success", f"Imported {a} new record(s); skipped {s} duplicate id(s).")
                        changed()

        st.markdown("**Export CSV**")
        e1, e2, e3 = st.columns(3)
        e1.download_button("⬇ All records", raw.to_csv(index=False).encode(), "bunawan_farmers_all.csv", "text/csv")
        e2.download_button("⬇ Filtered records", raw[raw["farmer_id"].isin(dff["farmer_id"])].to_csv(index=False).encode(),
                           "bunawan_farmers_filtered.csv", "text/csv")
        e3.download_button("⬇ Blank template", ",".join(C.COLUMNS) + "\n", "farmers_template.csv", "text/csv")

        st.markdown("**Reset to demo data**")
        sure = st.checkbox("Replace all records with 300 synthetic demo farmers")
        if st.button("Reset database", disabled=not sure):
            db.replace_all(generate_synthetic_data())
            flash("success", "Database reset to synthetic demo data.")
            changed()
        st.caption("On Streamlit Community Cloud the database file is temporary: it resets when the app restarts. "
                   "Export a CSV regularly, or connect MySQL/PostgreSQL for permanent storage.")


# ----------------------------------------------------------------------------
# PAGE 2: DATA EXPLORATION
# ----------------------------------------------------------------------------
def page_exploration():
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records (database)", len(raw))
    c2.metric("Records (filtered)", len(dff))
    c3.metric("Barangays", df["barangay"].nunique())
    c4.metric("Columns", len(C.COLUMNS))
    st.dataframe(dff.drop(columns=["age_rank", "tenure_score"]).head(20), hide_index=True)
    st.subheader("Summary statistics")
    st.dataframe(dff[["farm_size_ha", "years_farming", "assistance_count", "priority_points"]].describe().T.round(2))

    st.subheader("Distributions")
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="farm_size_ha", nbins=30, title="Farm size (ha)"))
        show(px.histogram(dff, x="age_group", color="sex", category_orders={"age_group": C.AGE_ORDER},
                          title="Farmers by age group and sex"))
        show(px.histogram(dff, x="land_tenure", color="land_tenure", title="Land tenure"))
    with b:
        show(px.histogram(dff, x="years_farming", nbins=25, title="Years of farming"))
        show(px.histogram(dff, x="crop_type", color="crop_type", title="Crop type"))
        show(px.histogram(dff, x="priority_level", color="priority_level", color_discrete_map=PRIORITY_COLORS,
                          category_orders={"priority_level": C.LEVELS}, title="Priority level (rule-based)"))

    st.subheader("Missing-value analysis (database records, before imputation)")
    mr = M.missing_report(raw)
    a, b = st.columns([1, 2])
    with a:
        table(mr)
    with b:
        show(px.bar(mr, x="column", y="percent", title="% missing per column"))
    st.caption("assistance_year is blank by design when assistance_type = None (not counted). Handling: numeric -> median "
               "(farm size by barangay, years by age group); categorical -> most frequent value; 'None' assistance forces count 0.")


# ----------------------------------------------------------------------------
# PAGE 3: DATA MINING ANALYSIS
# ----------------------------------------------------------------------------
def page_mining():
    with st.expander("How priority_level is defined (documented rule)", expanded=True):
        st.markdown(M.PRIORITY_RULE_MD)
    if not ready:
        st.warning("Data mining needs at least 40 records, 2+ priority levels and 3+ records per level. "
                   "Add or import more records.")
        return
    st.subheader("Classification: predicting priority_level")
    st.caption(f"80/20 stratified split (train={res['split'][0]}, test={res['split'][1]}), random_state=42, "
               f"Decision Tree max depth = {depth}. Weighted Precision / Recall / F1.")
    st.warning("priority_level is computed from attributes the models also receive, so high accuracy mostly shows that "
               "the models re-learn the rules (useful to validate and explain them); it is not proof of predicting an "
               "independent outcome. With real data, use MAO-validated priority labels if available.")
    table(res["metrics"])
    mm = res["metrics"].melt(id_vars="Model", var_name="Metric", value_name="Score")
    show(px.bar(mm, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1]))
    pick = st.radio("Show details for", list(res["cm"]), horizontal=True)
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(res["cm"][pick], index=C.LEVELS, columns=C.LEVELS)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Confusion matrix - {pick}"))
    with b:
        imp = res["importance"][pick].sort_values("importance")
        show(px.bar(imp, x="importance", y="feature", orientation="h", title=f"Feature importance - {pick}"))
    st.subheader("Decision Tree rules (readable text)")
    st.code(res["rules"], language="text")
    st.caption("Read top-down: each line is a yes/no test; 'class' at the end is the predicted priority level. "
               "age_group is coded 0 (18-29) to 4 (60+); name_X > 0.5 means the category is X.")

    st.divider()
    st.subheader("Clustering: K-Means on farmer profiles")
    st.caption("Features: age, farm size, years farming, assistance count, tenure, crop (one-hot) - all standardized. "
               "k = highest Silhouette Score (Elbow curve is supporting evidence).")
    a, b = st.columns(2)
    with a:
        show(px.line(x=km["ks"], y=km["inertia"], markers=True, labels=dict(x="k", y="Inertia (WCSS)"),
                     title="Elbow Method"))
    with b:
        f2 = px.line(x=km["ks"], y=km["sil"], markers=True, labels=dict(x="k", y="Silhouette score"),
                     title="Silhouette Score")
        f2.add_vline(x=km["best_k"], line_dash="dash", line_color="red")
        show(f2)
    st.success(f"Selected k = {km['best_k']}  |  Most underserved group: **{km['worst']}**")
    table(km["prof"])
    show(px.scatter(km["data"], x="pc1", y="pc2", color="cluster_label", title="Farmer clusters (2-D PCA view)",
                    labels=dict(pc1="Component 1", pc2="Component 2")))

    st.divider()
    st.subheader("Predict the priority level of a new farmer")
    p1, p2, p3 = st.columns(3)
    with p1:
        n_b = st.selectbox("Barangay ", sorted(set(C.BARANGAYS) | set(df["barangay"])))
        n_age = st.selectbox("Age group ", C.AGE_ORDER, index=2)
        n_sex = st.selectbox("Sex ", C.SEXES)
    with p2:
        n_size = st.number_input("Farm size (ha) ", 0.01, 500.0, 0.8, 0.25)
        n_crop = st.selectbox("Crop type ", C.CROPS)
        n_ten = st.selectbox("Land tenure ", C.TENURES, index=1)
    with p3:
        n_years = st.number_input("Years farming ", 0, 70, 8)
        n_type = st.selectbox("Assistance type ", C.ASSIST_TYPES, index=4)
        n_cnt = st.number_input("Assistance count ", 0, 50, 0)
    if n_type == "None":
        n_cnt = 0
    newrec = {"barangay": n_b, "age_group": n_age, "sex": n_sex, "farm_size_ha": n_size, "crop_type": n_crop,
              "land_tenure": n_ten, "years_farming": n_years, "assistance_type": n_type, "assistance_count": n_cnt}
    rows, total, rule_level = M.priority_breakdown(newrec)
    pred = M.predict_new(res, newrec)
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"### Rule-based priority: **{rule_level}** ({total} points)")
        table(pd.DataFrame(rows, columns=["Rule factor", "Points"]))
        st.markdown(f"Random Forest prediction: **{pred['rf']}**  |  Decision Tree prediction: **{pred['dt']}**")
    with r2:
        show(px.bar(x=pred["proba"].index, y=pred["proba"].values, color=pred["proba"].index,
                    color_discrete_map=PRIORITY_COLORS, labels=dict(x="Priority level", y="Random Forest probability"),
                    range_y=[0, 1], title="Prediction probabilities"))
    st.caption("The rule-based result is the official definition; the models learn the same pattern from the data.")


# ----------------------------------------------------------------------------
# PAGE 4: INTERACTIVE VISUALIZATION
# ----------------------------------------------------------------------------
def page_viz():
    cnt = dff.groupby(["barangay", "assistance_type"]).size().reset_index(name="farmers")
    show(px.bar(cnt, x="barangay", y="farmers", color="assistance_type", barmode="stack",
                title="Assistance by barangay and type (None = unassisted)"))
    a, b = st.columns(2)
    with a:
        jit = dff.assign(count_jitter=dff["assistance_count"] + np.random.default_rng(1).uniform(-0.15, 0.15, len(dff)))
        show(px.scatter(jit, x="farm_size_ha", y="count_jitter", color="land_tenure",
                        hover_data=["farmer_id", "barangay", "crop_type"],
                        title="Farm size vs assistance count (slightly jittered)",
                        labels=dict(count_jitter="assistance_count")))
        yr = dff[dff["assisted"] == 1].groupby(["assistance_year", "assistance_type"]).size().reset_index(name="farmers")
        show(px.bar(yr, x="assistance_year", y="farmers", color="assistance_type", title="Assistance given per year"))
    with b:
        show(px.box(dff, x="assistance_type", y="farm_size_ha", color="assistance_type",
                    title="Farm size by assistance type"))
        un = dff.groupby(["crop_type", "land_tenure"])["assisted"].mean().mul(100).round(1).reset_index()
        show(px.density_heatmap(un, x="land_tenure", y="crop_type", z="assisted", text_auto=True, histfunc="avg",
                                color_continuous_scale="Greens", title="% assisted by crop and tenure"))
    st.subheader("Drill-down by barangay")
    sel = st.selectbox("Choose a barangay", sorted(dff["barangay"].unique()))
    d = dff[dff["barangay"] == sel]
    x1, x2, x3 = st.columns(3)
    with x1:
        show(px.pie(d, names="crop_type", title=f"{sel}: crops"))
    with x2:
        show(px.histogram(d, x="age_group", color="assistance_type", category_orders={"age_group": C.AGE_ORDER},
                          title=f"{sel}: assistance by age group"))
    with x3:
        show(px.histogram(d, x="land_tenure", color="priority_level", color_discrete_map=PRIORITY_COLORS,
                          title=f"{sel}: priority by tenure"))
    st.dataframe(d.drop(columns=["age_rank", "tenure_score"]).sort_values("priority_points", ascending=False),
                 hide_index=True)


# ----------------------------------------------------------------------------
# PAGE 5: INTERPRETATION & INSIGHTS
# ----------------------------------------------------------------------------
def build_insights() -> list:
    out = []
    ten = dff.groupby("land_tenure")["assisted"].mean().mul(100)
    if {"Owner", "Tenant"} <= set(ten.index):
        out.append(f"Tenure gap: {ten['Owner']:.0f}% of owners received assistance versus {ten['Tenant']:.0f}% of tenants.")
    sz = dff.groupby("size_class")["assisted"].mean().mul(100)
    if len(sz) > 1:
        out.append("Farm-size gap: " + ", ".join(f"{k} = {v:.0f}% assisted" for k, v in sz.items()) + ".")
    bp = bprio.iloc[0]
    out.append(f"Most underserved barangay in the current selection: **{bp['barangay']}** ({bp['pct_assisted']:.0f}% "
               f"assisted, {bp['pct_high']:.0f}% of farmers are high priority).")
    hu = int(((dff["priority_level"] == "High") & (dff["assisted"] == 0)).sum())
    out.append(f"{hu} high-priority farmers have received no assistance at all.")
    if ready:
        top = km["prof"].iloc[0]
        out.append(f"K-Means found {km['best_k']} farmer profiles. The most underserved is {km['worst']}: typically "
                   f"{top['top_crop'].lower()} farmers, mostly age {top['top_age_group']}, averaging "
                   f"{top['avg_farm_ha']:.1f} ha and {top['avg_assist']:.1f} assistance record(s).")
        tf = res["importance"][best["Model"]].iloc[0]
        out.append(f"{best['Model']} reached {best['Accuracy'] * 100:.1f}% accuracy; its top factor is '{tf['feature']}' - "
                   "consistent with the rule definition of priority.")
    tc = dff[dff["assisted"] == 1]["assistance_type"].value_counts()
    if len(tc):
        out.append(f"Most common assistance: {tc.index[0]} ({tc.iloc[0]} farmers); least common: "
                   f"{tc.index[-1]} ({tc.iloc[-1]}).")
    return out


def page_insights():
    st.subheader("What the patterns mean (plain language)")
    for t in build_insights():
        st.markdown(f"- {t}")
    st.info("Insights are computed from the records currently in the database. With synthetic data they only demonstrate "
            "the method. Associations are not proof of cause.")
    with st.expander("How to read the model outputs"):
        st.markdown("- **Accuracy**: share of test farmers given the correct priority level.\n"
                    "- **Precision / Recall / F1**: quality per class, averaged (weighted).\n"
                    "- **Confusion matrix**: rows = actual, columns = predicted.\n"
                    "- **Feature importance**: which attributes drive the decisions.\n"
                    "- **Clusters**: groups of farmers with similar profiles; the one with the highest average priority "
                    "points is labelled most underserved.")


# ----------------------------------------------------------------------------
# PAGE 6: DECISION SUPPORT
# ----------------------------------------------------------------------------
def page_decision():
    st.subheader("Priority barangays")
    st.caption("Underserved index (0-100) = 50% share of high-priority farmers + 30% share unassisted + 20% low average "
               "assistance. Relative to the selected data.")
    table(bprio[["rank", "barangay", "tier", "underserved_index", "farmers", "pct_assisted", "pct_high", "high_priority",
                 "high_unassisted"]].round(1))
    show(px.bar(bprio, x="barangay", y="underserved_index", color="tier", title="Underserved index by barangay"))

    st.subheader("Priority farmer groups (high priority only)")
    grp = M.priority_groups(dff)
    table(grp) if len(grp) else st.info("No high-priority farmers in the current selection.")

    st.subheader("Recommended assistance and follow-up actions")
    table(bprio[["rank", "barangay", "recommended_action"]])

    st.subheader("Assistance allocation planner")
    slots = st.number_input("Assistance packages available in the next round", min_value=0, value=100, step=10)
    w = bprio["high_unassisted"] + 0.001
    plan = bprio[["barangay", "high_unassisted"]].copy()
    plan["suggested_packages"] = (slots * w / w.sum()).round(0).astype(int)
    table(plan)
    st.caption("Packages are shared in proportion to unassisted high-priority farmers. Adjust with MAO field knowledge.")

    st.subheader("Follow-up lists")
    last_year = dff["assistance_year"].max()
    stale = dff[(dff["assisted"] == 1) & (dff["assistance_year"] <= last_year - 3)] if pd.notna(last_year) else dff.iloc[0:0]
    todo = dff[(dff["priority_level"] == "High") & (dff["assisted"] == 0)][
        ["farmer_id", "barangay", "age_group", "sex", "crop_type", "land_tenure", "farm_size_ha", "priority_points"]]
    c1, c2 = st.columns(2)
    c1.metric("High priority, never assisted", len(todo))
    c2.metric("Last assisted 3+ years ago", len(stale))
    st.dataframe(todo.sort_values("priority_points", ascending=False), hide_index=True)
    st.download_button("⬇ Download follow-up list (CSV)", todo.to_csv(index=False).encode(),
                       "followup_high_priority_unassisted.csv", "text/csv")


# ----------------------------------------------------------------------------
# PAGE 7: REPORTING
# ----------------------------------------------------------------------------
def page_reporting():
    st.subheader("Download reports")
    summary = bprio[["rank", "barangay", "tier", "underserved_index", "farmers", "pct_assisted", "pct_high",
                     "high_unassisted", "recommended_action"]].round(2)
    insights = build_insights()
    fig1 = px.bar(bprio, x="barangay", y="underserved_index", color="tier", title="Underserved index by barangay")
    fig2 = px.bar(dff.groupby(["barangay", "assistance_type"]).size().reset_index(name="farmers"), x="barangay",
                  y="farmers", color="assistance_type", title="Assistance by barangay and type")
    sections = [("h1", "Bunawan Farmer Assistance Report"),
                ("p", f"Farmers analysed: {len(dff)} (of {len(raw)} in the database). Assisted: "
                      f"{dff['assisted'].mean() * 100:.1f}%. High-priority farmers: "
                      f"{int((dff['priority_level'] == 'High').sum())}."),
                ("h2", "Key insights"), ("bullets", [t.replace("**", "") for t in insights]),
                ("h2", "Priority rule"), ("p", "High priority = 6+ points: farm size <= 1 ha (2), 1-2 ha (1); tenant (2), "
                                               "lessee (1); no assistance (3), one time (1); age 60+ (1). Medium = 3-5, Low = 0-2."),
                ("h2", "Priority barangays and actions"), ("plot", fig1),
                ("table", summary), ("plot", fig2)]
    if ready:
        sections += [("h2", "Model performance (80/20 split)"), ("table", res["metrics"]),
                     ("p", "Note: priority_level is rule-based from the model inputs, so the models re-learn the rules."),
                     ("h2", f"Farmer clusters (k={km['best_k']}; most underserved: {km['worst']})"),
                     ("table", km["prof"])]
    if db.is_demo(raw):
        sections.append(("p", "NOTE: generated from SYNTHETIC demo data."))
    a, b, c, d_ = st.columns(4)
    a.download_button("⬇ Barangay summary (CSV)", summary.to_csv(index=False).encode(),
                      "bunawan_barangay_summary.csv", "text/csv")
    b.download_button("⬇ Filtered farmers (CSV)", dff.drop(columns=["age_rank", "tenure_score"]).to_csv(index=False).encode(),
                      "bunawan_filtered_farmers.csv", "text/csv")
    c.download_button("⬇ Report (HTML)", RP.render_html(sections).encode(), "bunawan_farmer_report.html", "text/html")
    d_.download_button("⬇ Report (Markdown)", RP.render_md(sections).encode(), "bunawan_farmer_report.md", "text/markdown")
    st.caption("Tip: open the HTML report in a browser and use Print -> Save as PDF (charts load once online).")
    with st.expander("Preview report"):
        st.markdown(RP.render_md(sections))


# ----------------------------------------------------------------------------
# ROUTER
# ----------------------------------------------------------------------------
if page == PAGES[0]:
    page_records()
elif not has_data:
    st.info("The database is empty. Go to Records Management to add records or import a CSV.")
elif dff.empty:
    st.warning("No records match the selected filters.")
elif page == PAGES[1]:
    page_exploration()
elif page == PAGES[2]:
    page_mining()
elif page == PAGES[3]:
    page_viz()
elif page == PAGES[4]:
    page_insights()
elif page == PAGES[5]:
    page_decision()
elif page == PAGES[6]:
    page_reporting()
else:
    deliverables.render(raw)

# ----------------------------------------------------------------------------
# RECOMMENDATION PANEL (bottom, every page)
# ----------------------------------------------------------------------------
if has_data and not bprio.empty:
    st.divider()
    st.subheader("📌 Recommendation panel")
    top = bprio.head(3)
    cols = st.columns(len(top))
    for col, (_, r) in zip(cols, top.iterrows()):
        with col:
            st.markdown(f"**#{int(r['rank'])} {r['barangay']}**  \n{r['tier']} - index {r['underserved_index']:.0f}")
            st.write(r["recommended_action"])
