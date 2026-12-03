"""deliverables.py - the 'Capstone Deliverables' page: maps the course deliverables table to this system."""
import pandas as pd
import streamlit as st

import config as C


def _table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def render(sample: pd.DataFrame):
    st.subheader("Capstone deliverables checklist")
    _table(pd.DataFrame({
        "Deliverable": ["Research title proposal", "Problem justification", "Dataset feasibility",
                        "Related literature", "Methodology", "System design",
                        "Expected decision-support outputs", "Research presentation"],
        "Where covered": ["Section 1 below", "Section 2 below", "Section 3 below + Data Exploration page",
                          "Section 4 below (fill in)", "Section 5 below + Data Mining page",
                          "Section 6 below + the whole system", "Section 7 below + Insights and Decision Support pages",
                          "Section 8 below"]}))

    with st.expander("1. Research title proposal (titles, domains, beneficiaries)", expanded=True):
        _table(pd.DataFrame({
            "Proposed title": [
                "Localized Farmer Assistance and Agricultural Information Management System with Data Mining-Based Assistance Prioritization and an Interactive Decision Support Dashboard for Farmers in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis System in Bunawan, Agusan del Sur",
                "Soil-Based Crop Suitability Classification Using Decision Tree Algorithm with an Interactive Decision Support Dashboard for Crop Planning in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage Monitoring System in Bunawan, Agusan del Sur"],
            "Domain": ["Agricultural information management + decision support", "Agriculture / social services",
                       "Agriculture / soil and crop planning", "Agriculture / post-harvest"],
            "Beneficiaries": ["Municipal Agriculture Office, farmers", "Municipal Agriculture Office, farmers' associations, LGU",
                              "Farmers, Municipal Agriculture Office", "Farmers, cooperatives, Municipal Agriculture Office"]}))
        st.caption("This system implements the first title. Keep the three titles your adviser requires.")

    with st.expander("2. Problem justification"):
        st.markdown(
            "The Municipal Agriculture Office keeps farmer and assistance records in manual lists. Officers cannot easily "
            "see which farmers or barangays are underserved, what types of farmers share similar needs, or who should get "
            "assistance first. Record keeping alone is not enough, so this system combines an information management "
            "module (anonymised records, search, import/export) with data mining and a decision support dashboard.")

    with st.expander("3. Dataset feasibility (source, sample records, attributes, access plan)"):
        st.markdown("**Planned source:** MAO farmer registry (e.g., RSBSA-based lists) and assistance distribution logs.")
        _table(pd.DataFrame({"Attribute": C.COLUMNS,
                             "Type": ["Anonymous code", "Categorical", "Ordinal", "Categorical", "Numeric (ha)",
                                      "Categorical", "Categorical", "Numeric", "Categorical", "Numeric (year)",
                                      "Numeric (count)"]}))
        st.markdown("**Sample records** (current database)")
        st.dataframe(sample.head(5), hide_index=True)
        st.markdown(
            "**Access plan:** (1) request letter / data-sharing agreement with the MAO; (2) receive an extract with "
            "**names, contact details and ID numbers removed** (the importer refuses files with such columns); "
            "(3) comply with the Data Privacy Act and school ethics requirements; (4) validate assistance coding with "
            "MAO staff; (5) use the synthetic data only for testing until real data arrives.")

    with st.expander("4. Related literature (to complete)"):
        st.markdown(
            "Add 8-15 peer-reviewed or official sources (APA 7). Suggested search topics:\n"
            "- agricultural information management systems for local government units\n"
            "- clustering (K-Means) and classification (Decision Tree, Random Forest) for beneficiary targeting\n"
            "- equity and targeting of agricultural assistance and subsidies in the Philippines\n"
            "- farmer registry systems (RSBSA) and decision support dashboards\n\n"
            "Existing systems to compare: RSBSA / DA farmer registry, LGU manual beneficiary lists. "
            "Verify every citation yourself before submitting.")

    with st.expander("5. Methodology (data mining techniques and evaluation metrics)"):
        _table(pd.DataFrame({
            "Step": ["Storage", "Preprocessing", "Priority labelling", "Classification", "Clustering", "Evaluation"],
            "Technique": ["SQLite database (swappable to MySQL/PostgreSQL)",
                          "Median/mode imputation; one-hot + ordinal encoding; scaling for K-Means",
                          "Transparent point rules (farm size, tenure, assistance, age) shown in the app",
                          "Decision Tree (readable rules) and Random Forest, 80/20 stratified split; new-record prediction",
                          "K-Means on farmer profiles; k via Elbow + Silhouette; most underserved cluster labelled",
                          "Accuracy, Precision, Recall, F1, confusion matrix, feature importance, silhouette score"]}))

    with st.expander("6. System design (wireframe, modules, architecture)"):
        st.graphviz_chart("""
        digraph G { rankdir=LR; node [shape=box, style=rounded];
          "MAO staff (add / edit / import)" -> "Records Management";
          "Records Management" -> "SQLite database";
          "SQLite database" -> "Preprocessing";
          "Preprocessing" -> "Data mining (rules, DT, RF, K-Means)";
          "Data mining (rules, DT, RF, K-Means)" -> "Decision support dashboard";
          "SQLite database" -> "Decision support dashboard";
          "Decision support dashboard" -> "MAO officers / LGU"; }
        """)
        _table(pd.DataFrame({
            "Module": ["Records Management", "Data Exploration", "Data Mining Analysis", "Interactive Visualization",
                       "Interpretation & Insights", "Decision Support", "Reporting"],
            "Purpose": ["Add, view, edit, delete, search, import/export anonymised records",
                        "Overview, summary statistics, distributions, missing values",
                        "Priority rules, models, tree rules, clusters, new-farmer prediction",
                        "Assistance by barangay/type, farm size vs assistance, drill-down",
                        "Plain-language findings", "Priority groups/barangays, actions, follow-up lists",
                        "CSV summary and HTML/Markdown report"]}))
        st.code("""+--------------------------------------------------------------+
| SIDEBAR: page navigation | filters (barangay, age, crop, tenure,|
|          assistance type) | data status                          |
+--------------------------------------------------------------+
| KPI: total farmers | % assisted | high priority | accuracy     |
+--------------------------------------------------------------+
| PAGE CONTENT (records table / charts / models / actions)     |
+--------------------------------------------------------------+
| RECOMMENDATION PANEL (top underserved barangays + actions)   |
+--------------------------------------------------------------+""", language="text")

    with st.expander("7. Expected decision-support outputs"):
        _table(pd.DataFrame({
            "Decision / intervention / policy": ["Which barangays receive the next assistance round first",
                                                 "Which farmer groups (tenure, size, crop) to target",
                                                 "Which assistance package fits each crop group",
                                                 "Which farmers need verification and follow-up",
                                                 "Priority level of a newly registered farmer"],
            "Supported by": ["Underserved index and tiers", "Farmer clusters + priority groups",
                             "Crop-based package recommendations", "Follow-up list (unassisted, high priority)",
                             "Rule score + model prediction for a new record"]}))

    with st.expander("8. Research presentation (oral defense)"):
        st.markdown(
            "**Suggested flow (10-12 min):** problem -> objectives -> dataset and privacy -> system design -> live demo "
            "(add a farmer, see priority prediction, mining page, decision page) -> insights -> limitations -> "
            "recommendations.\n\n"
            "**Likely panel questions:** How are the priority rules justified? Why is accuracy so high (the label comes "
            "from the same features)? How was k chosen? How do you protect farmer privacy? How will MAO keep the data "
            "updated? How does this scale beyond SQLite? What are the limits of synthetic data?")
