"""
mining.py - preprocessing, documented priority rules, classification, clustering and
decision-support helpers. No database or UI code lives here.
"""
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import config as C

SIZE_LABELS = ["Small (<=1 ha)", "Medium (1-3 ha)", "Large (>3 ha)"]
TENURE_SCORE = {"Owner": 0, "Lessee": 1, "Tenant": 2}

# Model features. priority_level is derived from several of these (see the documented rule).
F_NUM = ["farm_size_ha", "years_farming", "assistance_count"]
F_ORD = ["age_group"]
F_CAT = ["barangay", "sex", "crop_type", "land_tenure", "assistance_type"]
FEATURES = F_NUM + F_ORD + F_CAT

# Default starting package per crop (a planning default - adjust with MAO knowledge)
CROP_PACKAGE = {"Rice": "Seeds + Fertilizer", "Corn": "Seeds + Fertilizer", "Banana": "Training + Equipment",
                "Coconut": "Training + Fertilizer", "Vegetables": "Seeds + Training"}

PRIORITY_RULE_MD = """
**Priority points (0-8)** - higher means the farmer needs assistance sooner:

| Factor | Points |
|---|---|
| Farm size <= 1 ha | 2 |
| Farm size > 1 and <= 2 ha | 1 |
| Land tenure: Tenant | 2 |
| Land tenure: Lessee | 1 |
| Assistance received: none (count 0) | 3 |
| Assistance received: one time | 1 |
| Age group 60+ | 1 |

**High Priority** = 6 or more points - **Medium** = 3 to 5 - **Low** = 0 to 2.
Example: small farm (<= 1 ha) + tenant + no assistance = 2 + 2 + 3 = 7 points -> High Priority.
"""


# ----------------------------------------------------------------------------
# PREPROCESSING
# ----------------------------------------------------------------------------
def clean_text(raw: pd.DataFrame) -> pd.DataFrame:
    """Types, spelling/case, blanks -> NaN (no imputation yet)."""
    df = raw[C.COLUMNS].copy()
    for c in C.NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in C.TEXT_COLS:
        s = df[c].astype("object").where(df[c].notna(), np.nan)
        s = s.map(lambda v: str(v).strip() if isinstance(v, str) else v)
        df[c] = s.replace({"": np.nan}).str.title()
    df["age_group"] = df["age_group"].str.replace("–", "-", regex=False)
    return df


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Missing counts. assistance_year is blank by design when there is no assistance (not counted)."""
    d = clean_text(raw)
    miss = d.drop(columns=["farmer_id"]).isna().sum().astype(int)
    expected = ((d["assistance_type"] == "None") & d["assistance_year"].isna()).sum()
    miss["assistance_year"] = max(0, miss["assistance_year"] - int(expected))
    out = miss.rename("missing").to_frame()
    out["percent"] = (out["missing"] / max(len(d), 1) * 100).round(2)
    return out.reset_index().rename(columns={"index": "column"})


def priority_points(df: pd.DataFrame) -> pd.Series:
    """Documented rule-based score (0-8)."""
    pts = np.select([df["farm_size_ha"] <= 1.0, df["farm_size_ha"] <= 2.0], [2, 1], 0)
    pts = pts + df["land_tenure"].map({"Tenant": 2, "Lessee": 1, "Owner": 0}).fillna(0).values
    pts = pts + np.select([df["assistance_count"] == 0, df["assistance_count"] == 1], [3, 1], 0)
    pts = pts + (df["age_group"] == "60+").astype(int).values
    return pd.Series(pts, index=df.index)


def level_from_points(p):
    return np.select([np.asarray(p) >= 6, np.asarray(p) >= 3], ["High", "Medium"], "Low")


def priority_breakdown(rec: dict) -> tuple:
    """Explain the rule for ONE farmer: returns (list of (reason, points), total, level)."""
    rows = []
    size = rec["farm_size_ha"]
    rows.append((f"Farm size {size:g} ha", 2 if size <= 1 else 1 if size <= 2 else 0))
    rows.append((f"Land tenure: {rec['land_tenure']}", {"Tenant": 2, "Lessee": 1}.get(rec["land_tenure"], 0)))
    cnt = rec["assistance_count"]
    rows.append((f"Assistance received: {int(cnt)} time(s)", 3 if cnt == 0 else 1 if cnt == 1 else 0))
    rows.append((f"Age group {rec['age_group']}", 1 if rec["age_group"] == "60+" else 0))
    total = sum(p for _, p in rows)
    return rows, total, str(level_from_points(total))


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean, impute, derive features and the rule-based priority_level target."""
    df = clean_text(raw)
    for c in ["barangay", "age_group", "sex", "crop_type", "land_tenure", "assistance_type"]:
        df[c] = df[c].fillna(df[c].mode().iloc[0] if df[c].notna().any() else "Unknown")
    df["farm_size_ha"] = df["farm_size_ha"].fillna(df.groupby("barangay")["farm_size_ha"].transform("median")) \
        .fillna(df["farm_size_ha"].median())
    df["years_farming"] = df["years_farming"].fillna(df.groupby("age_group")["years_farming"].transform("median")) \
        .fillna(df["years_farming"].median())

    none = df["assistance_type"] == "None"
    df["assisted"] = (~none).astype(int)
    df.loc[none, "assistance_count"] = 0                        # business rule: no assistance -> count 0, no year
    df.loc[none, "assistance_year"] = np.nan
    med_count = df.loc[~none, "assistance_count"].median()
    med_year = df.loc[~none, "assistance_year"].median()
    df.loc[~none, "assistance_count"] = df.loc[~none, "assistance_count"].fillna(med_count if pd.notna(med_count) else 1)
    df.loc[~none, "assistance_year"] = df.loc[~none, "assistance_year"].fillna(med_year)
    df["assistance_count"] = df["assistance_count"].fillna(0).clip(lower=0).round().astype(int)
    df.loc[(~none) & (df["assistance_count"] == 0), "assistance_count"] = 1   # assisted means at least 1

    df["age_rank"] = df["age_group"].map({a: i for i, a in enumerate(C.AGE_ORDER)}).fillna(2).astype(float)
    df["tenure_score"] = df["land_tenure"].map(TENURE_SCORE).fillna(0).astype(float)
    df["size_class"] = pd.cut(df["farm_size_ha"], [-1, 1, 3, 1e9], labels=SIZE_LABELS).astype(str)
    df["priority_points"] = priority_points(df)
    df["priority_level"] = level_from_points(df["priority_points"])
    return df.reset_index(drop=True)


def is_ready(df: pd.DataFrame) -> bool:
    """Enough data for modelling? (at least 40 rows, 2+ priority levels, 3+ rows per level)"""
    vc = df["priority_level"].value_counts()
    return len(df) >= 40 and len(vc) >= 2 and vc.min() >= 3


# ----------------------------------------------------------------------------
# CLASSIFICATION
# ----------------------------------------------------------------------------
def _pre():
    return ColumnTransformer([
        ("num", "passthrough", F_NUM),
        ("ord", OrdinalEncoder(categories=[C.AGE_ORDER], handle_unknown="use_encoded_value", unknown_value=-1), F_ORD),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), F_CAT)])


@st.cache_data(show_spinner="Training Decision Tree and Random Forest...")
def train_models(df: pd.DataFrame, depth: int = 4) -> dict:
    X, y = df[FEATURES], df["priority_level"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models = {"Decision Tree": DecisionTreeClassifier(max_depth=depth, random_state=42),
              "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)}
    out = {"metrics": [], "cm": {}, "importance": {}, "split": (len(X_tr), len(X_te)), "rules": "", "pipes": {}}
    for name, clf in models.items():
        pipe = Pipeline([("pre", _pre()), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        out["metrics"].append({
            "Model": name, "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0)})
        out["cm"][name] = confusion_matrix(y_te, pred, labels=C.LEVELS)
        names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        agg = {}
        for n, v in imp.items():                                # sum one-hot columns back to the original feature
            base = next((c for c in F_CAT if n.startswith(c + "_")), n)
            agg[base] = agg.get(base, 0) + v
        out["importance"][name] = (pd.Series(agg).sort_values(ascending=False).rename("importance")
                                   .reset_index().rename(columns={"index": "feature"}))
        out["pipes"][name] = pipe
        if name == "Decision Tree":
            out["rules"] = export_text(pipe.named_steps["clf"], feature_names=names, decimals=2)
    out["metrics"] = pd.DataFrame(out["metrics"]).round(3)
    return out


def predict_new(res: dict, rec: dict) -> dict:
    """Predict the priority level of one new farmer record with both trained models."""
    one = pd.DataFrame([{k: rec[k] for k in FEATURES}])
    rf, dt = res["pipes"]["Random Forest"], res["pipes"]["Decision Tree"]
    proba = pd.Series(rf.predict_proba(one)[0], index=rf.classes_).reindex(C.LEVELS).fillna(0)
    return {"rf": rf.predict(one)[0], "dt": dt.predict(one)[0], "proba": proba}


# ----------------------------------------------------------------------------
# CLUSTERING (farmer profiles)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Clustering farmer profiles...")
def run_kmeans(df: pd.DataFrame) -> dict:
    X = df[["age_rank", "farm_size_ha", "years_farming", "assistance_count", "tenure_score"]].copy()
    X = X.join(pd.get_dummies(df["crop_type"], prefix="crop").astype(float))
    Xs = StandardScaler().fit_transform(X)                      # scaling is required for K-Means
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    best_k = ks[int(np.argmax(sil))]                             # highest Silhouette Score
    d = df.copy()
    d["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Xs)

    order = d.groupby("cluster")["priority_points"].mean().sort_values(ascending=False).index.tolist()
    tags = {}
    for rank, c in enumerate(order):                             # most underserved = highest average priority points
        suffix = "Most Underserved" if rank == 0 else ("Best Served" if rank == len(order) - 1 else "Partly Served")
        tags[c] = f"Cluster {c} - {suffix}"
    d["cluster_label"] = d["cluster"].map(tags)
    prof = (d.groupby("cluster_label")
            .agg(farmers=("barangay", "size"), avg_farm_ha=("farm_size_ha", "mean"), avg_years=("years_farming", "mean"),
                 avg_assist=("assistance_count", "mean"), pct_assisted=("assisted", "mean"),
                 avg_priority_pts=("priority_points", "mean"),
                 pct_tenant_lessee=("tenure_score", lambda s: (s > 0).mean()),
                 top_crop=("crop_type", lambda s: s.mode().iloc[0]),
                 top_age_group=("age_group", lambda s: s.mode().iloc[0])).reset_index())
    for c in ["pct_assisted", "pct_tenant_lessee"]:
        prof[c] *= 100
    prof = prof.round(2).sort_values("avg_priority_pts", ascending=False)
    xy = PCA(n_components=2, random_state=42).fit_transform(Xs)
    d["pc1"], d["pc2"] = xy[:, 0], xy[:, 1]
    return {"ks": ks, "inertia": inertia, "sil": sil, "best_k": best_k, "prof": prof, "worst": tags[order[0]],
            "data": d[["farmer_id", "cluster_label", "pc1", "pc2"]]}


# ----------------------------------------------------------------------------
# DECISION SUPPORT
# ----------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def barangay_priority(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(high=(df["priority_level"] == "High").astype(int), tenant=(df["land_tenure"] == "Tenant").astype(int),
                  high_unassisted=((df["priority_level"] == "High") & (df["assisted"] == 0)).astype(int))
    s = d.groupby("barangay").agg(farmers=("barangay", "size"), pct_assisted=("assisted", "mean"),
                                  avg_assist=("assistance_count", "mean"), avg_farm_ha=("farm_size_ha", "mean"),
                                  pct_high=("high", "mean"), pct_tenant=("tenant", "mean"),
                                  high_priority=("high", "sum"), high_unassisted=("high_unassisted", "sum")).reset_index()
    for c in ["pct_assisted", "pct_high", "pct_tenant"]:
        s[c] *= 100
    s["underserved_index"] = 100 * (0.5 * _norm(s["pct_high"]) + 0.3 * _norm(100 - s["pct_assisted"])
                                    + 0.2 * _norm(-s["avg_assist"]))
    s = s.sort_values("underserved_index", ascending=False).reset_index(drop=True)
    s.insert(0, "rank", s.index + 1)
    s["tier"] = pd.cut(s["underserved_index"], [-1, 33, 66, 101],
                       labels=["Priority 3 (Monitor)", "Priority 2 (High)", "Priority 1 (Critical)"]).astype(str)
    return s


def recommend(row, df: pd.DataFrame) -> str:
    sub = df[(df["barangay"] == row["barangay"]) & (df["priority_level"] == "High")]
    pool = sub if len(sub) else df[df["barangay"] == row["barangay"]]
    crop = pool["crop_type"].mode().iloc[0]
    acts = [f"Assistance: prioritise {CROP_PACKAGE.get(crop, 'Training')} for {crop.lower()} farmers"]
    if row["pct_tenant"] >= 30:
        acts.append("Tenure: many tenants - coordinate with DAR/LGU on tenure and leasing support")
    if row["high_unassisted"] > 0:
        acts.append(f"Follow-up: field-verify and enrol {int(row['high_unassisted'])} unassisted high-priority farmers")
    else:
        acts.append("Follow-up: monitor; no unassisted high-priority farmers")
    return " | ".join(acts)


def priority_groups(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    hp = df[df["priority_level"] == "High"]
    if hp.empty:
        return pd.DataFrame(columns=["land_tenure", "size_class", "crop_type", "farmers", "unassisted"])
    return (hp.groupby(["land_tenure", "size_class", "crop_type"])
            .agg(farmers=("farmer_id", "size"), unassisted=("assisted", lambda s: int((s == 0).sum())))
            .reset_index().sort_values("farmers", ascending=False).head(top))
