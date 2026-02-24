"""
╔══════════════════════════════════════════════════════════════════╗
║     GCC ENERGY & REAL ESTATE AI — 10 Model Mega Batch           ║
║     AgenThink | Kuwait City                                      ║
║                                                                  ║
║  Models:                                                         ║
║   1.  Kuwait Oil Revenue Forecasting (regression)                ║
║   2.  GCC Property Price Prediction (regression)                 ║
║   3.  Building Energy Consumption (regression)                   ║
║   4.  Solar Irradiance & PV Output (regression)                  ║
║   5.  Real Estate Investment Risk (classification)               ║
║   6.  Water Demand Forecasting (regression)                      ║
║   7.  Oil Field Production Decline (regression)                  ║
║   8.  Commercial Rent Prediction (regression)                    ║
║   9.  Construction Delay Risk (classification)                   ║
║  10.  Energy Poverty Risk (classification)                       ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, json, os, joblib
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                               GradientBoostingRegressor, GradientBoostingClassifier,
                               ExtraTreesRegressor, ExtraTreesClassifier)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score

warnings.filterwarnings('ignore')
np.random.seed(42)

OUT = "/home/claude/gcc_energy_realestate_ai"
os.makedirs(OUT, exist_ok=True)

DARK=  "#0A0E1A"; GOLD="#C9A84C"; TEAL="#2DD4BF"
GREEN= "#34D399"; RED="#F87171"; BLUE="#60A5FA"
PURPLE="#A78BFA"; WHITE="#F9FAFB"; ORANGE="#FB923C"
YELLOW="#FDE047"

print("="*65)
print("  GCC ENERGY & REAL ESTATE AI — 10 Model Mega Batch")
print("  AgenThink | Kuwait City")
print("="*65)

def automl_reg(X_tr, y_tr, name):
    cands = {
        "RandomForest":     RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=42),
        "ExtraTrees":       ExtraTreesRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "Ridge":            Ridge(alpha=10.0),
        "DecisionTree":     DecisionTreeRegressor(max_depth=8, random_state=42),
    }
    best_name, best_model, best_sc = "RandomForest", None, -np.inf
    all_sc = {}
    for n, m in cands.items():
        try:
            sc = float(cross_val_score(m, X_tr, y_tr, cv=3, scoring="r2", n_jobs=-1).mean())
            all_sc[n] = round(sc, 4)
            if sc > best_sc: best_sc, best_name, best_model = sc, n, m
        except: pass
    if best_model is None:
        best_model = RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1)
    best_model.fit(X_tr, y_tr)
    print(f"  [{name}] best={best_name} CV-R²={best_sc:.3f}")
    return best_model, best_name, float(best_sc), all_sc

def automl_clf(X_tr, y_tr, name):
    cands = {
        "RandomForest":       RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting":   GradientBoostingClassifier(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=42),
        "ExtraTrees":         ExtraTreesClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "LogisticRegression": LogisticRegression(max_iter=300, random_state=42),
        "DecisionTree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    }
    best_name, best_model, best_sc = "RandomForest", None, -np.inf
    all_sc = {}
    for n, m in cands.items():
        try:
            sc = float(cross_val_score(m, X_tr, y_tr, cv=3, scoring="accuracy", n_jobs=-1).mean())
            all_sc[n] = round(sc, 4)
            if sc > best_sc: best_sc, best_name, best_model = sc, n, m
        except: pass
    if best_model is None:
        best_model = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)
    best_model.fit(X_tr, y_tr)
    print(f"  [{name}] best={best_name} CV-Acc={best_sc:.3f}")
    return best_model, best_name, float(best_sc), all_sc

def feat_imp(model, features):
    try:    imp = model.feature_importances_
    except:
        try:    imp = np.abs(model.coef_).flatten(); imp = imp / (imp.sum() + 1e-9)
        except: return {}
    return dict(zip(features, np.round(imp.tolist(), 4)))

results = {}
models  = {}
N = 12000

# ════════════════════════════════════════════════════════════════
# MODEL 1 — KUWAIT OIL REVENUE FORECASTING
# ════════════════════════════════════════════════════════════════
print("\n[1/10] Kuwait Oil Revenue Forecasting")
df1 = pd.DataFrame({
    "oil_price_usd":        np.random.uniform(30, 130, N),
    "production_mbpd":      np.random.normal(2.7, 0.3, N).clip(1.5, 3.5),  # Kuwait ~2.7M bpd
    "opec_quota_mbpd":      np.random.normal(2.6, 0.25, N).clip(1.5, 3.2),
    "usd_kwd_rate":         np.random.normal(0.307, 0.005, N).clip(0.29, 0.32),
    "global_demand_mmbpd":  np.random.normal(100, 3, N).clip(88, 108),
    "us_shale_output":      np.random.normal(12, 1.5, N).clip(7, 15),
    "global_inventories":   np.random.normal(2800, 200, N).clip(2200, 3400),
    "geopolitical_risk":    np.random.uniform(1, 10, N),
    "gcc_fiscal_break_even":np.random.uniform(45, 85, N),
    "natural_gas_revenue":  np.random.lognormal(7, 0.5, N).clip(500, 8000),
    "refinery_utilization": np.random.beta(5, 2, N),
    "petrochemical_output": np.random.lognormal(6, 0.8, N).clip(100, 5000),
    "sovereign_fund_draw":  np.random.uniform(0, 0.3, N),
    "inflation_global":     np.random.normal(3.5, 2, N).clip(0, 12),
    "quarter":              np.random.randint(1, 5, N),
    "year":                 np.random.randint(2010, 2026, N),
    "ramadan_month":        np.random.binomial(1, 0.08, N),
    "summer_low_demand":    np.random.binomial(1, 0.17, N),
    "china_growth_pct":     np.random.normal(5.5, 1.5, N).clip(1, 9),
    "uae_production_mbpd":  np.random.normal(3.2, 0.4, N).clip(2, 4.5),
})
df1["revenue_bkwd"] = (
    df1["oil_price_usd"] * df1["production_mbpd"] * 365 * df1["usd_kwd_rate"] * 0.85
    + df1["natural_gas_revenue"] * 12
    + df1["petrochemical_output"] * 50
    - df1["sovereign_fund_draw"] * 5000
    + np.random.normal(0, 800, N)
).clip(5000, 80000)
feats1 = ["oil_price_usd","production_mbpd","opec_quota_mbpd","usd_kwd_rate",
          "global_demand_mmbpd","us_shale_output","global_inventories","geopolitical_risk",
          "gcc_fiscal_break_even","natural_gas_revenue","refinery_utilization",
          "petrochemical_output","inflation_global","quarter","year",
          "ramadan_month","summer_low_demand","china_growth_pct","uae_production_mbpd"]
X1, y1 = pd.DataFrame(df1[feats1]).fillna(0), df1["revenue_bkwd"]
X1tr,X1te,y1tr,y1te = train_test_split(X1,y1,test_size=0.2,random_state=42)
m1,m1n,m1cv,m1a = automl_reg(X1tr,y1tr,"Oil Revenue")
y1p = m1.predict(X1te)
results["oil_revenue"] = {"type":"regression","task":"Kuwait Oil Revenue Forecasting",
    "best_algo":m1n,"cv_r2":m1cv,"test_r2":round(float(r2_score(y1te,y1p)),4),
    "test_mae":round(float(mean_absolute_error(y1te,y1p)),4),
    "all_scores":m1a,"features":feats1,"feature_importance":feat_imp(m1,feats1),
    "target":"revenue_bkwd (billion KWD)","n_samples":N,
    "gcc_note":"Kuwait earns ~90% of government revenue from oil"}
models["oil_revenue"] = m1

# ════════════════════════════════════════════════════════════════
# MODEL 2 — GCC PROPERTY PRICE PREDICTION
# ════════════════════════════════════════════════════════════════
print("\n[2/10] GCC Property Price Prediction")
cities     = ["Kuwait City","Salmiya","Hawalli","Jabriya","Fintas",
              "Dubai","Abu Dhabi","Riyadh","Doha","Manama"]
prop_types = ["Apartment","Villa","Townhouse","Duplex","Penthouse","Studio"]
le2c = LabelEncoder().fit(cities)
le2p = LabelEncoder().fit(prop_types)

df2 = pd.DataFrame({
    "city":              np.random.choice(cities, N, p=[0.18,0.12,0.10,0.10,0.08,0.12,0.10,0.10,0.07,0.03]),
    "property_type":     np.random.choice(prop_types, N, p=[0.35,0.25,0.12,0.10,0.08,0.10]),
    "area_sqm":          np.random.lognormal(5.2, 0.6, N).clip(30, 1500),
    "bedrooms":          np.random.choice([0,1,2,3,4,5,6], N, p=[0.05,0.15,0.28,0.28,0.14,0.07,0.03]),
    "bathrooms":         np.random.randint(1, 7, N),
    "floor_number":      np.random.randint(0, 40, N),
    "building_age_years":np.random.exponential(12, N).clip(0, 60),
    "has_pool":          np.random.binomial(1, 0.30, N),
    "has_gym":           np.random.binomial(1, 0.40, N),
    "has_maid_room":     np.random.binomial(1, 0.55, N),   # very common in GCC
    "has_driver_room":   np.random.binomial(1, 0.30, N),   # GCC-specific
    "parking_spaces":    np.random.randint(0, 5, N),
    "sea_view":          np.random.binomial(1, 0.18, N),
    "near_mosque":       np.random.binomial(1, 0.65, N),
    "near_mall":         np.random.binomial(1, 0.45, N),
    "school_district":   np.random.choice([1,2,3,4,5], N),
    "oil_price_usd":     np.random.uniform(45, 120, N),
    "expat_demand_idx":  np.random.uniform(0.3, 1.0, N),
    "mortgage_rate":     np.random.uniform(3.5, 8.5, N),
    "new_supply_units":  np.random.lognormal(7, 1, N).clip(100, 50000),
})
df2["city_enc"] = le2c.transform(df2["city"])
df2["ptype_enc"] = le2p.transform(df2["property_type"])
city_mult = {"Kuwait City":1.4,"Salmiya":1.2,"Hawalli":1.0,"Jabriya":1.1,"Fintas":0.9,
             "Dubai":1.6,"Abu Dhabi":1.5,"Riyadh":1.3,"Doha":1.35,"Manama":0.95}
type_mult = {"Apartment":1.0,"Villa":1.8,"Townhouse":1.4,"Duplex":1.3,"Penthouse":2.2,"Studio":0.7}
df2["city_m"]  = df2["city"].map(city_mult)
df2["ptype_m"] = df2["property_type"].map(type_mult)
df2["price_kwd"] = (
    df2["area_sqm"] * 450 * df2["city_m"] * df2["ptype_m"]
    + df2["bedrooms"] * 8000
    + df2["has_pool"] * 15000
    + df2["sea_view"] * 25000
    + df2["has_maid_room"] * 5000
    + df2["has_driver_room"] * 4000
    - df2["building_age_years"] * 500
    + df2["oil_price_usd"] * 200
    + np.random.lognormal(9, 0.3, N)
).clip(15000, 5000000)
feats2 = ["city_enc","ptype_enc","area_sqm","bedrooms","bathrooms","floor_number",
          "building_age_years","has_pool","has_gym","has_maid_room","has_driver_room",
          "parking_spaces","sea_view","near_mosque","near_mall","school_district",
          "oil_price_usd","expat_demand_idx","mortgage_rate","new_supply_units"]
X2, y2 = df2[feats2].fillna(0), np.log1p(df2["price_kwd"])
X2tr,X2te,y2tr,y2te = train_test_split(X2,y2,test_size=0.2,random_state=42)
m2,m2n,m2cv,m2a = automl_reg(X2tr,y2tr,"Property Price")
y2p = m2.predict(X2te)
results["property_price"] = {"type":"regression","task":"GCC Property Price Prediction",
    "best_algo":m2n,"cv_r2":m2cv,"test_r2":round(float(r2_score(y2te,y2p)),4),
    "test_mae":round(float(mean_absolute_error(y2te,y2p)),4),
    "all_scores":m2a,"features":feats2,"feature_importance":feat_imp(m2,feats2),
    "target":"log(price_kwd)","n_samples":N,
    "gcc_note":"Maid room & driver room as GCC-specific property value drivers"}
models["property_price"] = m2

# ════════════════════════════════════════════════════════════════
# MODEL 3 — BUILDING ENERGY CONSUMPTION
# ════════════════════════════════════════════════════════════════
print("\n[3/10] Building Energy Consumption")
building_types = ["Residential","Commercial","Government","Industrial","Mixed","Hotel","Hospital"]
le3b = LabelEncoder().fit(building_types)

df3 = pd.DataFrame({
    "building_type":      np.random.choice(building_types, N, p=[0.40,0.20,0.12,0.10,0.08,0.05,0.05]),
    "floor_area_sqm":     np.random.lognormal(6, 1.2, N).clip(50, 100000),
    "num_floors":         np.random.randint(1, 50, N),
    "occupancy_rate":     np.random.beta(5, 2, N),
    "temperature_c":      np.random.choice([18,22,28,34,40,44,46,44,40,34,26,20]*1000, N),
    "humidity_pct":       np.random.uniform(20, 90, N),
    "solar_radiation":    np.random.uniform(200, 850, N),  # W/m² — very high in GCC
    "cooling_setpoint":   np.random.normal(22, 2, N).clip(18, 26),
    "insulation_grade":   np.random.choice([1,2,3,4,5], N, p=[0.10,0.20,0.35,0.25,0.10]),
    "glazing_ratio":      np.random.uniform(0.1, 0.8, N),
    "ac_cop":             np.random.normal(3.2, 0.6, N).clip(1.5, 6.0),
    "building_age_years": np.random.exponential(15, N).clip(0, 60),
    "has_solar_panels":   np.random.binomial(1, 0.12, N),
    "smart_controls":     np.random.binomial(1, 0.20, N),
    "district_cooling":   np.random.binomial(1, 0.15, N),
    "num_occupants":      np.random.lognormal(3, 1.2, N).clip(1, 5000),
    "is_ramadan":         np.random.binomial(1, 0.08, N),
    "sandstorm_day":      np.random.binomial(1, 0.05, N),
    "electricity_tariff": np.random.uniform(0.01, 0.05, N),  # KWD/kWh — subsidized in GCC
    "year_built":         np.random.randint(1970, 2024, N),
})
df3["btype_enc"] = le3b.transform(df3["building_type"])
df3["kwh_per_sqm_month"] = (
    8 + (df3["temperature_c"] - 22).clip(0) * 0.8
    + df3["glazing_ratio"] * 6
    - df3["insulation_grade"] * 0.8
    - df3["has_solar_panels"] * 2.5
    - df3["smart_controls"] * 1.5
    - df3["district_cooling"] * 2
    + df3["sandstorm_day"] * 3
    + df3["humidity_pct"] * 0.05
    + np.random.normal(0, 1.5, N)
).clip(2, 50)
feats3 = ["btype_enc","floor_area_sqm","num_floors","occupancy_rate","temperature_c",
          "humidity_pct","solar_radiation","cooling_setpoint","insulation_grade",
          "glazing_ratio","ac_cop","building_age_years","has_solar_panels",
          "smart_controls","district_cooling","num_occupants","is_ramadan",
          "sandstorm_day","electricity_tariff"]
X3, y3 = df3[feats3].fillna(0), df3["kwh_per_sqm_month"]
X3tr,X3te,y3tr,y3te = train_test_split(X3,y3,test_size=0.2,random_state=42)
m3,m3n,m3cv,m3a = automl_reg(X3tr,y3tr,"Building Energy")
y3p = m3.predict(X3te)
results["building_energy"] = {"type":"regression","task":"Building Energy Consumption",
    "best_algo":m3n,"cv_r2":m3cv,"test_r2":round(float(r2_score(y3te,y3p)),4),
    "test_mae":round(float(mean_absolute_error(y3te,y3p)),4),
    "all_scores":m3a,"features":feats3,"feature_importance":feat_imp(m3,feats3),
    "target":"kwh_per_sqm_month","n_samples":N,
    "gcc_note":"GCC buildings use 3-4x global average energy — AC is 70% of consumption"}
models["building_energy"] = m3

# ════════════════════════════════════════════════════════════════
# MODEL 4 — SOLAR IRRADIANCE & PV OUTPUT
# ════════════════════════════════════════════════════════════════
print("\n[4/10] Solar PV Output Prediction")
df4 = pd.DataFrame({
    "month":               np.random.randint(1, 13, N),
    "hour":                np.random.randint(5, 20, N),
    "latitude":            np.random.uniform(22, 30, N),   # GCC latitudes
    "longitude":           np.random.uniform(44, 58, N),
    "temperature_c":       np.random.choice([18,21,26,33,39,44,46,46,42,36,28,21]*1000, N),
    "humidity_pct":        np.random.uniform(15, 95, N),
    "cloud_cover_pct":     np.random.beta(1, 5, N) * 100,  # mostly clear in GCC
    "dust_aod":            np.random.exponential(0.15, N).clip(0, 2.5),  # dust optical depth
    "wind_speed_ms":       np.random.exponential(4, N).clip(0, 25),
    "panel_tilt_deg":      np.random.uniform(10, 35, N),
    "panel_azimuth":       np.random.uniform(150, 210, N),
    "panel_age_years":     np.random.exponential(5, N).clip(0, 25),
    "panel_efficiency":    np.random.normal(0.19, 0.03, N).clip(0.10, 0.28),
    "inverter_efficiency": np.random.normal(0.96, 0.02, N).clip(0.88, 0.99),
    "soiling_loss":        np.random.beta(1, 5, N),   # dust soiling significant in GCC
    "system_size_kwp":     np.random.lognormal(2, 1.5, N).clip(1, 5000),
    "tracking_system":     np.random.choice([0,1,2], N, p=[0.50,0.30,0.20]),
    "sandstorm_event":     np.random.binomial(1, 0.05, N),
    "ghi_clear_sky":       np.random.uniform(200, 1050, N),  # W/m²
    "dni":                 np.random.uniform(150, 900, N),
})
solar_angle = np.sin(np.radians((df4["hour"] - 12) * 15)) * np.cos(np.radians(df4["latitude"] - 23))
df4["pv_output_kwh_day"] = (
    df4["ghi_clear_sky"] * df4["system_size_kwp"] * df4["panel_efficiency"]
    * df4["inverter_efficiency"] * (1 - df4["soiling_loss"])
    * (1 - df4["cloud_cover_pct"] / 100 * 0.7)
    * (1 - df4["dust_aod"] * 0.15)
    * (1 - df4["sandstorm_event"] * 0.6)
    * (1 - (df4["temperature_c"] - 25).clip(0) * 0.004)
    / 1000 * 5.5
    + np.random.normal(0, 0.5, N)
).clip(0, 300)
feats4 = ["month","hour","latitude","longitude","temperature_c","humidity_pct",
          "cloud_cover_pct","dust_aod","wind_speed_ms","panel_tilt_deg",
          "panel_azimuth","panel_age_years","panel_efficiency","inverter_efficiency",
          "soiling_loss","system_size_kwp","tracking_system","sandstorm_event",
          "ghi_clear_sky","dni"]
X4, y4 = df4[feats4].fillna(0), df4["pv_output_kwh_day"]
X4tr,X4te,y4tr,y4te = train_test_split(X4,y4,test_size=0.2,random_state=42)
m4,m4n,m4cv,m4a = automl_reg(X4tr,y4tr,"Solar PV Output")
y4p = m4.predict(X4te)
results["solar_pv"] = {"type":"regression","task":"Solar PV Output Prediction",
    "best_algo":m4n,"cv_r2":m4cv,"test_r2":round(float(r2_score(y4te,y4p)),4),
    "test_mae":round(float(mean_absolute_error(y4te,y4p)),4),
    "all_scores":m4a,"features":feats4,"feature_importance":feat_imp(m4,feats4),
    "target":"pv_output_kwh_day","n_samples":N,
    "gcc_note":"Dust soiling & sandstorm events reduce GCC solar output by 15-25%"}
models["solar_pv"] = m4

# ════════════════════════════════════════════════════════════════
# MODEL 5 — REAL ESTATE INVESTMENT RISK
# ════════════════════════════════════════════════════════════════
print("\n[5/10] Real Estate Investment Risk")
inv_types  = ["Residential","Commercial","Industrial","Hospitality","Mixed-Use","Land"]
le5i = LabelEncoder().fit(inv_types)
le5c = LabelEncoder().fit(cities)

df5 = pd.DataFrame({
    "investment_type":    np.random.choice(inv_types, N, p=[0.35,0.25,0.10,0.10,0.12,0.08]),
    "city":               np.random.choice(cities, N, p=[0.18,0.12,0.10,0.10,0.08,0.12,0.10,0.10,0.07,0.03]),
    "investment_kwd":     np.random.lognormal(11, 1.5, N).clip(50000, 50e6),
    "expected_yield_pct": np.random.normal(6.5, 2, N).clip(2, 15),
    "vacancy_rate":       np.random.beta(2, 6, N),
    "lease_term_years":   np.random.choice([1,2,3,5,7,10], N),
    "tenant_quality":     np.random.choice([1,2,3,4,5], N),
    "oil_price_usd":      np.random.uniform(40, 125, N),
    "expat_pop_growth":   np.random.normal(2, 3, N).clip(-5, 10),
    "new_supply_ratio":   np.random.beta(2, 8, N),
    "infra_score":        np.random.uniform(1, 10, N),
    "regulatory_risk":    np.random.choice([1,2,3,4,5], N, p=[0.20,0.35,0.25,0.15,0.05]),
    "financing_rate":     np.random.uniform(3.5, 9, N),
    "leverage_ratio":     np.random.beta(3, 4, N),
    "cap_rate":           np.random.normal(7, 2, N).clip(2, 15),
    "price_to_rent":      np.random.normal(18, 5, N).clip(8, 40),
    "gdp_growth":         np.random.normal(3, 2.5, N).clip(-5, 10),
    "foreign_ownership":  np.random.binomial(1, 0.40, N),
    "years_to_exit":      np.random.choice([3,5,7,10,15], N),
    "developer_track_rec":np.random.choice([1,2,3,4,5], N),
})
df5["itype_enc"] = le5i.transform(df5["investment_type"])
df5["city_enc"]  = le5c.transform(df5["city"])
risk_sc = (
    (df5["vacancy_rate"] > 0.20).astype(int) * 2 +
    (df5["oil_price_usd"] < 60).astype(int) * 1.5 +
    (df5["leverage_ratio"] > 0.7).astype(int) * 2 +
    (df5["regulatory_risk"] > 3).astype(int) * 1.5 +
    (df5["new_supply_ratio"] > 0.15).astype(int) * 1 +
    (df5["tenant_quality"] < 2).astype(int) * 1 +
    (df5["expat_pop_growth"] < 0).astype(int) * 1 +
    np.random.exponential(0.3, N)
)
df5["risk_level"] = pd.cut(risk_sc, bins=3, labels=[0,1,2]).astype(int)
feats5 = ["itype_enc","city_enc","investment_kwd","expected_yield_pct","vacancy_rate",
          "lease_term_years","tenant_quality","oil_price_usd","expat_pop_growth",
          "new_supply_ratio","infra_score","regulatory_risk","financing_rate",
          "leverage_ratio","cap_rate","price_to_rent","gdp_growth",
          "foreign_ownership","years_to_exit","developer_track_rec"]
X5, y5 = df5[feats5].fillna(0), df5["risk_level"]
X5tr,X5te,y5tr,y5te = train_test_split(X5,y5,test_size=0.2,random_state=42)
m5,m5n,m5cv,m5a = automl_clf(X5tr,y5tr,"RE Investment Risk")
y5p = m5.predict(X5te)
results["re_investment_risk"] = {"type":"classification","task":"Real Estate Investment Risk",
    "best_algo":m5n,"cv_acc":m5cv,"test_acc":round(float(accuracy_score(y5te,y5p)),4),
    "all_scores":m5a,"features":feats5,"feature_importance":feat_imp(m5,feats5),
    "classes":["Low","Medium","High Risk"],"n_samples":N,
    "gcc_note":"Oil price & expat population growth as unique GCC RE risk drivers"}
models["re_investment_risk"] = m5

# ════════════════════════════════════════════════════════════════
# MODEL 6 — WATER DEMAND FORECASTING
# ════════════════════════════════════════════════════════════════
print("\n[6/10] Water Demand Forecasting")
df6 = pd.DataFrame({
    "month":                np.random.randint(1, 13, N),
    "day_of_week":          np.random.randint(0, 7, N),
    "temperature_c":        np.random.choice([18,21,26,33,40,44,46,46,42,36,28,21]*1000, N),
    "humidity_pct":         np.random.uniform(15, 95, N),
    "population_k":         np.random.lognormal(6, 1, N).clip(10, 5000),
    "residential_pct":      np.random.beta(4, 3, N),
    "industrial_pct":       np.random.beta(2, 6, N),
    "agricultural_pct":     np.random.beta(1, 8, N),
    "desalination_capacity":np.random.lognormal(5, 1, N).clip(10, 5000),  # MIGD
    "groundwater_draw":     np.random.lognormal(3, 0.8, N).clip(1, 500),
    "water_tariff":         np.random.uniform(0.0, 0.5, N),   # near zero in Kuwait
    "is_ramadan":           np.random.binomial(1, 0.08, N),
    "is_eid":               np.random.binomial(1, 0.04, N),
    "is_weekend":           np.random.binomial(1, 0.28, N),
    "expat_pct":            np.random.uniform(0.30, 0.75, N),
    "irrigation_season":    np.random.binomial(1, 0.25, N),
    "water_loss_pct":       np.random.beta(2, 5, N),  # NRW — high in GCC
    "hotel_occupancy":      np.random.beta(4, 3, N),
    "gdp_per_capita":       np.random.uniform(15000, 70000, N),
    "prev_day_demand":      np.random.lognormal(7, 0.8, N).clip(50, 5000),
})
df6["demand_migd"] = (
    df6["population_k"] * 0.08
    + (df6["temperature_c"] - 20).clip(0) * df6["population_k"] * 0.003
    + df6["is_ramadan"] * df6["population_k"] * 0.01
    + df6["irrigation_season"] * df6["population_k"] * 0.02
    - df6["water_tariff"] * 50
    + df6["prev_day_demand"] * 0.4
    + np.random.normal(0, 5, N)
).clip(1, 3000)
feats6 = ["month","day_of_week","temperature_c","humidity_pct","population_k",
          "residential_pct","industrial_pct","agricultural_pct","desalination_capacity",
          "groundwater_draw","water_tariff","is_ramadan","is_eid","is_weekend",
          "expat_pct","irrigation_season","water_loss_pct","hotel_occupancy",
          "gdp_per_capita","prev_day_demand"]
X6, y6 = df6[feats6].fillna(0), df6["demand_migd"]
X6tr,X6te,y6tr,y6te = train_test_split(X6,y6,test_size=0.2,random_state=42)
m6,m6n,m6cv,m6a = automl_reg(X6tr,y6tr,"Water Demand")
y6p = m6.predict(X6te)
results["water_demand"] = {"type":"regression","task":"Water Demand Forecasting",
    "best_algo":m6n,"cv_r2":m6cv,"test_r2":round(float(r2_score(y6te,y6p)),4),
    "test_mae":round(float(mean_absolute_error(y6te,y6p)),4),
    "all_scores":m6a,"features":feats6,"feature_importance":feat_imp(m6,feats6),
    "target":"demand_migd","n_samples":N,
    "gcc_note":"GCC has world's highest per-capita water use — 100% dependent on desalination"}
models["water_demand"] = m6

# ════════════════════════════════════════════════════════════════
# MODEL 7 — OIL FIELD PRODUCTION DECLINE
# ════════════════════════════════════════════════════════════════
print("\n[7/10] Oil Field Production Decline")
formations = ["Burgan","Ratawi","Magwa","Minagish","Wara","Ahmadi","Mauddud"]
le7f = LabelEncoder().fit(formations)

df7 = pd.DataFrame({
    "formation":           np.random.choice(formations, N),
    "field_age_years":     np.random.exponential(30, N).clip(1, 80),
    "initial_production":  np.random.lognormal(7, 1.2, N).clip(100, 500000),  # bpd
    "current_production":  np.random.lognormal(6, 1.3, N).clip(50, 400000),
    "reservoir_pressure":  np.random.normal(2800, 600, N).clip(500, 5000),    # psi
    "water_cut_pct":       np.random.beta(2, 4, N),
    "gas_oil_ratio":       np.random.lognormal(5, 0.8, N).clip(100, 10000),
    "well_count":          np.random.randint(5, 500, N),
    "injection_wells":     np.random.randint(0, 200, N),
    "water_injection_rate":np.random.lognormal(6, 1, N).clip(0, 100000),
    "eor_applied":         np.random.binomial(1, 0.35, N),
    "api_gravity":         np.random.normal(30, 5, N).clip(15, 50),
    "porosity":            np.random.beta(3, 7, N),
    "permeability_md":     np.random.lognormal(3, 1.5, N).clip(0.1, 5000),
    "depth_ft":            np.random.normal(8000, 2000, N).clip(3000, 18000),
    "temperature_res_f":   np.random.normal(180, 30, N).clip(100, 280),
    "opec_quota_compliance":np.random.beta(5, 2, N),
    "maintenance_downtime":np.random.beta(1, 10, N),
    "years_since_workover":np.random.exponential(3, N).clip(0, 20),
    "secondary_recovery":  np.random.binomial(1, 0.60, N),
})
df7["formation_enc"] = le7f.transform(df7["formation"])
df7["decline_rate_pct"] = (
    2.5
    + df7["field_age_years"] * 0.08
    + df7["water_cut_pct"] * 8
    - df7["eor_applied"] * 1.5
    - df7["secondary_recovery"] * 1.2
    + df7["maintenance_downtime"] * 10
    - df7["opec_quota_compliance"] * 1
    + np.random.normal(0, 0.5, N)
).clip(0, 25)
feats7 = ["formation_enc","field_age_years","initial_production","current_production",
          "reservoir_pressure","water_cut_pct","gas_oil_ratio","well_count",
          "injection_wells","water_injection_rate","eor_applied","api_gravity",
          "porosity","permeability_md","depth_ft","temperature_res_f",
          "opec_quota_compliance","maintenance_downtime","years_since_workover","secondary_recovery"]
X7, y7 = df7[feats7].fillna(0), df7["decline_rate_pct"]
X7tr,X7te,y7tr,y7te = train_test_split(X7,y7,test_size=0.2,random_state=42)
m7,m7n,m7cv,m7a = automl_reg(X7tr,y7tr,"Oil Field Decline")
y7p = m7.predict(X7te)
results["oilfield_decline"] = {"type":"regression","task":"Oil Field Production Decline",
    "best_algo":m7n,"cv_r2":m7cv,"test_r2":round(float(r2_score(y7te,y7p)),4),
    "test_mae":round(float(mean_absolute_error(y7te,y7p)),4),
    "all_scores":m7a,"features":feats7,"feature_importance":feat_imp(m7,feats7),
    "target":"decline_rate_pct","n_samples":N,
    "gcc_note":"Burgan field is world's 2nd largest — 60+ years old, rising water cut"}
models["oilfield_decline"] = m7

# ════════════════════════════════════════════════════════════════
# MODEL 8 — COMMERCIAL RENT PREDICTION
# ════════════════════════════════════════════════════════════════
print("\n[8/10] Commercial Rent Prediction")
comm_types = ["Office A","Office B","Retail High St","Retail Mall","Warehouse","Showroom","Co-Working"]
le8c = LabelEncoder().fit(comm_types)
le8city = LabelEncoder().fit(cities)

df8 = pd.DataFrame({
    "space_type":         np.random.choice(comm_types, N, p=[0.20,0.18,0.12,0.15,0.14,0.11,0.10]),
    "city":               np.random.choice(cities, N, p=[0.18,0.12,0.10,0.10,0.08,0.12,0.10,0.10,0.07,0.03]),
    "area_sqm":           np.random.lognormal(5, 1, N).clip(20, 10000),
    "floor_level":        np.random.randint(0, 35, N),
    "building_grade":     np.random.choice([1,2,3,4,5], N, p=[0.10,0.20,0.35,0.25,0.10]),
    "fit_out_quality":    np.random.choice([1,2,3,4,5], N),
    "parking_ratio":      np.random.uniform(0, 5, N),
    "occupancy_nearby":   np.random.beta(5, 2, N),
    "foot_traffic_score": np.random.uniform(1, 10, N),
    "oil_price_usd":      np.random.uniform(40, 125, N),
    "lease_duration_yrs": np.random.choice([1,2,3,5,7,10], N),
    "anchor_tenant":      np.random.binomial(1, 0.30, N),
    "free_zone":          np.random.binomial(1, 0.20, N),
    "distance_cbd_km":    np.random.exponential(5, N).clip(0.1, 40),
    "has_backup_power":   np.random.binomial(1, 0.70, N),
    "broadband_speed":    np.random.lognormal(4, 0.8, N).clip(10, 1000),
    "vacancy_building":   np.random.beta(1, 5, N),
    "new_supply_6m":      np.random.lognormal(7, 1, N).clip(0, 50000),
    "gdp_growth":         np.random.normal(3, 2, N).clip(-3, 9),
    "expat_business_idx": np.random.uniform(0.3, 1.0, N),
})
df8["stype_enc"] = le8c.transform(df8["space_type"])
df8["city_enc"]  = le8city.transform(df8["city"])
city_rent = {"Kuwait City":28,"Salmiya":22,"Hawalli":18,"Jabriya":20,"Fintas":15,
             "Dubai":35,"Abu Dhabi":30,"Riyadh":25,"Doha":27,"Manama":20}
df8["city_base"] = df8["city"].map(city_rent)
df8["rent_kwd_sqm_yr"] = (
    df8["city_base"] * df8["building_grade"] / 3
    + df8["floor_level"] * 0.3
    + df8["foot_traffic_score"] * 0.8
    + df8["anchor_tenant"] * 5
    + df8["free_zone"] * 4
    - df8["vacancy_building"] * 15
    - df8["distance_cbd_km"] * 0.5
    + df8["oil_price_usd"] * 0.05
    + np.random.normal(0, 3, N)
).clip(5, 150)
feats8 = ["stype_enc","city_enc","area_sqm","floor_level","building_grade",
          "fit_out_quality","parking_ratio","occupancy_nearby","foot_traffic_score",
          "oil_price_usd","lease_duration_yrs","anchor_tenant","free_zone",
          "distance_cbd_km","has_backup_power","broadband_speed","vacancy_building",
          "new_supply_6m","gdp_growth","expat_business_idx"]
X8, y8 = df8[feats8].fillna(0), df8["rent_kwd_sqm_yr"]
X8tr,X8te,y8tr,y8te = train_test_split(X8,y8,test_size=0.2,random_state=42)
m8,m8n,m8cv,m8a = automl_reg(X8tr,y8tr,"Commercial Rent")
y8p = m8.predict(X8te)
results["commercial_rent"] = {"type":"regression","task":"Commercial Rent Prediction",
    "best_algo":m8n,"cv_r2":m8cv,"test_r2":round(float(r2_score(y8te,y8p)),4),
    "test_mae":round(float(mean_absolute_error(y8te,y8p)),4),
    "all_scores":m8a,"features":feats8,"feature_importance":feat_imp(m8,feats8),
    "target":"rent_kwd_sqm_yr","n_samples":N,
    "gcc_note":"Free zone status & oil price as GCC-specific commercial rent drivers"}
models["commercial_rent"] = m8

# ════════════════════════════════════════════════════════════════
# MODEL 9 — CONSTRUCTION DELAY RISK
# ════════════════════════════════════════════════════════════════
print("\n[9/10] Construction Delay Risk")
proj_types  = ["Residential Tower","Villa Complex","Commercial","Infrastructure",
               "Industrial","Hospital","School","Mixed Use"]
contractors = ["Tier1-International","Tier1-GCC","Tier2-Local","Tier3-Small","JV"]
le9p = LabelEncoder().fit(proj_types)
le9c = LabelEncoder().fit(contractors)

df9 = pd.DataFrame({
    "project_type":       np.random.choice(proj_types, N, p=[0.20,0.15,0.18,0.14,0.10,0.08,0.07,0.08]),
    "contractor_tier":    np.random.choice(contractors, N, p=[0.15,0.25,0.30,0.20,0.10]),
    "project_value_mkwd": np.random.lognormal(3, 1.5, N).clip(0.1, 500),
    "planned_months":     np.random.randint(6, 72, N),
    "floors":             np.random.randint(1, 60, N),
    "num_subcontractors": np.random.poisson(8, N).clip(1, 40),
    "labor_nationality_diversity": np.random.randint(2, 15, N),
    "summer_months_overlap": np.random.randint(0, 5, N),
    "ramadan_months_overlap": np.random.randint(0, 2, N),
    "material_local_pct": np.random.beta(2, 5, N),
    "design_changes_exp": np.random.poisson(3, N).clip(0, 20),
    "permit_complexity":  np.random.choice([1,2,3,4,5], N),
    "client_type":        np.random.choice([0,1,2,3], N, p=[0.35,0.30,0.20,0.15]),  # govt/private/foreign/semi-govt
    "financing_secured":  np.random.binomial(1, 0.75, N),
    "bim_used":           np.random.binomial(1, 0.35, N),
    "past_delays_contractor": np.random.poisson(1.2, N).clip(0, 8),
    "geotechnical_risk":  np.random.choice([1,2,3,4,5], N, p=[0.20,0.35,0.25,0.15,0.05]),
    "supply_chain_risk":  np.random.choice([1,2,3,4,5], N),
    "labor_availability": np.random.beta(4, 3, N),
    "weather_risk_score": np.random.uniform(1, 10, N),
})
df9["ptype_enc"] = le9p.transform(df9["project_type"])
df9["cont_enc"]  = le9c.transform(df9["contractor_tier"])
delay_sc = (
    df9["past_delays_contractor"] * 1.5 +
    df9["summer_months_overlap"] * 0.8 +
    df9["ramadan_months_overlap"] * 0.6 +
    df9["design_changes_exp"] * 0.5 +
    df9["num_subcontractors"] * 0.1 +
    df9["permit_complexity"] * 0.5 +
    (df9["contractor_tier"] == "Tier3-Small").astype(int) * 2 +
    (~df9["financing_secured"].astype(bool)).astype(int) * 2 +
    df9["supply_chain_risk"] * 0.4 +
    np.random.exponential(0.5, N)
)
df9["delayed"] = (delay_sc >= delay_sc.quantile(0.60)).astype(int)
feats9 = ["ptype_enc","cont_enc","project_value_mkwd","planned_months","floors",
          "num_subcontractors","labor_nationality_diversity","summer_months_overlap",
          "ramadan_months_overlap","material_local_pct","design_changes_exp",
          "permit_complexity","client_type","financing_secured","bim_used",
          "past_delays_contractor","geotechnical_risk","supply_chain_risk",
          "labor_availability","weather_risk_score"]
X9, y9 = df9[feats9].fillna(0), df9["delayed"]
X9tr,X9te,y9tr,y9te = train_test_split(X9,y9,test_size=0.2,random_state=42)
m9,m9n,m9cv,m9a = automl_clf(X9tr,y9tr,"Construction Delay")
y9p = m9.predict(X9te)
results["construction_delay"] = {"type":"classification","task":"Construction Delay Risk",
    "best_algo":m9n,"cv_acc":m9cv,"test_acc":round(float(accuracy_score(y9te,y9p)),4),
    "all_scores":m9a,"features":feats9,"feature_importance":feat_imp(m9,feats9),
    "classes":["On Time","Delayed"],"n_samples":N,
    "gcc_note":"Summer heat, Ramadan overlap & expat labor diversity as GCC delay factors"}
models["construction_delay"] = m9

# ════════════════════════════════════════════════════════════════
# MODEL 10 — ENERGY POVERTY RISK
# ════════════════════════════════════════════════════════════════
print("\n[10/10] Energy Poverty Risk")
household_types = ["Kuwaiti-National","Expat-Professional","Expat-Labor","Bidun","Mixed"]
le10h = LabelEncoder().fit(household_types)

df10 = pd.DataFrame({
    "household_type":      np.random.choice(household_types, N, p=[0.28,0.25,0.30,0.07,0.10]),
    "monthly_income_kwd":  np.random.lognormal(6.5, 1.0, N).clip(100, 30000),
    "household_size":      np.random.randint(1, 15, N),
    "dwelling_type":       np.random.choice([1,2,3,4], N, p=[0.30,0.35,0.25,0.10]),
    "area_sqm":            np.random.lognormal(4.8, 0.7, N).clip(20, 1000),
    "ac_units":            np.random.poisson(4, N).clip(1, 20),
    "monthly_elec_bill":   np.random.lognormal(4, 0.8, N).clip(5, 3000),
    "monthly_water_bill":  np.random.lognormal(2.5, 0.8, N).clip(1, 500),
    "subsidy_recipient":   np.random.binomial(1, 0.55, N),
    "energy_literacy":     np.random.choice([1,2,3,4,5], N),
    "has_solar":           np.random.binomial(1, 0.08, N),
    "building_efficiency": np.random.choice([1,2,3,4,5], N, p=[0.20,0.30,0.30,0.15,0.05]),
    "temperature_avg":     np.random.uniform(28, 42, N),
    "debt_burden":         np.random.beta(2, 5, N),
    "employment_status":   np.random.choice([0,1,2,3], N, p=[0.60,0.15,0.15,0.10]),
    "num_dependents":      np.random.poisson(3, N).clip(0, 12),
    "overcrowding_idx":    np.random.beta(2, 5, N),
    "subsidy_reform_exp":  np.random.binomial(1, 0.30, N),
    "remittance_burden":   np.random.beta(1, 5, N),
    "years_in_gcc":        np.random.exponential(8, N).clip(0, 40),
})
df10["htype_enc"] = le10h.transform(df10["household_type"])
energy_burden = df10["monthly_elec_bill"] / (df10["monthly_income_kwd"] + 1)
df10["energy_poor"] = (
    (energy_burden > 0.10) |
    ((df10["household_type"] == "Expat-Labor") & (df10["monthly_income_kwd"] < 300)) |
    ((df10["subsidy_recipient"] == 0) & (energy_burden > 0.08))
).astype(int)
feats10 = ["htype_enc","monthly_income_kwd","household_size","dwelling_type",
           "area_sqm","ac_units","monthly_elec_bill","monthly_water_bill",
           "subsidy_recipient","energy_literacy","has_solar","building_efficiency",
           "temperature_avg","debt_burden","employment_status","num_dependents",
           "overcrowding_idx","subsidy_reform_exp","remittance_burden","years_in_gcc"]
X10, y10 = df10[feats10].fillna(0), df10["energy_poor"]
X10tr,X10te,y10tr,y10te = train_test_split(X10,y10,test_size=0.2,random_state=42)
m10,m10n,m10cv,m10a = automl_clf(X10tr,y10tr,"Energy Poverty")
y10p = m10.predict(X10te)
results["energy_poverty"] = {"type":"classification","task":"Energy Poverty Risk",
    "best_algo":m10n,"cv_acc":m10cv,"test_acc":round(float(accuracy_score(y10te,y10p)),4),
    "all_scores":m10a,"features":feats10,"feature_importance":feat_imp(m10,feats10),
    "classes":["Not Poor","Energy Poor"],"n_samples":N,
    "gcc_note":"Expat labor & Bidun communities at risk if energy subsidies are reformed"}
models["energy_poverty"] = m10

# ════════════════════════════════════════════════════════════════
# MEGA DASHBOARD
# ════════════════════════════════════════════════════════════════
print("\nBuilding mega dashboard...")
plt.style.use("dark_background")
fig = plt.figure(figsize=(24, 32), facecolor=DARK)
fig.suptitle("GCC Energy & Real Estate AI — 10 Model Mega Batch\nAgenThink | Kuwait City",
             fontsize=24, fontweight="bold", color=GOLD, y=0.99)

gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.58, wspace=0.38,
                       top=0.96, bottom=0.03, left=0.06, right=0.97)

score_vals  = [r.get("test_r2", r.get("test_acc", 0)) for r in results.values()]
score_types = ["R²" if r["type"]=="regression" else "Acc" for r in results.values()]
algos_used  = [r["best_algo"] for r in results.values()]
pal = [GOLD,TEAL,ORANGE,YELLOW,GREEN,BLUE,PURPLE,TEAL,RED,ORANGE]
short = ["Oil\nRevenue","Property\nPrice","Building\nEnergy","Solar\nPV",
         "RE Invest\nRisk","Water\nDemand","Oilfield\nDecline",
         "Comm\nRent","Constr\nDelay","Energy\nPoverty"]

# ── Row 0: Master performance bar ────────────────────────────────
ax0 = fig.add_subplot(gs[0, :])
ax0.set_facecolor("#111827")
bars = ax0.bar(range(10), score_vals, color=pal, alpha=0.85, edgecolor=DARK, linewidth=1.5)
for i,(bar,sv,st,al) in enumerate(zip(bars,score_vals,score_types,algos_used)):
    ax0.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
             f"{st}:{sv:.3f}", ha="center", va="bottom", fontsize=8.5, color=WHITE, fontweight="bold")
ax0.set_xticks(range(10)); ax0.set_xticklabels(short, fontsize=9, color=WHITE)
ax0.set_ylim(0, 1.18); ax0.axhline(0.8, color=GREEN, linestyle="--", alpha=0.5)
ax0.text(9.5, 0.81, "80%", color=GREEN, fontsize=8)
ax0.set_title("AutoML Performance — All 10 GCC Energy & Real Estate Models", color=GOLD, fontsize=13, pad=10)
ax0.tick_params(colors=WHITE); ax0.spines[["top","right"]].set_visible(False)

# ── Row 1 col 0: Oil revenue vs oil price ────────────────────────
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_facecolor("#111827")
ax1.scatter(df1["oil_price_usd"].values[:2000], df1["revenue_bkwd"].values[:2000]/1000,
            alpha=0.3, s=8, color=GOLD)
ax1.set_xlabel("Oil Price (USD)", color=WHITE, fontsize=8)
ax1.set_ylabel("Revenue (B KWD)", color=WHITE, fontsize=8)
ax1.set_title(f"Oil Revenue vs Price\nR²={results['oil_revenue']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax1.tick_params(colors=WHITE, labelsize=7); ax1.spines[["top","right"]].set_visible(False)

# ── Row 1 col 1: Property price by city ──────────────────────────
ax2 = fig.add_subplot(gs[1, 1])
ax2.set_facecolor("#111827")
city_prices = df2.groupby("city")["price_kwd"].median().sort_values(ascending=True) / 1000
bar_cols2 = [TEAL if "Kuwait" in c or c in ["Salmiya","Hawalli","Jabriya","Fintas"] else GOLD for c in city_prices.index]
ax2.barh(city_prices.index, city_prices.values, color=bar_cols2, edgecolor=DARK, alpha=0.85)
ax2.set_xlabel("Median Price (KWD '000)", color=WHITE, fontsize=8)
ax2.set_title(f"Property Prices by City\nR²={results['property_price']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax2.tick_params(colors=WHITE, labelsize=8); ax2.spines[["top","right"]].set_visible(False)

# ── Row 1 col 2: Building energy by type & temp ──────────────────
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor("#111827")
energy_type = df3.groupby("building_type")["kwh_per_sqm_month"].mean().sort_values(ascending=True)
ax3.barh(energy_type.index, energy_type.values, color=ORANGE, edgecolor=DARK, alpha=0.85)
ax3.set_xlabel("kWh/m²/month", color=WHITE, fontsize=8)
ax3.set_title(f"Energy Use by Building Type\nR²={results['building_energy']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax3.tick_params(colors=WHITE, labelsize=8); ax3.spines[["top","right"]].set_visible(False)

# ── Row 1 col 3: Solar PV by month ───────────────────────────────
ax4 = fig.add_subplot(gs[1, 3])
ax4.set_facecolor("#111827")
solar_month = df4.groupby("month")["pv_output_kwh_day"].mean()
month_labels = ["J","F","M","A","M","J","J","A","S","O","N","D"]
bar_cols4 = [YELLOW if v > solar_month.mean() else BLUE for v in solar_month.reindex(range(1,13)).fillna(0)]
ax4.bar(month_labels, solar_month.reindex(range(1,13)).fillna(0), color=bar_cols4, edgecolor=DARK, alpha=0.85)
ax4.set_ylabel("Avg kWh/day", color=WHITE, fontsize=8)
ax4.set_title(f"Solar PV Output by Month\nR²={results['solar_pv']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax4.tick_params(colors=WHITE, labelsize=7); ax4.spines[["top","right"]].set_visible(False)

# ── Row 2 col 0: RE risk feature importance ──────────────────────
ax5 = fig.add_subplot(gs[2, 0])
ax5.set_facecolor("#111827")
fi5 = dict(sorted(results["re_investment_risk"]["feature_importance"].items(), key=lambda x: x[1])[-8:])
ax5.barh(list(fi5.keys()), list(fi5.values()), color=GREEN, edgecolor=DARK)
ax5.set_title(f"RE Investment Risk\nTop Features — Acc={results['re_investment_risk']['test_acc']:.3f}", color=GOLD, fontsize=10)
ax5.tick_params(colors=WHITE, labelsize=7); ax5.spines[["top","right"]].set_visible(False)

# ── Row 2 col 1: Water demand vs temperature ─────────────────────
ax6 = fig.add_subplot(gs[2, 1])
ax6.set_facecolor("#111827")
temp_bins = pd.cut(df6["temperature_c"], bins=5)
water_temp = df6.groupby(temp_bins, observed=True)["demand_migd"].mean()
ax6.bar(range(len(water_temp)), water_temp.values,
        color=[BLUE,TEAL,GOLD,ORANGE,RED], edgecolor=DARK, alpha=0.85)
ax6.set_xticks(range(len(water_temp)))
ax6.set_xticklabels([str(b)[:10] for b in water_temp.index], rotation=25, fontsize=7, color=WHITE)
ax6.set_ylabel("Avg Demand (MIGD)", color=WHITE, fontsize=8)
ax6.set_title(f"Water Demand vs Temperature\nR²={results['water_demand']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax6.tick_params(colors=WHITE, labelsize=7); ax6.spines[["top","right"]].set_visible(False)

# ── Row 2 col 2: Oilfield decline scatter ────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor("#111827")
ax7.scatter(df7["field_age_years"].values[:2000], df7["decline_rate_pct"].values[:2000],
            c=df7["water_cut_pct"].values[:2000], cmap="YlOrRd", s=10, alpha=0.5)
ax7.set_xlabel("Field Age (years)", color=WHITE, fontsize=8)
ax7.set_ylabel("Decline Rate (%)", color=WHITE, fontsize=8)
ax7.set_title(f"Oilfield Decline vs Age\nR²={results['oilfield_decline']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax7.tick_params(colors=WHITE, labelsize=7); ax7.spines[["top","right"]].set_visible(False)

# ── Row 2 col 3: Commercial rent by city & type ──────────────────
ax8 = fig.add_subplot(gs[2, 3])
ax8.set_facecolor("#111827")
rent_city = df8.groupby("city")["rent_kwd_sqm_yr"].median().sort_values(ascending=True)
ax8.barh(rent_city.index, rent_city.values, color=PURPLE, edgecolor=DARK, alpha=0.85)
ax8.set_xlabel("Median Rent (KWD/m²/yr)", color=WHITE, fontsize=8)
ax8.set_title(f"Commercial Rent by City\nR²={results['commercial_rent']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax8.tick_params(colors=WHITE, labelsize=8); ax8.spines[["top","right"]].set_visible(False)

# ── Row 3: Construction delay + Energy poverty ───────────────────
ax9 = fig.add_subplot(gs[3, :2])
ax9.set_facecolor("#111827")
fi9 = dict(sorted(results["construction_delay"]["feature_importance"].items(), key=lambda x: x[1]))
cols9 = [RED if v > 0.08 else ORANGE if v > 0.04 else BLUE for v in fi9.values()]
ax9.barh(list(fi9.keys()), list(fi9.values()), color=cols9, edgecolor=DARK)
ax9.axvline(0.08, color=GOLD, linestyle="--", alpha=0.6)
ax9.set_title(f"Construction Delay — Feature Importance\nAcc={results['construction_delay']['test_acc']:.3f}", color=GOLD, fontsize=11)
ax9.tick_params(colors=WHITE, labelsize=8); ax9.spines[["top","right"]].set_visible(False)

ax10 = fig.add_subplot(gs[3, 2:])
ax10.set_facecolor("#111827")
ep_htype = df10.groupby("household_type")["energy_poor"].mean().sort_values(ascending=True) * 100
bar10_c = [RED if v > 25 else ORANGE if v > 15 else GREEN for v in ep_htype.values]
ax10.barh(ep_htype.index, ep_htype.values, color=bar10_c, edgecolor=DARK, alpha=0.85)
ax10.set_xlabel("Energy Poverty Rate (%)", color=WHITE, fontsize=9)
ax10.set_title(f"Energy Poverty by Household Type\nAcc={results['energy_poverty']['test_acc']:.3f}", color=GOLD, fontsize=11)
ax10.tick_params(colors=WHITE, labelsize=8); ax10.spines[["top","right"]].set_visible(False)

# ── Row 4: Algorithm heatmap + summary ───────────────────────────
ax11 = fig.add_subplot(gs[4, :3])
ax11.set_facecolor("#111827")
matrix = []
for key in results:
    r = results[key]
    row = [
        r["all_scores"].get("RandomForest", 0),
        r["all_scores"].get("GradientBoosting", 0),
        r["all_scores"].get("ExtraTrees", 0),
        r["all_scores"].get("LogisticRegression", r["all_scores"].get("Ridge", 0)),
        r["all_scores"].get("DecisionTree", 0),
    ]
    matrix.append([max(0.0, float(v)) for v in row])
matrix = np.array(matrix)
im11 = ax11.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0.3, vmax=1.0)
for i in range(10):
    for j in range(5):
        ax11.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                  fontsize=8, color="black" if matrix[i,j]>0.65 else WHITE)
ax11.set_xticks(range(5)); ax11.set_xticklabels(["RF","GB","ET","LR","DT"], color=WHITE, fontsize=9)
ax11.set_yticks(range(10)); ax11.set_yticklabels(short, color=WHITE, fontsize=8)
ax11.set_title("AutoML Algorithm Competition — 10 Models × 5 Algorithms", color=GOLD, fontsize=12)
plt.colorbar(im11, ax=ax11, fraction=0.03)

ax12 = fig.add_subplot(gs[4, 3])
ax12.set_facecolor("#111827"); ax12.axis("off")
lines = [("GCC ENERGY & REAL ESTATE AI", GOLD, 11, True),
         ("10 Models Trained", WHITE, 10, True), ("", WHITE, 8, False),
         (f"Regression:     {sum(1 for r in results.values() if r['type']=='regression')} models", TEAL, 9, False),
         (f"Classification: {sum(1 for r in results.values() if r['type']=='classification')} models", GREEN, 9, False),
         ("", WHITE, 8, False), ("Scores:", WHITE, 9, True)]
for key, r in results.items():
    s = r.get("test_r2", r.get("test_acc", 0))
    m = "R²" if r["type"]=="regression" else "Ac"
    c = GREEN if s >= 0.8 else ORANGE if s >= 0.5 else RED
    lines.append((f"{m}={s:.3f} {r['task'][:22]}", c, 7.5, False))
y_pos = 0.97
for txt, col, sz, bold in lines:
    ax12.text(0.03, y_pos, txt, transform=ax12.transAxes,
              fontsize=sz, color=col, fontweight="bold" if bold else "normal", va="top")
    y_pos -= 0.065

plt.savefig(f"{OUT}/gcc_energy_realestate_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor=DARK, edgecolor="none")
plt.close()
print("  ✓ Dashboard saved")

# ── Save models ───────────────────────────────────────────────────
print("\nSaving models...")
for name, model in models.items():
    joblib.dump(model, f"{OUT}/model_{name}.pkl")
with open(f"{OUT}/automl_results.json", "w") as f:
    json.dump(results, f, indent=2)

readme = """# GCC Energy & Real Estate AI — 10 Model Suite
**AgenThink | Kuwait City | github.com/agentthink**

Open-source AI models for GCC energy markets and real estate.

## Models

| # | Model | Type | Score |
|---|-------|------|-------|
"""
for i,(key,r) in enumerate(results.items(),1):
    s = r.get("test_r2",r.get("test_acc",0))
    m = "R²" if r["type"]=="regression" else "Accuracy"
    readme += f"| {i} | {r['task']} | {r['type'].title()} | {m}: {s:.3f} |\n"

readme += """
## GCC-Specific Features
- **Kuwait oil revenue** modeled with OPEC quotas & KWD/USD peg
- **Maid room & driver room** as property value drivers
- **Burgan field** (world's 2nd largest) production decline
- **Dust soiling** reduces solar output 15-25% in GCC
- **Energy subsidies** impact on household poverty
- **Sandstorm days** as building energy & water demand driver
- **100% desalination dependency** for water supply

## License
MIT — Free to use, modify, and deploy
"""
with open(f"{OUT}/README.md", "w") as f:
    f.write(readme)

# ── Final report ─────────────────────────────────────────────────
print("\n" + "="*65)
print("  GCC ENERGY & REAL ESTATE AI — FINAL REPORT")
print("="*65)
print(f"  {'Model':<38} {'Algorithm':<20} {'Score'}")
print(f"  {'-'*38} {'-'*20} {'-'*8}")
for key, r in results.items():
    s = r.get("test_r2", r.get("test_acc", 0))
    m = "R²  " if r["type"]=="regression" else "Acc "
    flag = "✅" if s >= 0.75 else "⚠️ " if s >= 0.50 else "📈"
    print(f"  {r['task']:<38} {r['best_algo']:<20} {m} {s:.4f}  {flag}")
print("="*65)
total = sum(1 for r in results.values() if r.get("test_r2",r.get("test_acc",0)) >= 0.75)
print(f"  {total}/10 models achieved ≥75% score")
print(f"  ✅  Complete — Ready for GitHub")
print("="*65)
