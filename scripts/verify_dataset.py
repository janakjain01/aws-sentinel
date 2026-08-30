"""Day 1 sanity check: does the baseline look like India?"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd, numpy as np, sqlite3

DB = os.path.join(os.path.dirname(__file__), "..", "data", "aws.db")
con = sqlite3.connect(DB)

q = """
SELECT s.name, s.state, s.elevation_m AS elev, s.climate_zone AS zone,
       ROUND(AVG(o.temp_c),1)  AS t_mean,
       ROUND(MIN(o.temp_c),1)  AS t_min,
       ROUND(MAX(o.temp_c),1)  AS t_max,
       ROUND(AVG(o.rh_pct),0)  AS rh_mean,
       ROUND(AVG(o.pressure_hpa),0) AS p_mean,
       ROUND(SUM(o.rain_mm),0) AS rain_total,
       ROUND(AVG(o.wind_speed_ms),1) AS wind
FROM observations o JOIN stations s USING(station_id)
GROUP BY s.station_id ORDER BY t_mean DESC
"""
df = pd.read_sql_query(q, con)
pd.set_option("display.width", 200)
print("=== WARMEST 5 ===");  print(df.head(5).to_string(index=False))
print("\n=== COLDEST 5 ==="); print(df.tail(5).to_string(index=False))
print("\n=== WETTEST 5 ==="); print(df.nlargest(5, "rain_total").to_string(index=False))
print("\n=== DRIEST 5 ===");  print(df.nsmallest(5, "rain_total").to_string(index=False))

print("\n=== PHYSICAL CONSISTENCY (must all be 0) ===")
checks = {
    "dew_point > temperature":      "SELECT COUNT(*) FROM observations WHERE dew_point_c > temp_c + 0.05",
    "RH outside 0-100":             "SELECT COUNT(*) FROM observations WHERE rh_pct < 0 OR rh_pct > 100",
    "negative wind speed":          "SELECT COUNT(*) FROM observations WHERE wind_speed_ms < 0",
    "wind dir outside 0-360":       "SELECT COUNT(*) FROM observations WHERE wind_dir_deg < 0 OR wind_dir_deg >= 360",
    "negative rainfall":            "SELECT COUNT(*) FROM observations WHERE rain_mm < 0",
    "NULL values in any field":     "SELECT COUNT(*) FROM observations WHERE temp_c IS NULL OR rh_pct IS NULL OR pressure_hpa IS NULL",
    "duplicate (station,ts)":       "SELECT COUNT(*)-COUNT(DISTINCT station_id||ts) FROM observations",
}
for label, sql in checks.items():
    print(f"  {label:32s} {con.execute(sql).fetchone()[0]}")

print("\n=== SEASONAL SHAPE: Delhi Safdarjung monthly mean temp ===")
d = pd.read_sql_query("""
 SELECT substr(o.ts,6,2) AS mon, ROUND(AVG(o.temp_c),1) AS t, ROUND(SUM(o.rain_mm),0) AS rain
 FROM observations o JOIN stations s USING(station_id)
 WHERE s.name='Delhi Safdarjung' GROUP BY mon ORDER BY mon""", con)
print(d.to_string(index=False))

print("\n=== DIURNAL SHAPE: Delhi mean temp by hour ===")
h = pd.read_sql_query("""
 SELECT substr(o.ts,12,2) AS hr, ROUND(AVG(o.temp_c),1) AS t
 FROM observations o JOIN stations s USING(station_id)
 WHERE s.name='Delhi Safdarjung' GROUP BY hr ORDER BY hr""", con)
print("  " + "  ".join(f"{r.hr}:{r.t}" for r in h.itertuples()))
con.close()
