import re
# ── 1. the PS permits ONLY temperature, pressure, relative humidity ──────────
for f in ("src/detect.py", "src/baselines.py", "src/repair.py"):
    s = open(f).read()
    s = s.replace('PARAMS = ["temp_c", "rh_pct", "pressure_hpa", "wind_speed_ms"]',
                  '# SIH26073 permits ONLY these three: "using only the following parameters:\n'
                  '# Temperature (degC), Atmospheric Pressure (hPa), Relative Humidity (%)".\n'
                  '# Dew point is DERIVED from temperature and humidity, not an extra input --\n'
                  '# it is the multivariate consistency check the statement asks for.\n'
                  'PARAMS = ["temp_c", "rh_pct", "pressure_hpa"]')
    open(f, "w").write(s)

s = open("src/detect.py").read()
s = s.replace('''RANGE = {
    "temp_c":        (-35.0, 55.0),
    "rh_pct":        (0.0, 100.0),
    "wind_speed_ms": (0.0, 90.0),
    "rain_mm":       (0.0, 150.0),
}''',
'''RANGE = {
    "temp_c":        (-35.0, 55.0),
    "rh_pct":        (0.0, 100.0),
}''')
s = s.replace('STEP = {"temp_c": 8.0, "pressure_hpa": 6.0, "wind_speed_ms": 22.0}',
              'STEP = {"temp_c": 8.0, "pressure_hpa": 6.0}')
s = s.replace('''    hits["PHYSICS_rain_dry"] = (out["rain_mm"] > 0.5) & (out["rh_pct"] < 40)\n''', '')
s = s.replace('''        thr = 7.0 if p == "wind_speed_ms" else 3.5\n        hits[f"NOISE_{p}"] = (roll / base) > thr''',
              '''        hits[f"NOISE_{p}"] = (roll / base) > 3.5''')
s = s.replace('    "PHYSICS_rain_dry": "Rainfall recorded while humidity is very low",\n', '')
s = s.replace('    order = ["DEAD_missing", "PHYSICS_dewpoint", "PHYSICS_rain_dry"]',
              '    order = ["DEAD_missing", "PHYSICS_dewpoint"]')
open("src/detect.py", "w").write(s)

# ── 2. faults may only be injected into permitted parameters ─────────────────
s = open("src/faults.py").read()
s = s.replace('''MAGNITUDE = {
    "temp_c":        dict(spike=(8.0, 22.0),  drift=(3.0, 9.0),   noise=3.5),
    "rh_pct":        dict(spike=(25.0, 55.0), drift=(10.0, 30.0), noise=12.0),
    "pressure_hpa":  dict(spike=(6.0, 20.0),  drift=(3.0, 12.0),  noise=4.0),
    "wind_speed_ms": dict(spike=(12.0, 35.0), drift=(2.0, 6.0),   noise=3.0),
}''',
'''MAGNITUDE = {
    "temp_c":        dict(spike=(8.0, 22.0),  drift=(3.0, 9.0),   noise=3.5),
    "rh_pct":        dict(spike=(25.0, 55.0), drift=(10.0, 30.0), noise=12.0),
    "pressure_hpa":  dict(spike=(6.0, 20.0),  drift=(3.0, 12.0),  noise=4.0),
}''')
s = s.replace('            for p in PARAMS + ["dew_point_c", "rain_mm"]:',
              '            for p in PARAMS + ["dew_point_c"]:')
open("src/faults.py", "w").write(s)
print("parameter constraint applied")
for f in ("src/detect.py", "src/baselines.py", "src/repair.py", "src/faults.py"):
    bad = [w for w in ("wind_speed_ms", "rain_mm") if w in open(f).read()]
    print(f"  {f:20s} non-permitted refs: {bad or 'none'}")
