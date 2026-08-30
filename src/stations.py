"""Station registry: ~52 real Indian locations approximating an AWS network.

Coordinates are approximate (city/observatory level) and are used for the
neighbour-comparison check and map display. Replace with the official IMD AWS
station list if/when you get access to it.
"""

# name, state, lat, lon, elevation_m, climate_zone
STATIONS = [
    ("Delhi Safdarjung",    "Delhi",             28.58, 77.21,  216, "semi_arid"),
    ("Delhi Mungeshpur",    "Delhi",             28.82, 77.07,  220, "semi_arid"),
    ("Jaipur",              "Rajasthan",         26.92, 75.79,  431, "semi_arid"),
    ("Jodhpur",             "Rajasthan",         26.24, 73.02,  231, "arid"),
    ("Bikaner",             "Rajasthan",         28.02, 73.31,  242, "arid"),
    ("Ahmedabad",           "Gujarat",           23.03, 72.58,   53, "semi_arid"),
    ("Bhuj",                "Gujarat",           23.25, 69.67,  110, "arid"),
    ("Mumbai Colaba",       "Maharashtra",       18.91, 72.81,   11, "coastal_humid"),
    ("Pune",                "Maharashtra",       18.52, 73.86,  560, "semi_arid"),
    ("Nagpur",              "Maharashtra",       21.15, 79.09,  310, "tropical_wet_dry"),
    ("Nashik",              "Maharashtra",       19.99, 73.79,  700, "semi_arid"),
    ("Panaji",              "Goa",               15.49, 73.83,    7, "coastal_humid"),
    ("Bengaluru",           "Karnataka",         12.97, 77.59,  920, "tropical_savanna"),
    ("Mangaluru",           "Karnataka",         12.91, 74.86,   22, "coastal_humid"),
    ("Chennai Nungambakkam","Tamil Nadu",        13.06, 80.25,   16, "coastal_humid"),
    ("Coimbatore",          "Tamil Nadu",        11.00, 76.97,  411, "semi_arid"),
    ("Madurai",             "Tamil Nadu",         9.93, 78.12,  101, "semi_arid"),
    ("Thiruvananthapuram",  "Kerala",             8.52, 76.94,   10, "coastal_humid"),
    ("Kochi",               "Kerala",             9.93, 76.27,    8, "coastal_humid"),
    ("Hyderabad",           "Telangana",         17.39, 78.49,  505, "tropical_wet_dry"),
    ("Visakhapatnam",       "Andhra Pradesh",    17.69, 83.22,   45, "coastal_humid"),
    ("Vijayawada",          "Andhra Pradesh",    16.51, 80.65,   23, "tropical_wet_dry"),
    ("Bhubaneswar",         "Odisha",            20.30, 85.82,   45, "tropical_humid"),
    ("Puri",                "Odisha",            19.81, 85.83,    6, "coastal_humid"),
    ("Kolkata Alipore",     "West Bengal",       22.54, 88.34,    6, "tropical_humid"),
    ("Digha",               "West Bengal",       21.63, 87.51,    5, "coastal_humid"),
    ("Patna",               "Bihar",             25.61, 85.14,   53, "humid_subtropical"),
    ("Gaya",                "Bihar",             24.79, 85.00,  111, "humid_subtropical"),
    ("Ranchi",              "Jharkhand",         23.34, 85.31,  651, "humid_subtropical"),
    ("Varanasi",            "Uttar Pradesh",     25.32, 82.97,   81, "humid_subtropical"),
    ("Lucknow",             "Uttar Pradesh",     26.85, 80.95,  123, "humid_subtropical"),
    ("Kanpur",              "Uttar Pradesh",     26.45, 80.33,  126, "humid_subtropical"),
    ("Gorakhpur",           "Uttar Pradesh",     26.76, 83.37,   84, "humid_subtropical"),
    ("Bhopal",              "Madhya Pradesh",    23.26, 77.41,  523, "humid_subtropical"),
    ("Indore",              "Madhya Pradesh",    22.72, 75.86,  553, "semi_arid"),
    ("Jabalpur",            "Madhya Pradesh",    23.18, 79.99,  411, "humid_subtropical"),
    ("Raipur",              "Chhattisgarh",      21.25, 81.63,  298, "tropical_wet_dry"),
    ("Chandigarh",          "Chandigarh",        30.73, 76.78,  321, "humid_subtropical"),
    ("Amritsar",            "Punjab",            31.63, 74.87,  234, "semi_arid"),
    ("Ludhiana",            "Punjab",            30.90, 75.86,  244, "semi_arid"),
    ("Dehradun",            "Uttarakhand",       30.32, 78.03,  640, "humid_subtropical"),
    ("Shimla",              "Himachal Pradesh",  31.10, 77.17, 2100, "montane"),
    ("Manali",              "Himachal Pradesh",  32.24, 77.19, 2050, "montane"),
    ("Leh",                 "Ladakh",            34.15, 77.58, 3500, "cold_desert"),
    ("Srinagar",            "Jammu & Kashmir",   34.08, 74.80, 1585, "montane"),
    ("Guwahati",            "Assam",             26.14, 91.74,   55, "humid_subtropical"),
    ("Barpeta",             "Assam",             26.32, 91.00,   35, "humid_subtropical"),
    ("Shillong",            "Meghalaya",         25.57, 91.88, 1500, "montane"),
    ("Sohra (Cherrapunji)", "Meghalaya",         25.30, 91.70, 1430, "montane_wet"),
    ("Imphal",              "Manipur",           24.82, 93.94,  786, "montane"),
    ("Itanagar",            "Arunachal Pradesh", 27.08, 93.61,  750, "humid_subtropical"),
    ("Port Blair",          "Andaman & Nicobar", 11.62, 92.73,   14, "coastal_humid"),
]


def station_records(satellites_per_anchor=2, seed=11):
    """Yield the station network.

    IMD operates on the order of a thousand automatic stations, so a 52-point
    network is not representative -- and more importantly, a buddy check needs
    neighbours close enough to share the same weather. Each anchor city therefore
    seeds a small cluster of nearby stations (40-130 km), which is roughly the
    real spacing and is what makes spatial consistency checking meaningful.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    n = 0
    for (name, state, lat, lon, elev, zone) in STATIONS:
        n += 1
        yield {"station_id": f"AWS{n:04d}", "name": name, "state": state,
               "lat": lat, "lon": lon, "elevation_m": float(elev),
               "climate_zone": zone, "cluster": name}
        for k in range(satellites_per_anchor):
            n += 1
            bearing = rng.uniform(0, 2 * np.pi)
            dist_km = rng.uniform(40, 130)
            dlat = dist_km / 111.0 * np.cos(bearing)
            dlon = dist_km / (111.0 * np.cos(np.radians(lat))) * np.sin(bearing)
            # terrain varies more in the hills than on the plains
            spread = 260.0 if elev > 900 else 45.0
            e = max(2.0, elev + rng.normal(0, spread))
            yield {"station_id": f"AWS{n:04d}", "name": f"{name} AWS-{k+2}",
                   "state": state, "lat": round(lat + dlat, 4),
                   "lon": round(lon + dlon, 4), "elevation_m": round(e, 1),
                   "climate_zone": zone, "cluster": name}


if __name__ == "__main__":
    rows = list(station_records())
    print(f"{len(rows)} stations")
    for r in rows[:3]:
        print(r)
