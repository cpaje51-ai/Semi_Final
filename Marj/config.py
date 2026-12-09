"""All constants and lookup tables live here.

Edit this file to change: commodity keywords, species names, model features,
colors, barangay coordinates, or the order of the dashboard sections.
"""

APP_TITLE = "Bunawan NGP Commodity Suitability Dashboard"
APP_SUBTITLE = ("Machine Learning-Based Prediction of Suitable Plantation Commodities for "
                "National Greening Program Sites — CENRO Bunawan, 2015–2025")

# ---------------------------------------------------------------- data rules
VALID_MUNI = {"Bunawan", "Trento", "Rosario", "San Francisco", "Sta. Josefa"}
YEAR_MIN, YEAR_MAX = 2015, 2025

# Raw COMMODITY text -> one of the 5 commodity classes used by the model.
# NOTE: the first matching key wins (dictionary order). "lauan" comes before
# "white lauan", so a raw value of "White Lauan" is classed as Timber and the
# "white lauan" -> Indigenous entry is never reached. This is the original
# behaviour and is kept so the numbers stay the same as the thesis results.
COMMODITY_MAP = {
    "timber": "Timber", "falca": "Timber", "falcat": "Timber", "lauan": "Timber",
    "agroforestry": "Agroforestry", "coffee": "Agroforestry", "cacao": "Agroforestry",
    "rubber": "Agroforestry", "fruit": "Agroforestry", "calamansi": "Agroforestry",
    "high value": "High Value", "mangosteen": "High Value", "durian": "High Value",
    "rambutan": "High Value", "lanzones": "High Value", "lemonsito": "High Value",
    "bamboo": "Bamboo", "patong": "Bamboo",
    "indigenous": "Indigenous", "narra": "Indigenous", "white lauan": "Indigenous",
}

# ----------------------------------------------------------- species (tree type)
# Columns searched, in order, for the specific tree. The first one that holds a
# specific name (not just "Timber", "High Value", ...) is used.
SPECIES_SOURCE_COLUMNS = ["SPECIES", "COMMODITY_", "COMMODITY_RAW"]

# Words that only describe a commodity class and are NOT a tree name.
GENERIC_WORDS = {"timber", "agroforestry", "high", "value", "crop", "crops", "indigenous",
                 "species", "tree", "trees", "plantation", "plantations", "nan", "none", "n/a"}

# Spelling variants -> the name shown in the dashboard (lower-case substring match,
# longest key first). Names not listed here are shown as typed (Title Case).
SPECIES_CANON = {
    "white lauan": "White Lauan", "lauan": "Lauan",
    "gmelina": "Gmelina", "gemelina": "Gmelina", "gmelena": "Gmelina",
    "falca": "Falcata", "albizia": "Falcata",
    "mahogany": "Mahogany", "mahogani": "Mahogany", "mahoghany": "Mahogany",
    "narra": "Narra", "acacia": "Acacia", "mangium": "Acacia", "teak": "Teak",
    "eucalyptus": "Eucalyptus", "molave": "Molave",
    "coffee": "Coffee", "cacao": "Cacao", "cocoa": "Cacao", "rubber": "Rubber",
    "calamansi": "Calamansi", "mangosteen": "Mangosteen", "durian": "Durian",
    "rambutan": "Rambutan", "lanzones": "Lanzones", "lansones": "Lanzones",
    "lemonsito": "Lemonsito", "oil palm": "Oil Palm",
    "patong": "Bamboo (Patong)", "bamboo": "Bamboo",
}

# ------------------------------------------------------------------- model
CAT_FEATURES = ["MUNI_CITY", "BARANGAY", "TENURE", "ZONE", "PART_TYP"]
NUM_FEATURES = ["YR_ESTAB", "AREA_HA"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 10
RF_PARAM_GRID = {"n_estimators": [100, 200], "max_depth": [None, 10, 20],
                 "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]}

# ------------------------------------------------------------------ colors
TEAL_PALETTE = ["#0f5c5c", "#1a8080", "#2da5a0", "#4fc3b8", "#80d6ce", "#b2e8e3", "#e0f4f2"]

# Heat map: the DARKER the color, the HIGHER the value. The lowest end is
# transparent so the base map stays visible where there are no parcels.
HEAT_SCALE = [
    [0.00, "rgba(255,247,188,0.0)"],
    [0.15, "rgb(254,227,145)"],
    [0.40, "rgb(253,174,97)"],
    [0.65, "rgb(215,48,39)"],
    [0.85, "rgb(165,0,38)"],
    [1.00, "rgb(80,0,20)"],
]
HEAT_TABLE_CMAP = "YlOrBr"   # matplotlib colormap for shaded tables (darker = more)

# --------------------------------------------------------------------- map
MAP_CENTER = (8.12, 126.0)
MAP_ZOOM = 9
# Approximate barangay centers. Barangays missing here are NOT drawn on the map.
# Better: upload a CSV (MUNI_CITY, BARANGAY, lat, lon) in the sidebar to add or
# override points without editing code.
BARANGAY_CENTROIDS = {
    ("Bunawan", "Bunawan Brook"): (8.180, 125.990), ("Bunawan", "Consuelo"): (8.200, 126.010),
    ("Bunawan", "Imelda"): (8.210, 125.980), ("Bunawan", "San Andres"): (8.190, 126.000),
    ("Bunawan", "San Marcos"): (8.170, 125.960), ("Trento", "Santa Maria"): (8.040, 126.050),
    ("Trento", "San Isidro"): (8.050, 126.060), ("Trento", "Tudela"): (8.060, 126.040),
    ("Trento", "New Visayas"): (8.070, 126.030), ("Trento", "Salvacion"): (8.080, 126.020),
    ("Trento", "San Roque"): (8.030, 126.070), ("Rosario", "Wasi-an"): (8.120, 126.000),
    ("Rosario", "Bayugan 3"): (8.130, 126.010), ("Rosario", "Cabantao"): (8.110, 125.990),
    ("Rosario", "Marfil"): (8.140, 126.020), ("Rosario", "Santa Cruz"): (8.100, 125.980),
    ("San Francisco", "Mate"): (8.250, 125.950), ("San Francisco", "Alegria"): (8.260, 125.940),
    ("San Francisco", "Das-agan"): (8.240, 125.960), ("San Francisco", "Lucac"): (8.230, 125.970),
    ("Sta. Josefa", "Awao"): (8.000, 125.900), ("Sta. Josefa", "Sayon"): (8.010, 125.910),
}
