"""Reading and cleaning the CENRO Bunawan NGP dataset. No Streamlit code here."""
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


@dataclass
class CleanResult:
    df: pd.DataFrame
    raw_n: int
    dup_n: int
    miss_before: int
    miss_after: int
    final_n: int
    rules: pd.DataFrame
    unmapped: pd.DataFrame      # raw COMMODITY values that matched no class (these rows are dropped)


# ------------------------------------------------------------------ text helpers
def clean_text(x):
    if pd.isna(x):
        return x
    s = str(x)
    s = s.replace(" ", " ").replace("​", "").replace("‌", "").replace("‍", "")
    return re.sub(r"\s+", " ", s).strip()


def map_commodity(raw):
    """Raw text -> one of the 5 commodity classes (or NaN)."""
    if pd.isna(raw):
        return np.nan
    s = clean_text(raw).lower()
    if s == "" or s == "nan":
        return np.nan
    for key in config.COMMODITY_MAP:
        if key in s:
            return config.COMMODITY_MAP[key]
    return np.nan


# ---------------------------------------------------------------- species (tree)
_SPECIES_KEYS = sorted(config.SPECIES_CANON, key=len, reverse=True)


def canonical_species(name):
    low = name.lower()
    for key in _SPECIES_KEYS:
        if key in low:
            return config.SPECIES_CANON[key]
    return name.title()


def split_species(value):
    """'Timber (Gemelina), Mahogany' -> ['Gmelina', 'Mahogany']. Class-only words are dropped."""
    if pd.isna(value):
        return []
    s = re.sub(r"[()]", ",", clean_text(value))
    out = []
    for part in re.split(r",|;|/|&|\+|\band\b", s, flags=re.I):
        part = clean_text(part)
        if not part or pd.isna(part):
            continue
        words = re.findall(r"[a-z/]+", part.lower())
        if words and all(w in config.GENERIC_WORDS for w in words):
            continue
        out.append(canonical_species(part))
    return out


def add_species_columns(df):
    """Adds SPECIES (main tree of the parcel) and SPECIES_ALL (every tree listed)."""
    cols = [c for c in config.SPECIES_SOURCE_COLUMNS if c in df.columns]
    primary, every = [], []
    for _, row in df.iterrows():
        tokens = []
        for c in cols:
            tokens = split_species(row[c])
            if tokens:
                break
        if tokens:
            primary.append(tokens[0])
            every.append(" / ".join(dict.fromkeys(tokens)))
        else:
            label = f"Unspecified ({row['COMMODITY']})"
            primary.append(label)
            every.append(label)
    df = df.copy()
    df["SPECIES"] = primary
    df["SPECIES_ALL"] = every
    return df


# ------------------------------------------------------------------ main loader
def _read_table(file_bytes, filename):
    if filename.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    raw_df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0, header=None)
    header_row = 0
    for i, row in raw_df.iterrows():
        row_str = " ".join(str(v) for v in row.values)
        if "FID" in row_str and "Shape" in row_str:
            header_row = i
            break
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=0, header=header_row)


def clean_dataset(file_bytes, filename):
    df = _read_table(file_bytes, filename)
    raw_n = len(df)

    df.columns = [clean_text(c) for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(clean_text)

    needed = ["MUNI_CITY", "BARANGAY", "TENURE", "ZONE", "PART_TYP", "COMMODITY",
              "YR_ESTAB", "AREA_HA", "FID", "UNIQ_ID"]
    for c in needed:
        if c not in df.columns:
            df[c] = np.nan

    dup_n = int(df.duplicated(subset=["FID", "UNIQ_ID"], keep="first").sum())
    df = df.drop_duplicates(subset=["FID", "UNIQ_ID"], keep="first").copy()

    df["YR_ESTAB"] = pd.to_numeric(df["YR_ESTAB"], errors="coerce")
    df["AREA_HA"] = pd.to_numeric(df["AREA_HA"], errors="coerce")
    for c in config.CAT_FEATURES:
        df[c] = df[c].map(clean_text)

    df["COMMODITY_RAW"] = df["COMMODITY"].map(clean_text)
    df["COMMODITY"] = df["COMMODITY_RAW"].map(map_commodity)

    unmapped = (df.loc[df["COMMODITY"].isna() & df["COMMODITY_RAW"].notna(), "COMMODITY_RAW"]
                .value_counts().rename_axis("Raw COMMODITY value").reset_index(name="Records dropped"))

    miss_before = int(df[needed].isna().sum().sum())
    df = df.dropna(subset=["COMMODITY", "MUNI_CITY", "BARANGAY", "TENURE", "ZONE",
                           "PART_TYP", "YR_ESTAB", "AREA_HA"])
    df = df[df["MUNI_CITY"].isin(config.VALID_MUNI)]
    df = df[(df["YR_ESTAB"] >= config.YEAR_MIN) & (df["YR_ESTAB"] <= config.YEAR_MAX)]
    miss_after = int(df[needed].isna().sum().sum())

    df = add_species_columns(df.reset_index(drop=True))
    final_n = len(df)

    rules = pd.DataFrame({
        "Rule Applied (Chapter 3)": [
            "Strip invisible Unicode, trim whitespace, collapse blank spaces in all text fields",
            "Drop duplicate records on FID / UNIQ_ID composite key",
            "Coerce YR_ESTAB and AREA_HA to numeric; non-parseable rows dropped",
            "Drop records missing any of COMMODITY, MUNI_CITY, BARANGAY, TENURE, ZONE, PART_TYP, YR_ESTAB, AREA_HA",
            "Hardcode whitelist MUNI_CITY ∈ {Bunawan, Trento, Rosario, San Francisco, Sta. Josefa}",
            f"Restrict YR_ESTAB to {config.YEAR_MIN}–{config.YEAR_MAX} (Data Scope)",
            "Map raw COMMODITY strings to 5 canonical classes: Timber, Agroforestry, High Value, Bamboo, Indigenous",
            "Read the specific tree (e.g., Gmelina, Mahogany) from SPECIES / COMMODITY_ / COMMODITY",
        ],
        "Effect": [
            "Text normalized", f"{dup_n} duplicates removed",
            "Numeric types enforced", f"{miss_before} missing cells removed pre-filter",
            "Out-of-scope municipalities dropped", "Out-of-scope years dropped",
            f"{final_n} records retained with assigned commodity class",
            f"{df['SPECIES'].nunique()} distinct species/trees found; "
            f"{int(df['SPECIES'].str.startswith('Unspecified').sum())} records have no specific tree recorded",
        ],
    })
    return CleanResult(df, raw_n, dup_n, miss_before, miss_after, final_n, rules, unmapped)


def _norm(s):
    s = clean_text(s)
    s = "" if pd.isna(s) else str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = s.replace("sta.", "santa ").replace("sta ", "santa ")
    s = re.sub(r"\b(brgy|barangay|pob)\b\.?", " ", s)
    for r, n in (("iii", "3"), ("ii", "2")):
        s = re.sub(rf"\b{r}\b", n, s)
    return re.sub(r"[^a-z0-9]", "", s)


def build_centroid_index(centroids):
    """Lookup that ignores capitals, 'Sta.' vs 'Santa', 'Brgy' and punctuation."""
    return {(_norm(m), _norm(b)): v for (m, b), v in centroids.items()}


def find_centroid(index, muni, brgy):
    return index.get((_norm(muni), _norm(brgy)), (np.nan, np.nan))


def load_centroids(file_bytes):
    """Optional CSV with columns MUNI_CITY, BARANGAY, lat, lon -> {(muni, brgy): (lat, lon)}."""
    # utf-8-sig drops the invisible BOM that Excel adds; sep=None detects comma/semicolon/tab
    cdf = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding="utf-8-sig")
    cdf.columns = [str(c).replace("﻿", "").strip().strip('"').lower().replace(" ", "_") for c in cdf.columns]
    ren = {"muni_city": "muni", "municipality": "muni", "city": "muni", "town": "muni",
           "barangay": "brgy", "brgy_name": "brgy", "barangay_name": "brgy",
           "latitude": "lat", "y": "lat", "longitude": "lon", "lng": "lon", "long": "lon", "x": "lon"}
    found = list(cdf.columns)
    cdf = cdf.rename(columns=ren)
    missing = {"muni", "brgy", "lat", "lon"} - set(cdf.columns)
    if missing:
        raise ValueError(f"the file's columns are {found}; it needs MUNI_CITY, BARANGAY, lat, lon "
                         "(first line of the file must be exactly: MUNI_CITY,BARANGAY,lat,lon)")
    out = {}
    for _, r in cdf.dropna(subset=["muni", "brgy", "lat", "lon"]).iterrows():
        out[(clean_text(r["muni"]), clean_text(r["brgy"]))] = (float(r["lat"]), float(r["lon"]))
    return out
