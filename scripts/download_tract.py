#!/usr/bin/env python3
"""Download tract-level ACS 5-year estimates for all census tracts in the US.

Same column names and conventions as the county-level downloader. Tract-level
queries require `for=tract:*&in=state:XX` (the county is a wildcard inside a
state), so this loops over the 50 states + DC.

Usage:
    python scripts/download_tract.py [out_csv]
"""
import csv
import json
import sys

import requests
from dotenv import dotenv_values

GET_VARS = [
    "NAME",
    "B01003_001E",   # Total population
    "B01002_001E",   # Median age
    "B17001_002E",   # In poverty (count)
    "B19013_001E",   # Median household income
    "B25002_001E",   # Total housing units
    "B25064_001E",   # Median gross rent
    "B25010_001E",   # Average household size
]

COLUMNS = [
    "geography_name",
    "total_population",
    "median_household_age",
    "poverty_count",
    "median_household_income",
    "housing_units",
    "median_gross_rent",
    "avg_household_size",
]

URL = "https://api.census.gov/data/2023/acs/acs5"
OUT_CSV = sys.argv[1] if len(sys.argv) > 1 else "data/census_tract.csv"

STATES = [
    "01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29",
    "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42",
    "44", "45", "46", "47", "48", "49", "50", "51", "53", "56", "54", "66",
]


def main():
    key = dotenv_values("/home/alex/git/char-rnn-synthetic-data-gen/.env").get("CENSUS_API_KEY")
    if not key:
        sys.exit("CENSUS_API_KEY not found")

    seen = set()
    rows_kept = []
    n_skipped = 0
    for st in STATES:
        params = {
            "get": ",".join(GET_VARS),
            "for": "tract:*",
            "in": f"state:{st}",
            "key": key,
        }
        resp = requests.get(URL, params=params, timeout=300)
        resp.raise_for_status()
        try:
            data = json.loads(resp.text)
        except Exception as e:
            print(f"state {st}: EMPTY/invalid response (HTTP {resp.status_code}, len {len(resp.text)}) - {repr(resp.text[:100])}", flush=True)
            continue
        header, body = data[0], data[1:]
        idx = {name: i for i, name in enumerate(header)}
        print(f"state {st}: {len(body)} tract rows", flush=True)
        for r in body:
            geo = r[idx["NAME"]]
            vals = [r[idx[v]] for v in GET_VARS[1:]]
            parsed = []
            ok = True
            for v in vals:
                try:
                    parsed.append(float(v))
                except (TypeError, ValueError):
                    ok = False
                    break
            if not ok:
                n_skipped += 1
                continue
            for j, v in enumerate(parsed):
                # -666666666 = suppressed/not available
                if v <= -666666665:
                    parsed[j] = None
            if any(v is None for v in parsed):
                n_skipped += 1
                continue
            if geo in seen:
                continue
            seen.add(geo)
            out = [geo]
            out.append(str(int(parsed[0])))
            out.append(f"{parsed[1]:.1f}")
            out.append(str(int(parsed[2])))
            out.append(str(int(parsed[3])))
            out.append(str(int(parsed[4])))
            out.append(str(int(parsed[5])))
            out.append(f"{parsed[6]:.2f}")
            rows_kept.append(out)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for row in rows_kept:
            writer.writerow(row)
    print(f"kept {len(rows_kept)} rows, skipped {n_skipped} (suppressed/unparseable)")
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
