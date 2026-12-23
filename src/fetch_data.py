"""Pull State x Brand x Quarter prescriptions from the Medicaid State Drug
Utilization Data API (data.medicaid.gov). Aggregation happens on the server."""
import json, pathlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

DATASETS = {
    2021: "7203141e-a04c-504b-93db-4acd34180a94", 2022: "d6acae4a-5f3f-5c8c-88e4-deaaccc7720e",
    2023: "038dab69-6c21-52b9-b12f-7f6801a13246", 2024: "d3e3d75d-8185-57d5-9170-3fdc7a76af21",
    2025: "2fcec2c4-b2da-50f7-afc9-c947395e618f", 2026: "503d70fa-2a68-5adc-a44c-2ee4d3d7fb77"}
# Therapy market -> brands. Names in the file are cut to 10 characters, so match on a prefix.
MARKETS = {
    "SGLT2": ["JARDIANCE", "FARXIGA", "INVOKANA", "STEGLATRO", "SYNJARDY", "XIGDUO"],
    "GLP1": ["OZEMPIC", "TRULICITY", "VICTOZA", "MOUNJARO", "BYDUREON", "RYBELSUS"],
    "Inhalers": ["SYMBICORT", "ADVAIR", "DULERA", "BREO", "TRELEGY", "BREZTRI"],
    "Anticoagulants": ["ELIQUIS", "XARELTO", "PRADAXA", "SAVAYSA"],
    "Antipsychotics": ["VRAYLAR", "REXULTI", "LATUDA", "CAPLYTA"]}
URL = "https://data.medicaid.gov/api/1/datastore/query/"

def pull(job):
    market, brand, year = job
    s = lambda alias, col: {"alias": alias, "expression": {"operator": "sum", "operands": [col]}}
    body = {"properties": ["state", "quarter", "product_name", "suppression_used",
                           s("rx", "number_of_prescriptions"), s("amount", "total_amount_reimbursed"),
                           {"alias": "rows", "expression": {"operator": "count", "operands": ["ndc"]}}],
            "conditions": [{"property": "product_name", "value": brand[:9] + "%", "operator": "like"}],
            "groupings": [{"property": p} for p in ("state", "quarter", "product_name", "suppression_used")],
            "limit": 8000, "schema": False}
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL + DATASETS[year], json.dumps(body).encode(), {"Content-Type": "application/json"})
            res = json.load(urllib.request.urlopen(req, timeout=180))
            assert res["count"] == len(res["results"]), "paged result"
            return [dict(r, market=market, brand=brand, year=year) for r in res["results"]]
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{job}: {err}")

if __name__ == "__main__":
    jobs = [(m, b, y) for m, bs in MARKETS.items() for b in bs for y in DATASETS]
    with ThreadPoolExecutor(4) as ex:
        rows = [r for part in ex.map(pull, jobs) for r in part]
    df = pd.DataFrame(rows)
    out = pathlib.Path(__file__).parents[1] / "data" / "sdud_state_brand_quarter.csv"
    df.to_csv(out, index=False)
    print(len(df), "rows", df.groupby("brand").rx.apply(lambda s: pd.to_numeric(s).sum()).to_string())
    print(df.product_name.value_counts().to_string())
