"""Download hourly PJM grid data from the EIA API (needs EIA_API_KEY in .env).

    python3 eia_fetch.py --full-years 2019 2026   # data/eia930_full.csv: PJM demand and PJM's forecast
    python3 eia_fetch.py                          # data/eia930.csv: PJM generation by fuel (for prices)

Data is pulled in one-week chunks, cached in data/cache/, so a rerun resumes.
"""
import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import eia_client  # noqa: E402

# PJM plus the balancing authorities around it (for imports and the routing graph)
DEFAULT_BAS = ["PJM", "MISO", "NYIS", "ISNE", "TVA", "DUK", "CPLE", "CPLW", "LGEE",
               "SOCO", "SC", "SCEG", "AECI", "SWPP", "FPC", "FPL", "ERCO"]
PJM_ZONES = ["BC", "PEP", "DPL", "AP"]   # BGE, Pepco, Delmarva, Allegheny: the Maryland zones


def weeks(start, end):
    day, last = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while day <= last:
        week_end = min(last, day + dt.timedelta(days=6))
        yield day.isoformat(), week_end.isoformat()
        day = week_end + dt.timedelta(days=1)


def fetch_chunk(key, cache_dir, name, route, facets, start, end):
    path = os.path.join(cache_dir, f"{name}_{start}_{end}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    params = [("frequency", "hourly"), ("data[0]", "value"),
              ("start", f"{start}T00"), ("end", f"{end}T23")] + facets
    rows = eia_client.get_all(route, params, key, f"{name} {start}", quiet=True, retries=6)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f)
    os.replace(tmp, path)
    return rows


def fetch_generators(key, state):
    base = [("frequency", "monthly"), ("data[0]", "net-summer-capacity-mw"),
            ("facets[stateid][]", state)]
    latest = eia_client.get("electricity/operating-generator-capacity/data",
                         base + [("sort[0][column]", "period"), ("sort[0][direction]", "desc"),
                                 ("length", 1)], key, retries=6)["response"]["data"][0]["period"]
    rows = eia_client.get_all("electricity/operating-generator-capacity/data",
                           base + [("start", latest), ("end", latest)], key, f"generators {state}",
                           retries=6)
    keep = ("plantid", "plantName", "generatorid", "energy_source_code", "prime_mover_code",
            "technology", "net-summer-capacity-mw", "status", "balancing_authority_code", "period")
    return latest, [{k: r.get(k) for k in keep} for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2025-06-01", help="YYYY-MM-DD (UTC)")
    parser.add_argument("--end", default="2025-08-31", help="YYYY-MM-DD (UTC)")
    parser.add_argument("--ba", nargs="+", default=DEFAULT_BAS, help="demand/forecast/interchange")
    parser.add_argument("--fuel-ba", nargs="+", default=["PJM"], help="generation by fuel")
    parser.add_argument("--zones", nargs="+", default=PJM_ZONES, help="PJM zones")
    parser.add_argument("--state", default="MD", help="state for the generator inventory")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="data/eia930.csv")
    parser.add_argument("--history", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="fetch June-August of each year FIRST..LAST: PJM demand, forecast, "
                         "fuel mix and the BGE/Pepco zones only -> data/eia930_history.csv")
    parser.add_argument("--full-years", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="fetch every hour of FIRST..LAST (up to yesterday): PJM demand and "
                         "PJM's day-ahead forecast only -> data/eia930_full.csv")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths are relative to the project folder
    kinds = ("region", "fuel", "zones", "interchange")
    windows = [(args.start, args.end)]
    if args.full_years:
        a, b = args.full_years
        last = (dt.date.today() - dt.timedelta(days=1)).isoformat()
        windows = [(f"{y}-01-01", min(f"{y}-12-31", last)) for y in range(a, b + 1) if f"{y}-01-01" <= last]
        kinds = ("region",)
        args.ba, args.state = ["PJM"], ""
        if args.out == "data/eia930.csv":
            args.out = "data/eia930_full.csv"
    elif args.history:
        a, b = args.history
        windows = [(f"{y}-06-01", f"{y}-08-31") for y in range(a, b + 1)]
        kinds = ("region", "zones")          # fuel mix not needed: solar is simulated
        args.ba, args.zones, args.state = ["PJM"], ["BC", "PEP"], ""
        if args.out == "data/eia930.csv":
            args.out = "data/eia930_history.csv"
    key = eia_client.api_key()
    data_dir = os.path.dirname(args.out) or "."
    cache = os.path.join(data_dir, "cache")
    os.makedirs(cache, exist_ok=True)

    ba_facets = [("facets[respondent][]", b) for b in args.ba]
    jobs = []
    prefix = "full_" if args.full_years else "hist_" if args.history else ""   # fewer BAs: separate cache names
    for win_start, win_end in windows:
        for wk_start, wk_end in weeks(win_start, win_end):
            spec = dict(
                region=("electricity/rto/region-data/data",
                        ba_facets + [("facets[type][]", "D"), ("facets[type][]", "DF")]),
                fuel=("electricity/rto/fuel-type-data/data",
                      [("facets[respondent][]", b) for b in args.fuel_ba]),
                zones=("electricity/rto/region-sub-ba-data/data",
                       [("facets[parent][]", "PJM")] + [("facets[subba][]", z) for z in args.zones]),
                interchange=("electricity/rto/interchange-data/data",
                             [("facets[fromba][]", b) for b in args.ba]))
            for k in kinds:
                jobs.append((prefix + k, *spec[k], wk_start, wk_end))

    results, failed = {}, []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_chunk, key, cache, *job): job for job in jobs}
        for i, future in enumerate(cf.as_completed(futures), 1):
            job = futures[future]
            try:
                results[(job[0], job[3])] = future.result()
                status = f"{len(results[(job[0], job[3])]):,} rows"
            except Exception as err:   # noqa: BLE001 - report and keep going
                failed.append(job)
                status = f"FAILED ({str(err)[:60]})"
            print(f"[{i}/{len(jobs)}] {job[0]:<11} {job[3]}..{job[4]}  {status}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} chunks failed (EIA API timeouts). Run again to resume; "
                 f"finished chunks are cached in {cache}/")

    n_rows = 0
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["period", "respondent", "series", "value"])
        for (kind, _), rows in sorted(results.items()):
            for r in rows:
                kind = kind.removeprefix("hist_").removeprefix("full_")
                if kind == "region":
                    writer.writerow([r["period"], r["respondent"], r["type"], r["value"]])
                elif kind == "fuel":
                    writer.writerow([r["period"], r["respondent"], "FUEL:" + r["fueltype"], r["value"]])
                elif kind == "zones":
                    writer.writerow([r["period"], r["subba"], "D", r["value"]])
                else:
                    writer.writerow([r["period"], r["fromba"], "TO:" + r["toba"], r["value"]])
                n_rows += 1
    print(f"wrote {n_rows:,} rows to {args.out}")

    if args.state:
        period, gens = fetch_generators(key, args.state)
        path = os.path.join(data_dir, f"generators_{args.state}.json")
        with open(path, "w") as f:
            json.dump(dict(state=args.state, period=period, generators=gens), f, indent=1)
        print(f"wrote {len(gens)} generators ({args.state}, {period}) to {path}")


if __name__ == "__main__":
    main()
