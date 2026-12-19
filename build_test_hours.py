"""Build data/test_hours.json: every 2023-2026 hour the simulation runs on.

    python3 build_test_hours.py                          # needs the CSVs from eia_fetch.py and weather_fetch.py
    python3 build_test_hours.py --test-to 2023-03-31     # quick check (overwrites the file with a short period)

Each hour has the town's demand, sunlight and market price, plus what was forecast the
day before. The demand forecast (data_prep/demand_forecast.py) is trained on 2019-2022,
saved in models/, and reused until its data or code changes (--no-cache forces a retrain).
"""
import argparse
import datetime as dt
import json
import os
import time

from data_prep import model_cache as cache
from data_prep import demand_forecast as forecast
from data_prep import hourly_inputs as hourly
from data_prep.eia_data import load_eia
from data_prep.market_prices import SupplyCurve, build_fleet
from data_prep.solar_output import RealSolar

HERE = os.path.dirname(os.path.abspath(__file__))
CITIES = {"Chicago": 0.19, "Columbus": 0.19, "Richmond": 0.17, "Philadelphia": 0.11,   # share of PJM demand
          "Newark": 0.11, "Baltimore": 0.08, "Washington": 0.08, "Pittsburgh": 0.07}
FORGET = 0.997             # nightly forecast update: older days count 0.3% less each day
HOUR_FIELDS = ["t", "D", "Dh", "sd", "Dh2", "sd2", "Dp", "Dn", "solar", "sh", "ssd", "clear", "sky", "skyf",
               "price", "pda", "buy", "sell", "m", "down", "known", "busy"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/eia930_full.csv", help="hourly PJM demand and PJM's forecast")
    parser.add_argument("--fuel", default="data/eia930.csv", help="PJM generation by fuel, for the supply curve")
    parser.add_argument("--weather", default="data/weather_pjm.csv")
    parser.add_argument("--sunlight", default="data/solar_baltimore.csv")
    parser.add_argument("--test-from", type=int, default=2023)
    parser.add_argument("--test-to", default=None, help="last test day, YYYY-MM-DD")
    parser.add_argument("--no-cache", action="store_true", help="retrain the forecast even if a saved one matches")
    parser.add_argument("--out", default="data/test_hours.json")
    args = parser.parse_args(argv)
    os.chdir(HERE)
    cache.ENABLED = not args.no_cache
    hourly.IMPORT_PREMIUM = 0.20
    t0 = time.time()

    eia = load_eia(args.data)
    by_date = {d[0].t.date(): d for d in eia.bas["PJM"].days}
    dates = sorted(by_date)
    train = [d for d in dates if d.year < args.test_from]
    test = [d for d in dates if d.year >= args.test_from and (args.test_to is None or d <= dt.date.fromisoformat(args.test_to))]
    print(f"train {train[0]} .. {train[-1]} ({len(train)} days), test {test[0]} .. {test[-1]} ({len(test)} days)")

    # ---- Bayesian demand forecast: trained on 2019-2022, then one copy frozen and one that keeps learning
    weather = forecast.Weather(args.weather, CITIES)
    forecast_key = cache.fingerprint([args.data, args.weather], ["data_prep/demand_forecast.py", "data_prep/eia_data.py"],
                           dict(test_from=args.test_from, test_to=args.test_to, forget=FORGET, cities=CITIES))

    def train_forecast():
        print("training the Bayesian demand forecast (a few minutes)...")
        model = forecast.BayesDemandModel(weather=weather).fit(by_date, train)
        return (model.m, model.predict(by_date, test), model.copy().predict_online(by_date, test, FORGET),
                model.predict(by_date, train, forecast=False))
    _, frozen, online, _ = cache.cached("bayesian_forecast_with_train", forecast_key, train_forecast)

    keys = [town_scale for town_scale in frozen if town_scale in online]
    days = sorted({d for d, _ in keys if all((d, h) in frozen and (d, h) in online for h in range(24))})
    keys = [(d, h) for d in days for h in range(24)]
    score = forecast.evaluate({town_scale: online[town_scale] for town_scale in keys}, by_date)
    print(f"demand forecast error (keeps learning): {score['mape']:.1%}, inside its 90% range {score.get('coverage90') or 0:.0%} of hours")

    # ---- the town: size, prices, sunlight
    town_scale = hourly.TOWN_PEAK / max(h.D for d in dates for h in by_date[d])
    fuel = load_eia(args.fuel).bas["PJM"]
    curve = SupplyCurve(build_fleet(fuel.split(0.7)[0]))
    ranks = hourly.load_ranks(by_date, train)
    sun = RealSolar(args.sunlight, hourly.SOLAR_MW, hourly.clear_sky).fit_typical([by_date[d] for d in train])
    solar = sun.table([by_date[d] for d in days])
    hours = hourly.build_hours([by_date[d] for d in days], frozen, online, curve, ranks, town_scale, solar)

    round1 = lambda x: round(x, 1)
    out = dict(
        note="2023-2026 hourly inputs (demand, sunlight, prices and their forecasts), built by build_test_hours.py",
        hour_fields=HOUR_FIELDS,
        hours=[[r["t"].strftime("%Y-%m-%dT%H:00"), round(r["D"]), round(r["D_hat"]), round(r["D_sd"]), round(r["D_hat2"]), round(r["D_sd2"]),
                round(r["D_pjm"]), round(r["D_naive"]), round(r["solar"]), round(r["solar_hat"]), round(r["solar_sd"]), round(r["clear"]),
                r["sky"][0], r["sky_fc"][0], round1(r["price"]), round1(hourly.ahead_price(r)), round1(hourly.last_minute_price(r["price"])), round1(hourly.sell_price(r["price"])),
                round(r["m"], 2), r["down"], r["known"], r["busy"]]
               for r in hours],
        params=dict(solar_mw=hourly.SOLAR_MW),
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out}: {len(hours):,} hours, {days[0]} .. {days[-1]} ({os.path.getsize(args.out) / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
