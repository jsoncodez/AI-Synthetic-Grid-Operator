"""Build the 2019-2022 practice days deep Q-learning trains on (saved in models/train_hours.json).

Each hour: the town's demand, sunlight per MW of panels, and the market price. Training on
earlier years means the AI is never tested on days it practised on.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(HERE, "models", "train_hours.json")


def load(log=print):
    """{date: [(D, sun per MW, price) x 24]} for 2019-2022."""
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            return json.load(f)
    from data_prep import hourly_inputs as hourly
    from data_prep.eia_data import load_eia
    from data_prep.market_prices import SupplyCurve, build_fleet
    from data_prep.solar_output import RealSolar
    data_file = lambda f: os.path.join(DATA, f)
    log("building 2019-2022 practice hours from the town model's data (once)...")
    eia = load_eia(data_file("eia930_full.csv"))
    by_date = {d[0].t.date(): d for d in eia.bas["PJM"].days}
    dates = sorted(by_date)
    train = [d for d in dates if d.year < 2023]
    town_scale = hourly.TOWN_PEAK / max(h.D for d in dates for h in by_date[d])
    fuel = load_eia(data_file("eia930.csv")).bas["PJM"]
    curve = SupplyCurve(build_fleet(fuel.split(0.7)[0]))
    ranks = hourly.load_ranks(by_date, train)
    sun = RealSolar(data_file("solar_baltimore.csv"), hourly.SOLAR_MW, hourly.clear_sky).fit_typical([by_date[d] for d in train])
    table = sun.table([by_date[d] for d in train], real_forecasts=False)
    out = {}
    for d in train:
        if len(by_date[d]) != 24 or any((d, hr) not in table for hr in range(24)):
            continue
        out[d.isoformat()] = [(round(h.D * town_scale, 1), round(table[d, hr]["solar"] / hourly.SOLAR_MW, 4),
                               round(hourly.market_price(curve, ranks, d, h.D), 2)) for hr, h in enumerate(by_date[d])]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(out, f)
    log(f"  {len(out)} practice days")
    return out


if __name__ == "__main__":
    d = load()
    print(len(d), min(d), max(d))
