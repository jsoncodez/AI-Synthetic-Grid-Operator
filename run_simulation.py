"""Run the grid simulation over 2023-2026 and write the page's data (frontend/data.js and frontend/data/).

    python3 run_simulation.py                              # full run (trains deep Q-learning the first time)
    python3 run_simulation.py --retrain                    # train deep Q-learning again
    python3 run_simulation.py --to 2023-02-28 --no-write   # quick check on a short period

Every hour runs four times, once per operator, all facing the same line faults:
  - no AI:            every breaker closed, nothing fixed
  - search:           hill climbing picks up to 3 breaker flips an hour
  - deep Q-learning:  a neural network trained on 2019-2022 picks the flips
  - hybrid:           hill climbing over the network's top 5 moves
Inputs come from data/test_hours.json (built by build_test_hours.py).
Needs numpy and torch.
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

import grid_network
import deep_q_learning as dqn
import grid_physics
import build_practice_days

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "data", "test_hours.json")
FRONTEND = os.path.join(HERE, "frontend")
MODEL = os.path.join(HERE, "models", "dqn_trips.pt")
EPISODES = 1000              # practice episodes of 3 days
DEMO_CHUNKS = 120            # demonstrations: the search on 120 runs of 4 practice days
HELD = 40                    # held-out practice days for the learning curve and for picking the best checkpoint
OPS = ("n", "s", "q", "h")


# ---------------------------------------------------------------- everything one process needs
def build(opts):
    """The network, its physics, the practice and test data, and the functions that use them."""
    sim = SimpleNamespace(opts=opts)
    buses, lines = grid_network.make_network()
    bus_ids = [b[0] for b in buses]
    bus_index = {b: k for k, b in enumerate(bus_ids)}
    bus_xy = {b[0]: (b[3], b[4]) for b in buses}
    names = {b[0]: b[1] for b in buses}
    reactance = [max(0.03, math.hypot(bus_xy[a][0] - bus_xy[b][0], bus_xy[a][1] - bus_xy[b][1]) / 400) if kind == "line" else 0.02
             for a, b, _, _, kind in lines]
    line_specs = [dict(a=a, b=b, cap=c, cost=k, kind=kind) for a, b, c, k, kind in lines]
    physics = grid_physics.Physics(len(bus_ids), [bus_index[spec["a"]] for spec in line_specs], [bus_index[spec["b"]] for spec in line_specs], reactance,
                         [spec["cap"] for spec in line_specs], [spec["cost"] for spec in line_specs], bus_index["PA"], [spec["kind"] for spec in line_specs],
                         markets=[bus_index[b[0]] for b in buses if b[2] == "import"])
    switchable = [int(k) for k in physics.switchable]
    switch_pos = {k: j for j, k in enumerate(switchable)}
    batteries = [b[0] for b in buses if b[2] == "battery"]
    load_buses = [b[0] for b in buses if b[2] in ("load", "sub") and b[5].get("share")]
    label = lambda k: f"{names[line_specs[k]['a']]}–{names[line_specs[k]['b']]}"
    n_lines = len(line_specs)
    env = dqn.SwitchEnv(physics)
    sim.__dict__.update(buses=buses, lines=lines, bus_ids=bus_ids, bus_index=bus_index, names=names, reactance=reactance, line_specs=line_specs, physics=physics, switchable=switchable,
                      batteries=batteries, env=env)

    def hour_inputs(h):
        units, loads, _ = grid_network.hour_units(buses, h)
        for u in units:
            u["bus"] = bus_index[u["id"]]
        gen_mw = np.bincount([u["bus"] for u in units], [u["out"] for u in units], minlength=len(bus_ids))
        load_mw = np.zeros(len(bus_ids))
        for b, v in loads.items():
            load_mw[bus_index[b]] += v
        return units, gen_mw, load_mw

    def fault_mask(sched, date, hour):
        mask = np.zeros(n_lines, bool)
        mask[sched.get((date, hour), [])] = True
        return mask

    def operate(kind, op_env, units, gen_mw, load_mw, hour, demand, faults, net=None):
        """One operator, one hour. Returns the hour's record."""
        op_env.set_hour(gen_mw, load_mw, hour, demand, faults)
        start, locked = op_env.closed.copy(), op_env.locked.copy()
        moves, rows, stop = [], [], []
        if kind == "s":
            op_env.closed, moves = grid_physics.search_hour(physics, gen_mw, load_mw, op_env.closed, locked, label)
        elif kind == "h":                                         # hybrid: deep Q-learning + hill climbing
            for move in dqn.act_hybrid(net, op_env):
                checked = [(switchable[a], q, gain) for a, q, gain in move["checked"]]
                if move["a"] == op_env.n_act - 1:
                    stop = checked
                    continue
                k = switchable[move["a"]]
                moves.append(dict(kind="line", line=k, act="close" if op_env.closed[k] else "open", save=move["r"], checked=checked))
        elif kind == "q":
            q_moves, rows = dqn.act_record(net, op_env)
            for move in q_moves:
                if move["a"] == op_env.n_act - 1:
                    stop = [(switchable[a] if a < len(switchable) else -1, q) for a, q in move["top"]]
                    continue
                k = switchable[move["a"]]
                moves.append(dict(kind="line", line=k, act="close" if op_env.closed[k] else "open", save=move["r"],
                                  top=[(switchable[a] if a < len(switchable) else -1, q) for a, q in move["top"]]))
        units_after = copy.deepcopy(units)
        redisp = [] if kind == "n" else grid_physics.redispatch(physics, units_after, load_mw, op_env.closed, label)
        gen_after = np.bincount([u["bus"] for u in units_after], [u["out"] for u in units_after], minlength=len(bus_ids))
        before = op_env.closed.copy()
        tripped, sol = op_env.end_hour(gen_after)
        flows = sol["f"]
        dark = {b: round(float(load_mw[bus_index[b]]), 1) for b in load_buses if not sol["act"][bus_index[b]] and load_mw[bus_index[b]] > 0.05}
        rec = dict(f=[round(float(v), 1) for v in flows],
                   o=[int(k) for k in np.flatnonzero(~before & ~locked)],                 # disconnected by the operator
                   tr=[int(k) for k in np.flatnonzero(op_env.repair > 0)],                     # out after protection trips
                   nt=tripped, a=moves + redisp, stop=stop, dk=dark,
                   c=round(sum(u["out"] * u["cost"] for u in units_after) + float(physics.flow_cost(flows))),
                   ls=round(float(physics.losses(flows)), 1), wh=round(float(physics.through(flows)), 1),
                   ov=round(physics.over(flows), 1), un=round(sol["unserved"], 1),
                   rd={u["id"]: round(u["out"] - m0["out"], 1) for u, m0 in zip(units_after, units) if abs(u["out"] - m0["out"]) > 0.4})
        return rec, start, locked, rows

    # ---- practice days (2019-2022), with their own faults; some held out
    practice = build_practice_days.load()
    practice_dates = sorted(practice)
    held = practice_dates[-400::10][:HELD]
    train_days = [date for date in practice_dates if date not in held]
    practice_faults = grid_physics.fault_schedule(practice_dates, len(switchable), physics.faultable, seed=472)
    cache = {}

    def day_hours(date, full=False):
        if date not in cache:
            out = []
            for hour, (demand, sun, price) in enumerate(practice[date]):
                units, gen_mw, load_mw = hour_inputs(dict(D=demand, sun=sun, price=price, plan={b: (0.0, 0.0) for b in batteries}))
                out.append((gen_mw, load_mw, hour, demand, fault_mask(practice_faults, date, hour), units))
            cache[date] = out
        return cache[date] if full else [x[:5] for x in cache[date]]

    def eval_day(policy, date):
        """One held-out day for one policy ('n', 's', or a network's weights)."""
        net = None
        if not isinstance(policy, str):
            net = dqn.make_net(env.n_in, env.n_act)
            net.load_state_dict(policy)
        op_env, tot = dqn.SwitchEnv(physics), dict(over=0.0, unserved=0.0, edge=0.0, moves=0.0)
        for gen_mw, load_mw, hour, demand, faults, units in day_hours(date, full=True):
            rec, *_ = operate(policy if isinstance(policy, str) else "q", op_env, units, gen_mw, load_mw, hour, demand, faults, net)
            tot["over"] += rec["ov"]; tot["unserved"] += rec["un"]
            tot["edge"] += float(sum(abs(v) * spec["cost"] for v, spec in zip(rec["f"], line_specs)))
            tot["moves"] += sum(1 for a in rec["a"] if a["kind"] == "line")
        return tot

    def replay(start, locked, gen_mw, load_mw, hour, demand, seq, op_env):
        """Play moves from a given state in a scratch environment; returns the experience."""
        op_env.closed, op_env.locked, op_env.gen_mw, op_env.load_mw, op_env.hour, op_env.demand, op_env.steps = start.copy(), locked, gen_mw, load_mw, hour, demand, 0
        op_env._evaluate()
        rows = []
        for a in seq:
            obs, allowed = op_env.features(), op_env.mask()
            if not allowed[a]:
                break
            r, done = op_env.step(a)
            rows.append((obs, a, r, op_env.features(), allowed, op_env.mask(), done))
            if done:
                break
        return rows

    def search_seq(start, locked, gen_mw, load_mw):
        _, search_moves = grid_physics.search_hour(physics, gen_mw, load_mw, start.copy(), locked, label)
        seq = [switch_pos[m["line"]] for m in search_moves]
        return seq + ([env.n_act - 1] if len(seq) < dqn.MAX_STEPS else [])

    def demo_chunk(start):
        """The search on 4 practice days in a row, replayed as demonstrations."""
        rows, scratch, op_env = [], dqn.SwitchEnv(physics), dqn.SwitchEnv(physics)
        for date in train_days[start:start + 4]:
            for gen_mw, load_mw, hour, demand, faults in day_hours(date):
                op_env.set_hour(gen_mw, load_mw, hour, demand, faults)
                seq = search_seq(op_env.closed, op_env.locked, gen_mw, load_mw)
                got = replay(op_env.closed, op_env.locked, gen_mw, load_mw, hour, demand, seq, scratch)
                rows += got
                for a in seq[:len(got)]:
                    if a != env.n_act - 1:
                        op_env.closed[switchable[a]] = not op_env.closed[switchable[a]]
                op_env.end_hour()
        return rows

    # ---- the test period
    def test_data():
        with open(SOURCE) as f:
            src = json.load(f)
        col = {k: j for j, k in enumerate(src["hour_fields"])}
        by_day = {}
        for i, r in enumerate(src["hours"]):
            by_day.setdefault(r[col["t"]][:10], []).append(i)
        days = sorted(date for date, day_rows in by_day.items() if len(day_rows) == 24 and (opts["to"] is None or date <= opts["to"]))
        return SimpleNamespace(col=col, hours=src["hours"], by_day=by_day, days=days, solar_mw=src["params"]["solar_mw"],
                               sched=grid_physics.fault_schedule(days, len(switchable), physics.faultable, seed=471))

    def test_hours(test):
        """Every test hour's inputs, with the batteries' daily plans (dynamic programming)."""
        import_markup, levels = 1 + grid_network.IMPORT_PREMIUM, {b: 2 for b in batteries}
        for date in test.days:
            day_rows = test.by_day[date]
            forecasts = [dict(D=test.hours[i][test.col["Dh2"]], sun=test.hours[i][test.col["sh"]] / test.solar_mw, price=test.hours[i][test.col["pda"]] / import_markup) for i in day_rows]
            start_levels = dict(levels)
            plan, levels = grid_network.plan_battery(buses, forecasts, levels)
            hours = []
            for k, i in enumerate(day_rows):
                r = test.hours[i]
                h = dict(D=r[test.col["D"]], sun=r[test.col["solar"]] / test.solar_mw, price=r[test.col["price"]] / import_markup, plan={b: plan[b][k] for b in batteries})
                hours.append((h, forecasts[k], r[test.col["t"]][11:13]))
            yield date, hours, plan, start_levels

    def run_operator(kind, state=None):
        """One operator over the whole test period. Returns its hourly records."""
        test = test_data()
        net = None
        if state is not None:
            net = dqn.make_net(env.n_in, env.n_act)
            net.load_state_dict(state)
            net.eval()
        op_env, out = dqn.SwitchEnv(physics), []
        for date, hours, plan, start_levels in test_hours(test):
            day = []
            for k, (h, forecast, t) in enumerate(hours):
                units, gen_mw, load_mw = hour_inputs(h)
                rec, *_ = operate(kind, op_env, units, gen_mw, load_mw, k, h["D"], fault_mask(test.sched, date, k), net)
                day.append(rec)
            out.append(day)
        return dict(days=out)

    sim.__dict__.update(hour_inputs=hour_inputs, fault_mask=fault_mask, operate=operate, day_hours=day_hours, eval_day=eval_day,
                      demo_chunk=demo_chunk, run_operator=run_operator, test_data=test_data, test_hours=test_hours,
                      held=held, train_days=train_days)
    return sim


def forecast_eval(test):
    """How far each day-ahead demand forecast was from the actual demand over the test period
    (mean absolute percentage error), and how often the actual fell inside our 90% range."""
    rows = [test.hours[i] for date in test.days for i in test.by_day[date]]
    demand = [r[test.col["D"]] for r in rows]
    mape = lambda f: round(sum(abs(r[test.col[f]] - y) / y for r, y in zip(rows, demand)) / len(rows), 4)
    inside = sum(abs(y - r[test.col["Dh2"]]) <= 1.645 * r[test.col["sd2"]] for r, y in zip(rows, demand)) / len(rows)
    return dict(ours=mape("Dh2"), pjm=mape("Dp"), naive=mape("Dn"), cover90=round(inside, 3))


def sum_dicts(parts):
    out = {}
    for part in parts:
        for k, v in part.items():
            out[k] = out.get(k, 0.0) + v
    return out


# ---------------------------------------------------------------- worker processes
_sim = None


def _init(opts):
    global _sim
    torch.set_num_threads(1)                   # one thread per process: the cores are used by the processes
    _sim = build(opts)


def _task(name, *a):
    return getattr(_sim, name)(*a)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--to", default=None, help="last day to simulate, YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="worker processes (default: every core)")
    parser.add_argument("--no-write", action="store_true", help="don't write the page's data (for experiments)")
    args = parser.parse_args(argv)
    opts = dict(to=args.to)
    t0 = time.time()
    sim = build(opts)
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(opts,))

    def evaluate(policy):
        """Average per day over the held-out days, one day per worker."""
        policy_arg = policy if isinstance(policy, str) else copy.deepcopy(policy.state_dict())
        tot = sum_dicts(pool.map(_task, ["eval_day"] * len(sim.held), [policy_arg] * len(sim.held), sim.held))
        return {k: round(v / len(sim.held), 1) for k, v in tot.items()}

    t1 = time.time()
    baseline = dict(none=evaluate("n"), search=evaluate("s"))
    print(f"held-out practice days ({len(sim.held)}): per day, no AI {baseline['none']}, search {baseline['search']} ({time.time() - t1:.0f}s)")
    if os.path.exists(MODEL) and not args.retrain:
        saved = torch.load(MODEL, weights_only=False)
        net = dqn.make_net(sim.env.n_in, sim.env.n_act)
        net.load_state_dict(saved["state"])
        curve = saved["curve"]
        print(f"deep Q-learning: loaded the trained network from {os.path.relpath(MODEL, HERE)}")
    else:
        t1 = time.time()                                          # demonstrations: the search's moves, to learn from first
        rng = np.random.default_rng(7)
        starts = [int(rng.integers(len(sim.train_days) - 4)) for _ in range(DEMO_CHUNKS)]
        demos = [r for rows in pool.map(_task, ["demo_chunk"] * len(starts), starts) for r in rows]
        print(f"recorded {len(demos):,} demonstrated moves from the search on {DEMO_CHUNKS * 4} practice days ({time.time() - t1:.0f}s)")
        t1 = time.time()
        net, curve = dqn.train(sim.env, sim.day_hours, sim.train_days, evaluate, demos, episodes=EPISODES)
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        torch.save(dict(state=net.state_dict(), curve=curve), MODEL)
        print(f"deep Q-learning: trained on {EPISODES * dqn.EPISODE_DAYS} practice days in {time.time() - t1:.0f}s")
    state = copy.deepcopy(net.state_dict())

    # ---- 2023-2026: the operators at once, one process each
    t1 = time.time()
    futures = {k: pool.submit(_task, "run_operator", k, state if k in ("q", "h") else None) for k in OPS}
    test = sim.test_data()
    common = list(sim.test_hours(test))                                    # the hours' shared data (demand, prices, batteries)
    results = {k: f.result() for k, f in futures.items()}
    pool.shutdown()
    print(f"ran {len(test.days)} days ({test.days[0]} .. {test.days[-1]}) with {len(OPS)} operators in parallel in {time.time() - t1:.0f}s")

    round1 = lambda v: round(float(v), 1)
    months, month, month_days, daily, daily_D = [], None, [], {}, {}
    totals = {k: dict(cost=0.0, over=0.0, moves=0, rd=0.0, un=0.0, trips=0, ls=0.0, wh=0.0) for k in OPS}
    os.makedirs(os.path.join(FRONTEND, "data"), exist_ok=True)

    def flush():
        if month is None:
            return
        months.append(month)
        if args.no_write:
            return
        with open(os.path.join(FRONTEND, "data", f"{month}.js"), "w") as f:
            f.write("(window.NET_MONTH = window.NET_MONTH || {})[" + json.dumps(month) + "] = " +
                    json.dumps(dict(days=month_days), separators=(",", ":")) + ";\n")

    for day_i, (date, hours, plan, start_levels) in enumerate(common):
        if date[:7] != month:
            flush()
            month, month_days = date[:7], []
        battery_level, out = dict(start_levels), []
        day_tot = {k: [0.0, 0.0, 0, 0.0, 0] for k in OPS}
        for k, (h, forecast, t) in enumerate(hours):
            units, gen_mw, load_mw = sim.hour_inputs(h)
            bat = []
            for b in sim.batteries:
                mw_in, mw_out = plan[b][k]
                battery_level[b] += (1 if mw_in > 0 else 0) - (1 if mw_out > 0 else 0)
                bat.append([round1(mw_in), round1(mw_out), battery_level[b] * next(x[5]["mw"] for x in sim.buses if x[0] == b)])
            recs = {kind: results[kind]["days"][day_i][k] for kind in OPS}
            row = test.hours[test.by_day[date][k]]
            out.append(dict(t=t, D=round1(h["D"]), mk=round1(h["price"]), fD=round1(forecast["D"]), fp=round1(forecast["price"]),
                            fs=round1(row[test.col["sd2"]]), fP=round1(row[test.col["Dp"]]), fN=round1(row[test.col["Dn"]]),       # forecast spread, PJM's and naive forecasts
                            g={u["id"]: round1(u["out"]) for u in units if u["out"] > 0.05 and not u["id"].startswith("BAT")}, bat=bat,
                            flt=[int(x) for x in np.flatnonzero(sim.fault_mask(test.sched, date, k))], **recs))
            for kind in OPS:
                rec = recs[kind]
                day_tot[kind][0] += rec["c"]; day_tot[kind][1] += rec["ov"]; day_tot[kind][3] += rec["un"]
                day_tot[kind][2] += sum(1 for a in rec["a"] if a["kind"] == "line")
                day_tot[kind][4] += len(rec["nt"])
                totals[kind]["rd"] += sum(abs(v) for v in rec["rd"].values()) / 2
                totals[kind]["ls"] += rec["ls"]; totals[kind]["wh"] += rec["wh"]
        month_days.append(dict(date=date, hours=out))
        daily_D[date] = round(sum(h["D"] for h, _, _ in hours))     # the day's demand, MWh
        daily[date] = [round(v, 1) if j in (1, 3) else round(v) for kind in OPS for j, v in enumerate(day_tot[kind])]
        for kind in OPS:
            op_tot = totals[kind]
            op_tot["cost"] += day_tot[kind][0]; op_tot["over"] += day_tot[kind][1]; op_tot["moves"] += day_tot[kind][2]
            op_tot["un"] += day_tot[kind][3]; op_tot["trips"] += day_tot[kind][4]
    flush()
    n_days = len(test.days)
    print(f"{sum(1 for v in test.sched.values() if v)} fault-hours")
    for kind, op_name in (("n", "no AI"), ("s", "search"), ("q", "deep Q-learning"), ("h", "hybrid")):
        op_tot = totals[kind]
        print(f"  {op_name:<16} cost/day ${op_tot['cost'] / n_days:,.0f}  unserved {op_tot['un'] / n_days:,.1f} MWh/day  overload {op_tot['over'] / n_days:,.1f} MWh/day  "
              f"protection trips {op_tot['trips'] / n_days:.2f}/day  breaker operations {op_tot['moves'] / n_days:.1f}/day  redispatch {op_tot['rd'] / n_days:,.0f} MWh/day  "
              f"losses {op_tot['ls'] / n_days:,.0f} MWh/day  through markets {op_tot['wh'] / n_days:,.0f} MWh/day")
    if args.no_write:
        print(f"total {time.time() - t0:.0f}s")
        return
    meta = dict(buses=[dict(id=b, name=name, kind=kind, x=x, y=y, **extra) for b, name, kind, x, y, extra in sim.buses],
                lines=[dict(spec, x=round(react, 3)) for spec, react in zip(sim.line_specs, sim.reactance)],
                months=months, days=test.days, daily=daily, daily_D=daily_D, bats=sim.batteries,
                totals={k: dict(cost=round(v["cost"] / n_days), over=round(v["over"] / n_days, 1), moves=round(v["moves"] / n_days, 1),
                                rd=round(v["rd"] / n_days), un=round(v["un"] / n_days, 1), trips=round(v["trips"] / n_days, 2),
                                ls=round(v["ls"] / n_days), wh=round(v["wh"] / n_days)) for k, v in totals.items()},
                dqn=dict(curve=curve, ref=baseline, held=sim.held, practice_days=EPISODES * dqn.EPISODE_DAYS, hidden=dqn.HIDDEN, gamma=dqn.GAMMA,
                         train_from=sim.train_days[0], train_to=sim.train_days[-1]),
                hybrid=dict(top_k=dqn.TOP_K), forecast=forecast_eval(test),
                params=dict(solar_mw=grid_network.SOLAR_MW, import_premium=grid_network.IMPORT_PREMIUM, n_subs=grid_network.N_SUBS, seed=grid_network.SEED,
                            switch_cost=grid_physics.SWITCH_COST, max_open=grid_physics.MAX_OPEN, voll=grid_physics.VOLL, overload=grid_physics.OVERLOAD,
                            trip_at=grid_physics.TRIP_AT, repair_h=grid_physics.REPAIR_H, faults_per_day=grid_physics.FAULTS_PER_DAY,
                            loss_price=grid_physics.LOSS_PRICE, wheel=grid_physics.WHEEL, n_switch=len(sim.switchable)))
    with open(os.path.join(FRONTEND, "data.js"), "w") as f:
        f.write("window.NET = " + json.dumps(meta, separators=(",", ":")) + ";\n")
    size = sum(os.path.getsize(os.path.join(FRONTEND, "data", m + ".js")) for m in months) / 1e6
    print(f"wrote frontend/data.js and {len(months)} monthly files ({size:.1f} MB) in {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
