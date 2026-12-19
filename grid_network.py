"""The invented Maryland-like grid, each hour's dispatch, and the battery planner.

The grid: 50 substations joined by lines (each with a capacity, a cost per MWh and a
reactance), generators, three batteries, three markets to import from (PJM, MISO, NYISO)
and ten towns. plan_battery plans each battery's day with dynamic programming.
"""
import math
import random


SEED = 471
N_SUBS = 50
SUB_SHARE = 0.40           # 40% of demand is spread over the substations' own local customers; 60% is in the ten towns
SOLAR_MW = 330.0           # four solar farms together (random sizes; see _solar_sizes)
ETA = math.sqrt(0.90)      # battery one-way efficiency
IMPORT_PREMIUM = 0.20      # imported power costs 20% over the market price (plus each tie's adder: MISO +$4, NYISO +$8 for crossing the market seam)
WEAR = 2.0                 # $/MWh through a battery (each way)
X0, X1, Y0, Y1 = 40, 960, 40, 620


def _solar_sizes():
    """Random sizes for the four solar farms (fixed seed), summing to SOLAR_MW; the three with a
    battery beside them are a little bigger. Returns each farm's share of SOLAR_MW."""
    rng = random.Random(SEED + 5)
    weights = {"SOL1": rng.uniform(1.1, 1.4), "SOL2": rng.uniform(1.1, 1.4), "SOL3": rng.uniform(1.1, 1.4), "SOL4": rng.uniform(0.6, 0.9)}
    mw = {k: round(SOLAR_MW * v / sum(weights.values())) for k, v in weights.items()}
    mw["SOL4"] += round(SOLAR_MW) - sum(mw.values())           # whole MW, exactly SOLAR_MW in total
    return {k: v / SOLAR_MW for k, v in mw.items()}

# fixed sites: id, name, kind, x, y, extra
SITES = [
    ("NUC", "Nuclear plant", "nuclear", 640, 585, dict(cap=200, cost=10)),
    ("GAS", "Gas plant", "gas", 640, 230, dict(cap=200, cost=70)),
    ("SOL1", "Solar farm (west)", "solar", 120, 330, dict(share=0.25, cost=0)),
    ("SOL2", "Solar farm (south)", "solar", 360, 560, dict(share=0.25, cost=0)),
    ("SOL3", "Solar farm (east)", "solar", 880, 470, dict(share=0.25, cost=0)),
    ("SOL4", "Solar farm (central)", "solar", 380, 470, dict(share=0.25, cost=0, late=True)),   # added later, in an open spot
    ("BAT1", "Battery (west)", "battery", 120, 410, dict(mw=20, mwh=80, solar="SOL1")),
    ("BAT2", "Battery (south)", "battery", 440, 590, dict(mw=15, mwh=60, solar="SOL2")),
    ("BAT3", "Battery (east)", "battery", 880, 550, dict(mw=15, mwh=60, solar="SOL3")),
    ("PA", "PJM", "import", 480, 45, dict(cap=300, adder=0)),
    ("VA", "MISO", "import", 75, 560, dict(cap=200, adder=4)),
    ("DE", "NYISO", "import", 925, 150, dict(cap=150, adder=8)),
    ("L_BC", "Baltimore City", "load", 660, 135, dict(share=0.22)),
    ("L_TW", "Towson", "load", 545, 110, dict(share=0.08)),
    ("L_HO", "Howard County", "load", 420, 260, dict(share=0.10)),
    ("L_FR", "Frederick", "load", 175, 165, dict(share=0.08)),
    ("L_MC", "Silver Spring", "load", 255, 435, dict(share=0.14)),
    ("L_BE", "Bethesda", "load", 170, 480, dict(share=0.08)),
    ("L_AN", "Annapolis", "load", 610, 400, dict(share=0.09)),
    ("L_SM", "Southern Maryland", "load", 520, 520, dict(share=0.06)),
    ("L_ES", "Eastern Shore", "load", 790, 330, dict(share=0.08)),
    ("L_HA", "Hagerstown", "load", 70, 90, dict(share=0.07)),
]

_SIZES = _solar_sizes()
SITES = [(b, name, kind, x, y, dict(extra, share=_SIZES[b]) if b in _SIZES else extra) for b, name, kind, x, y, extra in SITES]

# ---------------------------------------------------------------- the made-up network
def connected(nodes, edges):
    adj = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(nodes)


def make_network():
    rng = random.Random(SEED)
    subs = []
    while len(subs) < N_SUBS:
        x, y = rng.uniform(X0 + 20, X1 - 20), rng.uniform(Y0 + 30, Y1 - 20)
        if all(math.hypot(x - a, y - b) > 62 for a, b in subs) and all(math.hypot(x - s[3], y - s[4]) > 48 for s in SITES if not s[5].get("late")):
            subs.append((x, y))
    # every substation serves local customers: more near the towns, less out in the country
    towns = [(site[3], site[4]) for site in SITES if site[2] == "load"]
    weights = [1 + 2 * math.exp(-min(math.hypot(x - a, y - b) for a, b in towns) / 150) for x, y in subs]
    total_weight = sum(weights)
    buses = [(f"S{k + 1}", f"Substation {k + 1}", "sub", round(x), round(y), dict(share=round(SUB_SHARE * weight / total_weight, 5)))
             for k, ((x, y), weight) in enumerate(zip(subs, weights))]
    buses += [(b, name, kind, x, y, dict(extra, share=extra["share"] * (1 - SUB_SHARE)) if kind == "load" else extra)
              for b, name, kind, x, y, extra in SITES]
    xy = {b[0]: (b[3], b[4]) for b in buses}
    sub_ids = [b[0] for b in buses if b[2] == "sub"]
    dist = lambda a, b: math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1])

    def crosses(a, b, c, d):
        if len({a, b, c, d}) < 4:
            return False
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = xy[a], xy[b], xy[c], xy[d]
        orient = lambda ax, ay, bx, by, cx, cy: (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return (orient(x1, y1, x2, y2, x3, y3) * orient(x1, y1, x2, y2, x4, y4) < 0 and
                orient(x3, y3, x4, y4, x1, y1) * orient(x3, y3, x4, y4, x2, y2) < 0)

    # mesh: shortest pairs first, keeping a line if it crosses no line already kept
    pairs = sorted(((a, b) for i, a in enumerate(sub_ids) for b in sub_ids[i + 1:] if dist(a, b) < 190), key=lambda p: dist(*p))
    kept = []
    for a, b in pairs:
        if not any(crosses(a, b, c, d) for c, d in kept):
            kept.append((a, b))
    # thin it out so it looks like a grid, not a triangulation, while keeping it connected and keeping
    # at least two lines at every substation (so one fault can't cut a substation off on its own)
    order = list(kept)
    rng.shuffle(order)
    final = list(kept)
    degree = {s: 0 for s in sub_ids}
    for a, b in final:
        degree[a] += 1
        degree[b] += 1
    for edge in order:
        if len(final) <= int(1.45 * N_SUBS):
            break
        if degree[edge[0]] <= 2 or degree[edge[1]] <= 2:
            continue
        trial = [x for x in final if x != edge]
        if connected(sub_ids, trial):
            final = trial
            degree[edge[0]] -= 1
            degree[edge[1]] -= 1
    lines = [(a, b, rng.choice([60, 80, 100, 130, 160]), max(1, round(dist(a, b) / 45)), "line") for a, b in final]
    # generators, batteries, import points and neighbourhoods connect to their nearest substations
    near = lambda s, k: sorted(sub_ids, key=lambda b: dist(s, b))[:k]
    for b, _, kind, _, _, extra in SITES:
        if kind == "load":
            lines.append((near(b, 1)[0], b, 400, 1, "feeder"))
        elif kind == "battery":
            lines.append((extra["solar"], b, extra["mw"], 0, "btie"))      # shares its solar farm's connection to the grid
        else:
            for s in near(b, 2):
                lines.append((b, s, 200 if kind == "import" else 160, 1, "tie"))
    return buses, lines


def hour_units(buses, h):
    """Merit-order dispatch for one hour: cheapest sources first, ignoring the network (the operator fixes that)."""
    units, loads = [], {}
    for b, _, kind, _, _, extra in buses:
        if kind in ("nuclear", "gas"):
            units.append(dict(id=b, max=extra["cap"], cost=extra["cost"]))
        elif kind == "solar":
            units.append(dict(id=b, max=SOLAR_MW * extra["share"] * h["sun"], cost=0.0))
        elif kind == "import":
            units.append(dict(id=b, max=extra["cap"], cost=h["price"] * (1 + IMPORT_PREMIUM) + extra["adder"]))
        elif kind == "battery":
            units.append(dict(id=b, max=h["plan"][b][1], cost=0.0))     # planned discharge
            if h["plan"][b][0] > 0:
                loads[b] = h["plan"][b][0]                               # planned charging
        elif kind in ("load", "sub") and extra.get("share"):
            loads[b] = h["D"] * extra["share"]
    need = sum(loads.values())
    for u in sorted(units, key=lambda u: u["cost"]):
        u["out"] = min(u["max"], need)
        need -= u["out"]
    return units, loads, max(0.0, need)


# ---------------------------------------------------------------- the battery planner (dynamic programming)
LEVELS = 4                 # each battery holds 4 hours at full power: levels 0..4


def marginal_cost(buses, h):
    """The cost of the last MW needed this hour: run the sources cheapest first until demand is met."""
    units = []
    for b, _, kind, _, _, extra in buses:
        if kind in ("nuclear", "gas"):
            units.append((extra["cost"], extra["cap"]))
        elif kind == "solar":
            units.append((0.0, SOLAR_MW * extra["share"] * h["sun"]))
        elif kind == "import":
            units.append((h["price"] * (1 + IMPORT_PREMIUM) + extra["adder"], extra["cap"]))
    need = h["D"]
    for cost, cap in sorted(units):
        need -= cap
        if need <= 0:
            return cost
    return max(cost for cost, _ in units)


def plan_battery(buses, forecasts, level0):
    """Each battery's plan for one day, from the forecasts made the day before.

    A Markov decision process solved exactly by dynamic programming (backward induction):
    state = (hour, charge level 0..4), actions = charge / hold / discharge one level,
    reward = the forecast marginal cost of the power it displaces (discharging) or buys
    (charging), minus wear. Charging draws mw from the grid; discharging delivers mw * 0.9
    (the round-trip loss). It must end the day at the level it started.
    Returns {battery: [(MW drawn, MW delivered) per hour]} and the end levels."""
    marg_cost = [marginal_cost(buses, f) for f in forecasts]
    plans, ends = {}, {}
    for b, _, kind, _, _, extra in buses:
        if kind != "battery":
            continue
        mw, start_level = extra["mw"], level0[b]
        value = [0.0 if level == start_level else -math.inf for level in range(LEVELS + 1)]
        policy = []
        for h in range(23, -1, -1):
            value_h, best_act = [-math.inf] * (LEVELS + 1), [0] * (LEVELS + 1)
            for level in range(LEVELS + 1):
                for a in (-1, 0, 1):
                    if 0 <= level + a <= LEVELS and value[level + a] > -math.inf:
                        reward = (-mw * marg_cost[h] if a > 0 else mw * ETA * ETA * marg_cost[h] if a < 0 else 0.0) - WEAR * mw * abs(a)
                        if reward + value[level + a] > value_h[level]:
                            value_h[level], best_act[level] = reward + value[level + a], a
            value = value_h
            policy.append(best_act)
        policy.reverse()
        level, plan = start_level, []
        for h in range(24):
            a = policy[h][level]
            plan.append((float(mw) if a > 0 else 0.0, mw * ETA * ETA if a < 0 else 0.0))
            level += a
        plans[b], ends[b] = plan, level
    return plans, ends
