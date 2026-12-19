"""Grid physics and the search operator (hill climbing).

Each hour: faults force lines open; the operator flips breakers (and redispatches if a line
is still overloaded); protection trips any line above 110% of its limit for 4 hours; areas
cut off from PJM go dark. An hour's cost = line costs + losses + wheeling charges
+ $3,000/MWh of overload + $5,000/MWh of unserved demand.
"""
import numpy as np

OVERLOAD = 3000.0        # $/MWh above a line's limit
VOLL = 5000.0            # $/MWh of demand left unserved
TRIP_AT = 1.10           # protection trips a line above 110% of its limit
REPAIR_H = 4             # hours a tripped line stays out
SWITCH_COST = 20.0       # $ per breaker operation
MAX_OPEN = 10            # the operator never opens more than 10 lines itself
MAX_MOVES = 3            # breaker moves per hour
HEADROOM = 0.97
FAULTS_PER_DAY = 0.5     # about one line fault every two days
FAULT_HOURS = (4, 24)
LOSS_K = 6.1e-4          # losses (MW) = LOSS_K * reactance * flow^2: about 2% of demand on this network
LOSS_PRICE = 40.0        # $/MWh of energy lost as heat
WHEEL = 8.0              # $/MWh for power passing through a neighbouring market (using its wires)


class Physics:
    def __init__(self, n, i, j, x, cap, cost, slack, kinds, markets=()):
        self.n, self.i, self.j, self.x = n, np.asarray(i), np.asarray(j), np.asarray(x, float)
        self.cap, self.line_cost, self.slack = np.asarray(cap, float), np.asarray(cost, float), slack
        self.switchable = np.array([line for line, kind in enumerate(kinds) if kind in ("line", "tie")])   # lines the operator can switch
        self.faultable = np.array([line for line, kind in enumerate(kinds) if kind == "line"])            # lines faults can hit
        # each market's ties, signed so that a positive value is power leaving the market node
        self.market_ties = [(np.array([line for line in range(len(kinds)) if mkt in (self.i[line], self.j[line])]),
                    np.array([1.0 if self.i[line] == mkt else -1.0 for line in range(len(kinds)) if mkt in (self.i[line], self.j[line])]))
                   for mkt in markets]
        self._topology_cache = {}                                  # breaker layout -> (connected buses, live lines, X)

    def active(self, closed):
        """Buses still connected to the slack bus over closed lines."""
        adj = [[] for _ in range(self.n)]
        for line in np.flatnonzero(closed):
            adj[self.i[line]].append(self.j[line])
            adj[self.j[line]].append(self.i[line])
        seen = np.zeros(self.n, bool)
        seen[self.slack] = True
        stack = [self.slack]
        while stack:
            for nb in adj[stack.pop()]:
                if not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        return seen

    def topology(self, closed):
        """The connected part, its live lines and the inverted network matrix for one breaker layout.
        The same layouts come up again and again (hour after hour), so each is worked out once and remembered."""
        key = closed.tobytes()
        hit = self._topology_cache.get(key)
        if hit is not None:
            return hit
        energized = self.active(closed)
        live = closed & energized[self.i] & energized[self.j]
        keep = np.flatnonzero(energized & (np.arange(self.n) != self.slack))
        X = np.zeros((self.n, self.n))
        if len(keep):
            B = np.zeros((self.n, self.n))
            y = np.where(live, 1.0 / self.x, 0.0)
            np.add.at(B, (self.i, self.i), y); np.add.at(B, (self.j, self.j), y)
            np.add.at(B, (self.i, self.j), -y); np.add.at(B, (self.j, self.i), -y)
            X[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
        if len(self._topology_cache) > 20000:
            self._topology_cache.clear()
        self._topology_cache[key] = (energized, live, X)
        return energized, live, X

    def solve(self, gen_mw, load_mw, closed):
        """DC power flow on the part connected to the slack bus; the rest is dark.
        G, Lb: generation and demand per bus. Returns a dict with flows, angles, X, served flags, unserved MW."""
        energized, live, X = self.topology(closed)
        P = np.where(energized, gen_mw - load_mw, 0.0)
        P[self.slack] -= P.sum()                         # the PJM connection balances the island it belongs to
        angles = X @ P
        flow = np.where(live, (angles[self.i] - angles[self.j]) / self.x, 0.0)
        return dict(f=flow, th=angles, X=X, act=energized, live=live, unserved=float(load_mw[~energized].sum()), lost_gen=float(gen_mw[~energized].sum()))

    def over(self, flow):
        return float(np.maximum(0.0, np.abs(flow) - self.cap).sum())

    def losses(self, flows):
        """MW lost as heat in the wires (F: flows, one column per candidate)."""
        x = self.x if flows.ndim == 1 else self.x[:, None]
        return LOSS_K * (x * flows * flows).sum(0)

    def through(self, flows):
        """MW passing through the market nodes: in on one tie and straight out on another."""
        total = 0.0
        for ties, signs in self.market_ties:
            out = flows[ties] * (signs if flows.ndim == 1 else signs[:, None])
            total = total + (np.abs(out).sum(0) - np.abs(out.sum(0))) / 2
        return total

    def flow_cost(self, flows):
        """Line costs + losses + wheeling through the markets, for one flow vector or a column per candidate."""
        cost = self.line_cost if flows.ndim == 1 else self.line_cost[:, None]
        return (np.abs(flows) * cost).sum(0) + LOSS_PRICE * self.losses(flows) + WHEEL * self.through(flows)

    def cost(self, sol):
        return float(self.flow_cost(sol["f"])) + OVERLOAD * self.over(sol["f"]) + VOLL * sol["unserved"]

    def cascade(self, gen_mw, load_mw, closed):
        """Protection: trip every line above 110% of its limit, re-solve, repeat. Returns (closed, tripped, solution)."""
        closed = closed.copy()
        tripped = []
        for _ in range(12):
            sol = self.solve(gen_mw, load_mw, closed)
            bad = np.flatnonzero(sol["live"] & (np.abs(sol["f"]) > TRIP_AT * self.cap))
            if not len(bad):
                return closed, tripped, sol
            closed[bad] = False
            tripped += [int(line) for line in bad]
        return closed, tripped, self.solve(gen_mw, load_mw, closed)

    def sensitivities(self, sol):
        """Phi[m, k]: flow change on line m per MW pushed from line k's 'from' bus to its 'to' bus."""
        X = sol["X"]
        C = X[:, self.i] - X[:, self.j]                   # n x L
        return (C[self.i, :] - C[self.j, :]) / self.x[:, None]

    def bridges(self, sol):
        X = sol["X"]
        q = X[self.i, self.i] + X[self.j, self.j] - 2 * X[self.i, self.j]
        return np.abs(self.x - q) < 1e-7 * self.x


def fault_schedule(days, n_switchable, fault_lines, seed):   # fault_lines: Physics.faultable
    """{(date, hour): [line, ...] forced open by a fault}. The same for every operator."""
    rng = np.random.default_rng(seed)
    out = {}
    p_fault = FAULTS_PER_DAY / 24
    order = [(d, h) for d in days for h in range(24)]
    for i, (d, h) in enumerate(order):
        if rng.random() < p_fault:
            line = int(fault_lines[rng.integers(len(fault_lines))])
            for hr_i in range(i, min(len(order), i + int(rng.integers(FAULT_HOURS[0], FAULT_HOURS[1] + 1)))):
                out.setdefault(order[hr_i], []).append(line)
    return out


def search_hour(physics, gen_mw, load_mw, closed, locked, names_fn):
    """The search operator's breaker moves for one hour (steepest-ascent hill climbing: take the single
    breaker flip that lowers the cost most, repeat up to MAX_MOVES times, stop when no flip helps).
    Every candidate flip is scored at once with line sensitivities; the best few are checked with a full
    re-solve including protection (so a move that would trip lines and darken homes is never chosen).
    Returns the new closed array and the moves with their reasons."""
    sol = physics.solve(gen_mw, load_mw, closed)
    cur_sol = physics.cascade(gen_mw, load_mw, closed)[2]
    cur_cost = physics.cost(cur_sol)
    moves = []
    for _ in range(MAX_MOVES):
        Phi = physics.sensitivities(sol)
        flow, angles, energized = sol["f"], sol["th"], sol["act"]
        is_bridge = physics.bridges(sol)
        n_open = int((~closed[physics.switchable] & ~locked[physics.switchable]).sum())
        switchable, X = physics.switchable, sol["X"]
        candidates, est_cost = [], []

        def score(new_flows):                                             # columns = candidate flows
            return physics.flow_cost(new_flows) + OVERLOAD * np.maximum(0.0, np.abs(new_flows) - physics.cap[:, None]).sum(0)
        # opening a closed line: line-outage sensitivities for every candidate at once
        can_open = switchable[closed[switchable] & ~locked[switchable] & ~is_bridge[switchable] & sol["live"][switchable]] if n_open < MAX_OPEN else switchable[:0]
        if len(can_open):
            new_flows = flow[:, None] + Phi[:, can_open] * (flow[can_open] / (1 - Phi[can_open, can_open]))[None, :]
            new_flows[can_open, np.arange(len(can_open))] = 0.0
            ok = ~np.any((np.abs(new_flows) > HEADROOM * physics.cap[:, None]) & (np.abs(flow) <= HEADROOM * physics.cap)[:, None], axis=0)
            candidates += [int(line) for line in can_open[ok]]
            est_cost += list(score(new_flows[:, ok]))
        # closing an open line between two live buses
        can_close = switchable[~closed[switchable] & ~locked[switchable]]
        both = energized[physics.i[can_close]] & energized[physics.j[can_close]]
        close_ok = can_close[both]
        if len(close_ok):
            q = X[physics.i[close_ok], physics.i[close_ok]] + X[physics.j[close_ok], physics.j[close_ok]] - 2 * X[physics.i[close_ok], physics.j[close_ok]]
            fk = (angles[physics.i[close_ok]] - angles[physics.j[close_ok]]) / (physics.x[close_ok] + q)
            new_flows = flow[:, None] - Phi[:, close_ok] * fk[None, :]
            new_flows[close_ok, np.arange(len(close_ok))] = fk
            candidates += [int(line) for line in close_ok]
            est_cost += list(score(new_flows))
        for line in can_close[~both]:                                          # reconnects a dark area: always check fully
            candidates.append(int(line))
            est_cost.append(-1e12)
        if not candidates:
            break
        best = None
        for pick in np.argsort(est_cost)[:4]:                          # confirm the best few with protection included
            line = candidates[pick]
            trial = closed.copy()
            trial[line] = not trial[line]
            new_sol = physics.cascade(gen_mw, load_mw, trial)[2]
            gain = cur_cost - physics.cost(new_sol) - SWITCH_COST
            if gain > 1 and (best is None or gain > best[0]):
                best = (gain, line, trial, new_sol)
        if best is None:
            break
        gain, line, trial, new_sol = best
        old_over, new_over = physics.over(cur_sol["f"]), physics.over(new_sol["f"])
        if new_sol["unserved"] < cur_sol["unserved"] - 0.5:
            why = f"brings power back to {cur_sol['unserved'] - new_sol['unserved']:.0f} MW of homes"
        elif new_over < old_over - 0.5:
            why = f"relieves an overloaded line ({old_over - new_over:.0f} MW less overload)"
        elif physics.through(new_sol["f"]) < physics.through(cur_sol["f"]) - 0.5:
            why = f"stops {physics.through(cur_sol['f']) - physics.through(new_sol['f']):.0f} MW passing through a neighbouring market"
        else:
            why = "power spreads onto cheaper lines instead"
        moves.append(dict(kind="line", line=int(line), act="close" if trial[line] else "open", why=why))
        closed, cur_cost, cur_sol = trial, physics.cost(new_sol), new_sol
        sol = physics.solve(gen_mw, load_mw, closed)
    return closed, moves


def redispatch(physics, units, load_mw, closed, label_fn, max_iter=30):
    """If a line is still overloaded, shift output between generators: the cheapest relief per MW first.
    units: [{id, bus, out, max, cost}] (changed in place). Returns the redispatch actions."""
    actions = []
    gen_mw = lambda: np.bincount([u["bus"] for u in units], [u["out"] for u in units], minlength=physics.n)
    for _ in range(max_iter):
        sol = physics.solve(gen_mw(), load_mw, closed)
        flow = sol["f"]
        over = np.abs(flow) - physics.cap
        worst = int(np.argmax(np.where(sol["live"], over, -np.inf)))
        if over[worst] <= 0.5:
            break
        X, a, b = sol["X"], physics.i[worst], physics.j[worst]
        sens = (X[a, :] - X[b, :]) / physics.x[worst]                     # flow change on line m per MW injected at each bus
        sign = 1 if flow[worst] > 0 else -1
        best = None
        for up in units:
            if up["max"] - up["out"] < 0.5 or not sol["act"][up["bus"]]:
                continue
            for down in units:
                if down is up or down["out"] < 0.5 or not sol["act"][down["bus"]]:
                    continue
                relief = -sign * (sens[up["bus"]] - sens[down["bus"]])
                if relief < 0.05:
                    continue
                cost_per_mw = max(0.0, up["cost"] - down["cost"]) / relief
                if best is None or cost_per_mw < best[0]:
                    best = (cost_per_mw, up, down, relief)
        if best is None:
            break
        _, up, down, relief = best
        shift_mw = min(over[worst] / relief + 0.1, up["max"] - up["out"], down["out"])
        before, ok_before = physics.over(flow), np.abs(flow) <= physics.cap + 0.5
        for _try in range(4):                  # a shift must lower overload without pushing another line over its limit
            up["out"] += shift_mw; down["out"] -= shift_mw
            new_flow = physics.solve(gen_mw(), load_mw, closed)["f"]
            if physics.over(new_flow) <= before - 0.1 and not np.any(ok_before & (np.abs(new_flow) > physics.cap + 0.5)):
                break
            up["out"] -= shift_mw; down["out"] += shift_mw
            shift_mw /= 2
        else:
            break
        prev = next((x for x in actions if x["up"] == up["id"] and x["dn"] == down["id"]), None)
        if prev:
            prev["mw"] = round(prev["mw"] + shift_mw, 1)
            prev["cost"] = round(prev["mw"] * max(0.0, up["cost"] - down["cost"]))
        else:
            actions.append(dict(kind="redispatch", up=up["id"], dn=down["id"], line=worst, mw=round(shift_mw, 1),
                             cost=round(shift_mw * max(0.0, up["cost"] - down["cost"])), why=f"to relieve {label_fn(worst)}"))
    return actions
