"""Deep Q-learning operator for breaker switching (PyTorch).

  state   = each line's loading, whether it is open or out of service, plus hour and demand
  actions = flip one line's breakers, or stop for this hour (up to 3 moves an hour)
  reward  = how much the move lowers the hour's cost (see grid_physics.py)

A neural network (128 -> 128) estimates each action's value. It first learns from the search
operator's moves (DQfD), then from its own practice on 2019-2022. act_hybrid is the hybrid
operator: it tries the network's top 5 moves in the grid model and makes the best one.
"""
import copy

import numpy as np
import torch
from torch import nn

import grid_physics

MAX_STEPS = grid_physics.MAX_MOVES
GAMMA = 0.9
SCALE = 1 / 1000.0
SHAPE = 300.0
MARGIN = 0.8
EPISODE_DAYS = 3
HIDDEN = 128


class SwitchEnv:
    """The hour-by-hour breaker problem, with faults, protection and islands."""

    def __init__(self, physics):
        self.physics = physics
        self.switchable = physics.switchable
        self.n_act = len(self.switchable) + 1
        self.n_in = 3 * len(self.switchable) + 5
        self.reset()

    def reset(self, closed=None):
        self.closed = np.ones(len(self.physics.cap), bool) if closed is None else closed.copy()
        self.repair = np.zeros(len(self.physics.cap), int)
        self.prev_locked = np.zeros(len(self.physics.cap), bool)

    def set_hour(self, gen_mw, load_mw, hour, demand, faults):
        """faults: lines forced open by a fault this hour. Lines just repaired come back closed."""
        locked = faults | (self.repair > 0)
        self.closed = (self.closed | (self.prev_locked & ~locked)) & ~locked
        self.gen_mw, self.load_mw, self.hour, self.demand, self.locked, self.steps = gen_mw, load_mw, hour, demand, locked, 0
        self.prev_locked = locked
        self._evaluate()

    def _evaluate(self):
        self.sol = self.physics.solve(self.gen_mw, self.load_mw, self.closed)
        _, tripped, tripped_sol = self.physics.cascade(self.gen_mw, self.load_mw, self.closed)
        self.cur = self.physics.cost(tripped_sol)
        self.trouble = bool(tripped) or tripped_sol["unserved"] > 0.5      # the model expects trips or dark homes this hour

    def end_hour(self, gen_mw=None):
        """Protection at the end of the hour: lines above 110% trip and stay out for 4 hours."""
        closed, tripped, sol = self.physics.cascade(self.gen_mw if gen_mw is None else gen_mw, self.load_mw, self.closed)
        self.repair = np.maximum(0, self.repair - 1)
        self.repair[tripped] = grid_physics.REPAIR_H
        self.closed = closed
        return tripped, sol

    def features(self):
        switchable, f = self.switchable, self.sol["f"]
        n_open = int((~self.closed[switchable] & ~self.locked[switchable]).sum())
        return np.concatenate([np.minimum(2.0, np.abs(f[switchable]) / self.physics.cap[switchable]), (~self.closed[switchable]).astype(float),
                               self.locked[switchable].astype(float),
                               [np.sin(2 * np.pi * self.hour / 24), np.cos(2 * np.pi * self.hour / 24),
                                self.demand / 650, n_open / grid_physics.MAX_OPEN, self.sol["unserved"] / 100]]).astype(np.float32)

    def mask(self):
        switchable = self.switchable
        n_open = int((~self.closed[switchable] & ~self.locked[switchable]).sum())
        is_bridge = self.physics.bridges(self.sol)[switchable]
        can_open = self.closed[switchable] & ~is_bridge & self.sol["live"][switchable] & (n_open < grid_physics.MAX_OPEN)
        can_close = ~self.closed[switchable] & ~self.locked[switchable]
        return np.append(can_open | can_close, True)

    def step(self, a):
        self.steps += 1
        if a == self.n_act - 1:
            return 0.0, True
        k = int(self.switchable[a])
        before = self.cur
        self.closed = self.closed.copy()
        self.closed[k] = not self.closed[k]
        self._evaluate()
        return (before - self.cur - grid_physics.SWITCH_COST - SHAPE) * SCALE, self.steps >= MAX_STEPS


def make_net(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out))


def greedy(net, obs, mask):
    with torch.no_grad():
        q = net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
    q = np.where(mask, q, -np.inf)
    return int(np.argmax(q)), q


def dqfd_loss(net, target, s, a, r, s2, allowed, allowed_next, d, demo, n_act):
    """The Q-learning update as a loss: Double DQN target, Huber error, plus the margin on demonstrated moves."""
    with torch.no_grad():
        best = net(s2).masked_fill(~allowed_next, -1e9).argmax(1, keepdim=True)
        y = r + GAMMA * target(s2).gather(1, best).squeeze(1) * (~d).float()
    qall = net(s)
    q = qall.gather(1, a.unsqueeze(1)).squeeze(1)
    loss = nn.functional.smooth_l1_loss(q, y)
    if demo.any():
        marg = (qall + MARGIN * (1 - nn.functional.one_hot(a, n_act).float())).masked_fill(~allowed, -1e9).max(1).values - q
        loss = loss + (marg * demo.float()).sum() / demo.float().sum()
    return loss


def act_record(net, env):
    """Greedy moves for the hour already set in env. Returns the moves (with top Q-values) and the experience."""
    moves, rows, done = [], [], False
    while not done:
        obs, allowed = env.features(), env.mask()
        a, q = greedy(net, obs, allowed)
        top = [int(i) for i in np.argsort(-q)[:5] if np.isfinite(q[i])]
        r, done = env.step(a)
        rows.append((obs, a, r, env.features(), allowed, env.mask(), done))
        real = r / SCALE + (SHAPE if a != env.n_act - 1 else 0.0)
        moves.append(dict(a=a, r=round(real), top=[(i, round(float(q[i]), 2)) for i in top]))
    return moves, rows


class Learner:
    """Replay memory (its own experience, plus the search's demonstrations) and DQfD updates."""

    def __init__(self, net, n_act, demos, lr, cap=60000, seed=471):
        self.net, self.n_act = net, n_act
        self.target = copy.deepcopy(net)
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.rng = np.random.default_rng(seed)
        self.own, self.cap = [], cap
        self.demos = list(demos)
        self.steps = 0

    def observe(self, rows):
        self.own.extend(rows)
        if len(self.own) > self.cap:
            del self.own[:len(self.own) - self.cap]

    def learn(self, steps, own=48, demo=16):
        if len(self.own) < own:
            own = 0
        for _ in range(steps):
            batch = [self.own[i] for i in self.rng.integers(len(self.own), size=own)] if own else []
            batch += [self.demos[i] for i in self.rng.integers(len(self.demos), size=demo)]
            col = lambda j, dt: torch.from_numpy(np.array([row[j] for row in batch], dtype=dt))
            s, a, r, s2, allowed, allowed_next, d = (col(0, np.float32), col(1, np.int64), col(2, np.float32), col(3, np.float32),
                                     col(4, bool), col(5, bool), col(6, bool))
            is_demo = torch.from_numpy(np.array([False] * own + [True] * demo))
            loss = dqfd_loss(self.net, self.target, s, a, r, s2, allowed, allowed_next, d, is_demo, self.n_act)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.opt.step()
            self.steps += 1
            if self.steps % 1000 == 0:
                self.target.load_state_dict(self.net.state_dict())


def train(env, day_hours, train_days, evaluate, demos, episodes=1000, seed=471, log=print):
    """day_hours(day) -> 24 hour inputs (G, Lb, hour, demand, faults). Returns the network and its learning curve."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = make_net(env.n_in, env.n_act)
    learner = Learner(net, env.n_act, demos, lr=5e-4, seed=seed)
    curve = [dict(day=0, **evaluate(net))]
    log(f"  before training: {curve[-1]}")
    learner.learn(4000, own=0, demo=64)                                    # 1. study the demonstrations
    curve.append(dict(day=0, stage="studied", **evaluate(net)))
    log(f"  after studying {len(demos):,} demonstrated moves: {curve[-1]}")
    days_sorted = sorted(train_days)
    steps = 0
    rank = lambda c: (c["unserved"] * 5000 + c["over"] * 3000 + c["edge"])    # the goal's own order: homes first
    best = (rank(curve[-1]), copy.deepcopy(net.state_dict()), 0)
    for episode in range(episodes):                                       # 2. practise, three days in a row
        epsilon = max(0.02, 0.2 - 0.18 * episode / (0.6 * episodes))
        env.reset()
        start = int(rng.integers(len(days_sorted) - EPISODE_DAYS))
        for day in days_sorted[start:start + EPISODE_DAYS]:
            for hour_inputs in day_hours(day):
                env.set_hour(*hour_inputs)
                done = False
                while not done:
                    obs, allowed = env.features(), env.mask()
                    a = int(rng.choice(np.flatnonzero(allowed))) if rng.random() < epsilon else greedy(net, obs, allowed)[0]
                    r, done = env.step(a)
                    learner.observe([(obs, a, r, env.features(), allowed, env.mask(), done)])
                    steps += 1
                    if steps % 2 == 0 and len(learner.own) >= 1000:
                        learner.learn(1)
                env.end_hour()
        if (episode + 1) % 100 == 0:
            curve.append(dict(day=(episode + 1) * EPISODE_DAYS, eps=round(epsilon, 3), **evaluate(net)))
            log(f"  after {(episode + 1) * EPISODE_DAYS} practice days: {curve[-1]}")
            if rank(curve[-1]) < best[0]:
                best = (rank(curve[-1]), copy.deepcopy(net.state_dict()), curve[-1]["day"])
    net.load_state_dict(best[1])                  # keep the best checkpoint on the held-out days, not the last one
    curve.append(dict(best_day=best[2]))
    log(f"  kept the network from {best[2]} practice days (best on the held-out days)")
    return net, curve


TOP_K = 5                 # the hybrid tests the network's 5 best moves in the grid model
EMERGENCY_K = 15         # ... and its 15 best when the model expects trips or dark homes


def act_hybrid(net, env, k=TOP_K):
    """Deep Q-learning with model-based lookahead, for the hour already set in env.

    Each step: the network scores every allowed move (Q-values, no physics); its top k moves are then
    each tried in the grid model, protection trips included, and the one that really lowers the hour's
    cost the most is made. If none beats doing nothing (by more than the switching cost), it stops.
    In trouble (the model expects lines to trip or homes to go dark) it checks its 15 best moves,
    not just the top k: an emergency is worth the extra checking.
    Returns the moves made, each with the candidates it checked."""
    moves = []
    while env.steps < MAX_STEPS:
        obs, allowed = env.features(), env.mask()
        _, q = greedy(net, obs, allowed)
        top = [int(i) for i in np.argsort(-q) if np.isfinite(q[i]) and i != env.n_act - 1][:EMERGENCY_K if env.trouble else k]
        base_closed, base_sol, base_cur, base_trouble = env.closed, env.sol, env.cur, env.trouble
        checked = []
        for a in top:                                            # the lookahead: try each candidate in the model
            line = int(env.switchable[a])
            trial = base_closed.copy()
            trial[line] = not trial[line]
            env.closed = trial
            env._evaluate()
            checked.append((a, round(float(q[a]), 2), round(base_cur - env.cur - grid_physics.SWITCH_COST)))
            env.closed, env.sol, env.cur, env.trouble = base_closed, base_sol, base_cur, base_trouble
        best = max(checked, key=lambda cand: cand[2], default=None)
        if best is None or best[2] <= 1:
            moves.append(dict(a=env.n_act - 1, checked=checked, stop_q=round(float(q[env.n_act - 1]), 2)))
            break
        env.step(best[0])
        moves.append(dict(a=best[0], r=best[2], checked=checked))
    return moves
