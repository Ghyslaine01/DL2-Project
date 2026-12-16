import copy
import random
import time

import numpy as np
import torch
from minatar import Environment

MIRROR_ACTION = [0, 2, 1]
MIRROR_BALL_DIR = [1, 0, 3, 2]

def obs_tensor(env):

    return torch.as_tensor(env.state(), dtype=torch.float32).permute(2, 0, 1)

def _cpu(net):
    return copy.deepcopy(net).to("cpu").eval()

def _paddle_hit(dir_before, inner):

    return dir_before in (2, 3) and inner.ball_dir in (0, 1) and inner.ball_y == 8

@torch.no_grad()
def rollout_episodes(net, n_episodes=10, first_index=10_000, epsilon=0.05, max_steps=1_000,
                     game="breakout"):

    net = _cpu(net)
    env = Environment(game)
    actions = env.minimal_action_set()
    episodes = []
    for j in range(n_episodes):
        i = first_index + j
        env.seed(10_000 + i)
        env.reset()
        env.last_action = 0
        rng = random.Random(10_000 + i)
        inner = env.env
        ep = {"start_side": "gauche" if inner.ball_x == 0 else "droite",
              "q": [], "qm": [], "a": [], "r": [], "explored": [], "delays": []}
        terminal, t, last_hit = False, 0, None
        while not terminal and t < max_steps:
            s = obs_tensor(env)
            q2 = net(torch.stack([s, s.flip(-1)])).numpy()
            if rng.random() < epsilon:
                a, explored = rng.randrange(len(actions)), True
            else:
                a, explored = int(q2[0].argmax()), False
            dir_before = inner.ball_dir
            r, terminal = env.act(actions[a])
            if _paddle_hit(dir_before, inner):
                last_hit = t
            if r > 0 and last_hit is not None:
                ep["delays"].append(t - last_hit)
            ep["q"].append(q2[0]); ep["qm"].append(q2[1]); ep["a"].append(a)
            ep["r"].append(r); ep["explored"].append(explored)
            t += 1
        ep["truncated"] = not terminal
        episodes.append(ep)
    return episodes

def summarize(episodes, gamma, max_d=15):
    q_sa, g_all, d_all, gaps, m_abs, q_abs, m_agree = [], [], [], [], [], [], []
    delays, scores, lengths, sides = [], [], [], []
    mirror_idx = np.array(MIRROR_ACTION)
    for ep in episodes:
        T = len(ep["r"])
        scores.append(float(np.sum(ep["r"]))); lengths.append(T)
        sides.append(ep["start_side"]); delays += ep["delays"]
        if T == 0:
            continue
        q, qm = np.array(ep["q"]), np.array(ep["qm"])
        a, r = np.array(ep["a"]), np.array(ep["r"], dtype=float)
        g, nxt = np.zeros(T), np.full(T, np.inf)
        acc, last = 0.0, np.inf
        for t in range(T - 1, -1, -1):
            acc = r[t] + gamma * acc
            g[t] = acc
            if r[t] > 0:
                last = t
            nxt[t] = last - t + 1
        keep = np.ones(T, dtype=bool)
        if ep["truncated"]:
            keep[max(0, T - 300):] = False
        q_sa.append(q[np.arange(T), a][keep]); g_all.append(g[keep]); d_all.append(nxt[keep])
        top2 = np.sort(q, axis=1)[:, -2:]
        gaps.append(top2[:, 1] - top2[:, 0])
        m_abs.append(np.abs(q - qm[:, mirror_idx]).mean(1))
        q_abs.append(np.abs(q).mean(1))
        m_agree.append(mirror_idx[q.argmax(1)] == qm.argmax(1))

    def cat(xs):
        return np.concatenate(xs) if xs else np.array([])

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    q_sa, g_all, d_all = cat(q_sa), cat(g_all), cat(d_all)
    err = q_sa - g_all
    scores, sides = np.array(scores), np.array(sides)
    ok_corr = len(q_sa) > 2 and q_sa.std() > 0 and g_all.std() > 0
    s = {"score": m(scores), "score_std": float(scores.std()) if len(scores) else float("nan"),
         "ep_len": m(lengths), "q_mean": m(q_sa), "g_mean": m(g_all),
         "bias": m(err), "mae": m(np.abs(err)),
         "corr": float(np.corrcoef(q_sa, g_all)[0, 1]) if ok_corr else float("nan"),
         "action_gap": m(cat(gaps)), "mirror_abs": m(cat(m_abs)),
         "mirror_rel": m(cat(m_abs)) / max(m(cat(q_abs)), 1e-6),
         "mirror_agree": m(cat(m_agree)),
         "score_left": m(scores[sides == "gauche"]), "score_right": m(scores[sides == "droite"]),
         "delay_mean": m(delays)}
    for k in range(1, max_d + 1):
        s[f"bias_d{k}"] = m(err[d_all == k])
    s["bias_dinf"] = m(err[np.isinf(d_all)])
    arrays = {"Qsa": q_sa, "G": g_all, "D": d_all, "delays": np.array(delays),
              "scores": scores, "sides": sides, "action_gaps": cat(gaps)}
    return {"summary": s, "arrays": arrays}

def quick_eval(net, gamma=0.99, n_episodes=10):
    return summarize(rollout_episodes(net, n_episodes=n_episodes), gamma)["summary"]

def mirror_inner(inner):

    m = copy.deepcopy(inner)
    m.ball_x, m.last_x, m.pos = 9 - inner.ball_x, 9 - inner.last_x, 9 - inner.pos
    m.ball_dir = MIRROR_BALL_DIR[inner.ball_dir]
    m.brick_map = inner.brick_map[:, ::-1].copy()
    return m

def test_mirror_equivariance(n_steps=20_000, seed=0):

    env = Environment("breakout")
    env.seed(seed)
    env.reset()
    actions = env.minimal_action_set()
    rng = random.Random(seed)
    failures = 0
    for _ in range(n_steps):
        e = env.env
        a = rng.randrange(len(actions))
        m = mirror_inner(e)
        assert np.array_equal(m.state(), e.state()[:, ::-1, :]), "observation miroir incohérente"
        e1, m1 = copy.deepcopy(e), copy.deepcopy(m)
        r1, d1 = e1.act(actions[a])
        r2, d2 = m1.act(actions[MIRROR_ACTION[a]])
        failures += not (r1 == r2 and d1 == d2 and np.array_equal(m1.state(), e1.state()[:, ::-1, :]))
        _, done = env.act(actions[a])
        if done:
            env.reset()
    return n_steps, failures
