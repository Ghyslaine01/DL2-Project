import argparse, os, random, time
from collections import deque
import numpy as np
import torch
from agent import DQNAgent
from replay_buffer import ReplayBuffer, NStepAccumulator
from run_logger import RunLogger, cpu_state_dict
def get_state(env) -> np.ndarray:

    return np.ascontiguousarray(env.state().transpose(2, 0, 1), dtype=np.uint8)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Entraîne un DQN sur MinAtar Breakout.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=300_000,
                   help="Pas d'environnement par run. Ce budget est FIXÉ par les règles du projet.")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--learning_starts", type=int, default=5_000,
                   help="Nombre de pas avant la première mise à jour du réseau.")
    p.add_argument("--target_update", type=int, default=1_000,
                   help="Période (en pas) de copie du réseau courant dans le réseau cible.")
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.1)
    p.add_argument("--eps_decay", type=int, default=100_000,
                   help="Nombre de pas de la décroissance linéaire de eps_start à eps_end.")
    p.add_argument("--save_path", default="weights.pt")
    g = p.add_argument_group("leviers")
    g.add_argument("--double", action="store_true", help="B1 : Double DQN.")
    g.add_argument("--n_step", type=int, default=1, help="B4 : retours à n pas (1 = baseline).")
    g.add_argument("--mirror", action="store_true", help="Augmentation par symétrie gauche-droite.")
    g = p.add_argument_group("exécution et journalisation")
    g.add_argument("--device", default="cpu", help="cpu, cuda ou auto.")
    g.add_argument("--log_dir", default=None, help="Dossier des journaux (aucun si absent).")
    g.add_argument("--log_every", type=int, default=1_000)
    g.add_argument("--eval_every", type=int, default=10_000)
    g.add_argument("--eval_episodes", type=int, default=10)
    g.add_argument("--ckpt_steps", default="100000,200000")
    g.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)

def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)

def main(args):
    from minatar import Environment
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    env = Environment("breakout")
    env.seed(args.seed)
    actions = env.minimal_action_set()
    in_channels = env.state_shape()[2]
    agent = DQNAgent(in_channels, len(actions), lr=args.lr, gamma=args.gamma, double=args.double,
                     n_step=args.n_step, mirror=args.mirror, device=device, aug_seed=args.seed + 12345)
    buffer = ReplayBuffer(args.buffer_size, (in_channels, 10, 10))
    nstep = NStepAccumulator(args.n_step, args.gamma)
    logger = RunLogger(args.log_dir, args) if args.log_dir else None
    ckpt_steps = {int(x) for x in str(args.ckpt_steps).split(",") if x.strip()} if logger else set()
    probe_rng = np.random.default_rng(args.seed + 999)
    probe = None

    env.reset()
    s = get_state(env)
    episode_return, episode_len, returns, t0 = 0.0, 0, deque(maxlen=100), time.time()
    recent_explore = deque(maxlen=3)
    for step in range(1, args.total_steps + 1):
        frac = min(1.0, step / args.eps_decay)
        epsilon = args.eps_start + frac * (args.eps_end - args.eps_start)
        a, explored = agent.act_info(torch.as_tensor(s, dtype=torch.float32), epsilon)
        r, done = env.act(actions[a])
        s_next = get_state(env)
        for transition in nstep.push(s, a, r, s_next, done):
            buffer.add(*transition)
        s = s_next
        episode_return += r
        episode_len += 1
        recent_explore.append(explored)

        if step > args.learning_starts:
            log_now = logger is not None and step % args.log_every == 0
            loss = agent.update(buffer.sample(args.batch_size), log=log_now)
            if log_now:
                logger.add("train", step=step, loss=loss, epsilon=epsilon, **agent.last_stats)

        if step > args.learning_starts and step % args.target_update == 0:
            if logger is not None and step > args.learning_starts:
                if probe is None:
                    idx = probe_rng.integers(0, len(buffer), size=512)
                    probe = torch.as_tensor(buffer.s[idx], dtype=torch.float32, device=agent.device)
                logger.add("target", step=step, **agent.target_shift(probe))
            agent.update_target()

        if done:
            returns.append(episode_return)
            if logger is not None:
                logger.add("episodes", step=step, ret=episode_return, length=episode_len,
                           explore_death=float(any(recent_explore)), epsilon=epsilon)
            env.reset()
            s, episode_return, episode_len = get_state(env), 0.0, 0
            recent_explore.clear()

        if logger is not None and step % args.eval_every == 0:
            from diagnostics import quick_eval
            logger.add("evals", step=step, **quick_eval(agent.q, gamma=args.gamma,
                                                        n_episodes=args.eval_episodes))
            logger.flush()
        if step in ckpt_steps:
            torch.save(cpu_state_dict(agent.q), os.path.join(args.log_dir, f"ckpt_{step}.pt"))
        if step % 10_000 == 0 and not args.quiet:
            mean_ret = np.mean(returns) if returns else float("nan")
            print(f"pas {step:>7} | retour moyen (100 derniers épisodes) {mean_ret:6.2f} "
                  f"| epsilon {epsilon:.2f} | {step / (time.time() - t0):.0f} pas/s", flush=True)

    torch.save(cpu_state_dict(agent.q), args.save_path)
    elapsed = time.time() - t0
    if logger is not None:
        logger.close(minutes=elapsed / 60, steps_per_s=args.total_steps / elapsed, device=str(device))
    if not args.quiet:
        print(f"Poids sauvegardés dans {args.save_path}. "
              f"Évaluation : python evaluate.py --weights {args.save_path}")
