"""Script d'évaluation officiel — NE PAS MODIFIER.

Utilisation :
    python evaluate.py --weights chemin/vers/weights.pt [--episodes 100]

Le fichier donné avec --weights doit contenir le state_dict PyTorch du réseau ci-dessous,
sauvegardé avec
    torch.save(model.state_dict(), "weights.pt")

Le protocole est fixé pour que les résultats soient comparables entre groupes :
politique epsilon-greedy avec epsilon = 0.05, seeds de l'environnement 10000 ... 10000 + episodes - 1.
"""
import argparse
import random

import numpy as np
import torch
from torch import nn
from minatar import Environment


class QNetwork(nn.Module):
    """Copie de référence du réseau du projet (doit rester identique à celui utilisé pour l'entraînement)."""

    def __init__(self, in_channels: int, n_actions: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        self.fc = nn.Linear(16 * 8 * 8, 128)
        self.out = nn.Linear(128, n_actions)

    def forward(self, x):
        h = torch.relu(self.conv(x))
        h = torch.relu(self.fc(h.flatten(1)))
        return self.out(h)


def load_network(weights_path: str) -> QNetwork:
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    net = QNetwork(state_dict["conv.weight"].shape[1], state_dict["out.weight"].shape[0])
    net.load_state_dict(state_dict)
    return net.eval()


def play_episode(net: QNetwork, env: Environment, actions: list, i: int,
                 epsilon: float, max_episode_steps: int) -> float:
    """Joue l'épisode d'évaluation numéro i. Toutes les sources d'aléa sont réinitialisées à partir
    de i : le résultat ne dépend pas des épisodes précédents."""
    env.seed(10_000 + i)
    env.reset()
    env.last_action = 0  # MinAtar conserve la sticky action après reset()
    rng = random.Random(10_000 + i)
    score, terminal, t = 0.0, False, 0
    while not terminal and t < max_episode_steps:
        if rng.random() < epsilon:
            a = rng.randrange(len(actions))
        else:
            state = torch.as_tensor(env.state(), dtype=torch.float32).permute(2, 0, 1)
            with torch.no_grad():
                a = int(net(state.unsqueeze(0)).argmax(dim=1).item())
        reward, terminal = env.act(actions[a])
        score += reward
        t += 1
    return score


def evaluate(weights_path: str, game: str = "breakout", episodes: int = 100,
             epsilon: float = 0.05, max_episode_steps: int = 10_000) -> dict:
    """Les épisodes sont limités à max_episode_steps pas : quand toutes les briques sont cassées,
    un nouveau mur apparaît et la partie continue, donc un très bon agent pourrait jouer sans fin."""
    torch.set_num_threads(1)
    net = load_network(weights_path)
    env = Environment(game)
    actions = env.minimal_action_set()
    scores = [play_episode(net, env, actions, i, epsilon, max_episode_steps) for i in range(episodes)]
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "scores": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation officielle d'un Q-network entraîné.")
    parser.add_argument("--weights", required=True, help="Chemin du state_dict (.pt) à évaluer.")
    parser.add_argument("--game", default="breakout")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    res = evaluate(args.weights, game=args.game, episodes=args.episodes)
    print(f"{args.weights} : score = {res['mean']:.2f} ± {res['std']:.2f} sur {args.episodes} épisodes")
