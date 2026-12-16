import copy
import random
import torch
from torch import nn
from network import QNetwork
MIRROR_ACTION = [0, 2, 1]

class DQNAgent:
    def __init__(self, in_channels: int, n_actions: int, lr: float, gamma: float,
                 double: bool = False, n_step: int = 1, mirror: bool = False,
                 device="cpu", aug_seed: int = 0):
        self.n_actions, self.gamma = n_actions, gamma
        self.double, self.n_step, self.mirror = double, n_step, mirror
        self.device = torch.device(device)
        self.q = QNetwork(in_channels, n_actions).to(self.device)
        self.target = copy.deepcopy(self.q)
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        if n_step != 1:
            raise ValueError("N-step non intégré")
        if mirror:
            raise ValueError("Miroir non intégré")
        self.last_stats = {}

    def act(self, state: torch.Tensor, epsilon: float) -> int:

        return self.act_info(state, epsilon)[0]

    def act_info(self, state: torch.Tensor, epsilon: float):

        if random.random() < epsilon:
            return random.randrange(self.n_actions), True
        with torch.no_grad():
            return int(self.q(state.unsqueeze(0).to(self.device)).argmax(dim=1).item()), False

    @torch.no_grad()
    def compute_target(self, r, s_next, done) -> torch.Tensor:

        q_next_target = self.target(s_next)
        if self.double:
            a_star = self.q(s_next).argmax(dim=1, keepdim=True)
            next_q = q_next_target.gather(1, a_star).squeeze(1)
        else:
            next_q = q_next_target.max(dim=1).values
        return r + self.gamma * next_q * (~done).float()

    def update(self, batch, log: bool = False) -> float:

        s, a, r, s_next, done = (x.to(self.device, non_blocking=True) for x in batch)
        y = self.compute_target(r, s_next, done)
        q_all = self.q(s)
        q_sa = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(q_sa, y)
        self.optimizer.zero_grad()
        loss.backward()
        if log:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.q.parameters(), float("inf"))
        self.optimizer.step()
        if log:
            self.last_stats = self._batch_stats(q_all.detach(), q_sa.detach(), y, s_next, done, grad_norm)
        return loss.item()

    @torch.no_grad()
    def _batch_stats(self, q_all, q_sa, y, s_next, done, grad_norm):
        top2 = q_all.topk(2, dim=1).values
        qt = self.target(s_next)
        a_online = self.q(s_next).argmax(dim=1, keepdim=True)
        gap = (qt.max(dim=1).values - qt.gather(1, a_online).squeeze(1))[~done]
        return {"q_mean": q_sa.mean().item(), "y_mean": y.mean().item(), "y_std": y.std().item(),
                "td_abs": (y - q_sa).abs().mean().item(),
                "action_gap": (top2[:, 0] - top2[:, 1]).mean().item(),

                "max_vs_double_gap": gap.mean().item() if gap.numel() else 0.0,
                "grad_norm": float(grad_norm)}

    @torch.no_grad()
    def target_shift(self, probe: torch.Tensor) -> dict:

        q_on, q_tg = self.q(probe), self.target(probe)
        diff = (q_on - q_tg).abs().mean()
        return {"abs_shift": diff.item(),
                "rel_shift": (diff / q_tg.abs().mean().clamp_min(1e-6)).item(),
                "policy_change": (q_on.argmax(1) != q_tg.argmax(1)).float().mean().item()}

    def update_target(self):

        self.target.load_state_dict(self.q.state_dict())
