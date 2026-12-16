from collections import deque
import numpy as np
import torch
class ReplayBuffer:

    def __init__(self, capacity: int, state_shape: tuple):
        self.capacity = capacity
        self.s = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.s2 = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.bool_)
        self.idx, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, s, a, r, s_next, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s_next, done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (torch.as_tensor(self.s[idx], dtype=torch.float32),
                torch.as_tensor(self.a[idx]),
                torch.as_tensor(self.r[idx]),
                torch.as_tensor(self.s2[idx], dtype=torch.float32),
                torch.as_tensor(self.done[idx]))

class NStepAccumulator:

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma = n, gamma
        self.window = deque()

    def push(self, s, a, r, s_next, done) -> list:
        self.window.append((s, a, r, s_next, done))
        out = []
        if len(self.window) == self.n:
            out.append(self._emit())
        if done:
            while self.window:
                out.append(self._emit())
        return out

    def _emit(self):
        ret = sum((self.gamma ** k) * tr[2] for k, tr in enumerate(self.window))
        s, a = self.window[0][0], self.window[0][1]
        s_last, done_last = self.window[-1][3], self.window[-1][4]
        self.window.popleft()
        return s, a, ret, s_last, done_last
