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
