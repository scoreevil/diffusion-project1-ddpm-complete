"""Small tensor construction probe retained from schedule debugging."""

import torch

T = 1000
t = torch.linspace(0, T - 1, T).to(torch.float64)

print(t)
