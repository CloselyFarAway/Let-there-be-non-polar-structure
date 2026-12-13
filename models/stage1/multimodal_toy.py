"""Two-mode toy benchmark: analytical vector-field integration vs a learned velocity field.

Source N(0, I_d); targets point masses at -2 n and +2 n (n unit), weights 0.5/0.5 and 0.7/0.3;
independent coupling, endpoint-linear path, V1 velocity regression for the learned field.
Analytical: posterior-weighted optimal velocity integrated (RK4) to t = 1 - eps.
Learned: small MLP v(x, t) fitted by V1 regression, integrated with Euler to t = 1.
Mode proportions are compared with the mixture weights at 4 binomial standard errors
(analytical) and reported with the same error for the learned field (a regression check,
not an exact test: finite capacity and training).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .multimodal import toy_integrate

EPS = 1e-3


def learned(means, weights, d, steps=4000, batch=512, seed=0, n_eval=20000, solver_steps=200):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(d + 1, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128),
                              torch.nn.SiLU(), torch.nn.Linear(128, d))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    m = torch.tensor(means, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    losses = []
    for i in range(steps):
        k = torch.multinomial(w, batch, replacement=True)
        x0, x1 = torch.randn(batch, d), m[k]
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * x1
        loss = (net(torch.cat((xt, t), 1)) - (x1 - x0)).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    with torch.no_grad():
        x = torch.randn(n_eval, d, generator=torch.Generator().manual_seed(seed + 1))
        for i in range(solver_steps):
            t = torch.full((n_eval, 1), i / solver_steps)
            x = x + net(torch.cat((x, t), 1)) / solver_steps
    x = x.numpy()
    dist = np.linalg.norm(x[:, None] - means[None], axis=-1)
    return dict(first_loss=float(np.mean(losses[:100])), last_loss=float(np.mean(losses[-100:])),
                proportion_mode0=float((dist.argmin(1) == 0).mean()),
                median_distance_to_nearest_mode=float(np.median(dist.min(1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    results = []
    for d in (1, 3):
        n = np.ones(d) / math.sqrt(d)
        means = np.stack([-2 * n, 2 * n])
        for w in ((.5, .5), (.7, .3)):
            rng = np.random.default_rng(0)
            n_eval = 20000
            x1 = toy_integrate(rng.normal(size=(n_eval, d)), means, np.array(w), steps=400, eps=EPS)
            dist = np.linalg.norm(x1[:, None] - (1 - EPS) * means[None], axis=-1)
            p = float((dist.argmin(1) == 0).mean())
            se = math.sqrt(w[0] * (1 - w[0]) / n_eval)
            lr = learned(means, w, d)
            results.append(dict(dimension=d, weights=w, n_eval=n_eval, binomial_se=se,
                                analytical=dict(proportion_mode0=p, z=(p - w[0]) / se, within_4se=abs(p - w[0]) <= 4 * se,
                                                max_endpoint_error=float(dist.min(1).max()), eps=EPS, rk4_steps=400),
                                learned=dict(lr, z=(lr['proportion_mode0'] - w[0]) / se,
                                             within_4se=abs(lr['proportion_mode0'] - w[0]) <= 4 * se)))
            print(results[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(note=__doc__, results=results), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
