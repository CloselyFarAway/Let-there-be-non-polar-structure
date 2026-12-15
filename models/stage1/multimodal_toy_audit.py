"""Two-mode toy audit: separate analytical-integration, learned-field and solver errors.

The original benchmark (models.stage1.multimodal_toy) did not save its learned MLPs. This audit
re-executes the *identical* learned-field code path (same seeds, budgets, optimizer and data
stream; reproduced verbatim in `fit`) and accepts a reproduced field only if its Euler-200
mode proportion and median distance equal the published toy_benchmark.json values exactly. It is
a declared deterministic reproduction, not a new or modified benchmark. With the field in hand:

  * solver dependence: learned field with Euler / Heun / RK4 over 25..1600 steps on the published
    initial samples (generator seed 1, n = 20000) to t = 1;
  * analytical field with the same initial samples: Euler N steps to t = 1 (evaluations at t < 1)
    and RK4 400 steps to 1 - eps (published reference);
  * velocity error E|v_theta(x_t,t) - v*(x_t,t)|^2 over flow time on the true marginal
    (x_t = (1-t) x0 + t x1, x1 drawn from the target mixture), plus the V1 decomposition;
  * 1D split point: the source quantile x0* separating the two modes for each field
    (analytical: Phi^-1(w0) for the monotone 1D flow);
  * probability mass between modes: endpoints farther than 0.1 / 0.5 / 1.0 from both targets.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .multimodal import toy_integrate, toy_velocity

EPS = 1e-3


def fit(means, weights, d, steps=4000, batch=512, seed=0):
    """Verbatim copy of multimodal_toy.learned (training part); returns the network."""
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
    return net, losses


def initial(d, n=20000, seed=0):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed + 1))


@torch.no_grad()
def integrate_learned(net, x, steps, method):
    x = x.clone()
    n = len(x)
    h = 1. / steps
    f = lambda y, t: net(torch.cat((y, torch.full((n, 1), t)), 1))
    for i in range(steps):
        t = i * h
        if method == 'euler':      # exact operation order of multimodal_toy.learned
            x = x + f(x, i / steps) / steps
        elif method == 'heun':
            k1 = f(x, t)
            k2 = f(x + h * k1, t + h)
            x = x + h / 2 * (k1 + k2)
        else:
            k1 = f(x, t)
            k2 = f(x + h / 2 * k1, t + h / 2)
            k3 = f(x + h / 2 * k2, t + h / 2)
            k4 = f(x + h * k3, t + h)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x.numpy()


def integrate_analytic_euler(x0, means, weights, steps):
    x = x0.copy()
    h = 1. / steps
    for i in range(steps):
        x = x + h * toy_velocity(x, i * h, means, weights)
    return x


def outcome(x, means, w0, scale=1.):
    dist = np.linalg.norm(x[:, None] - scale * means[None], axis=-1)
    p = float((dist.argmin(1) == 0).mean())
    near = dist.min(1)
    se = math.sqrt(w0 * (1 - w0) / len(x))
    return dict(proportion_mode0=p, error=p - w0, z=(p - w0) / se, median_distance=float(np.median(near)),
                mean_distance=float(near.mean()), max_distance=float(near.max()),
                between_gt_0p1=float((near > .1).mean()), between_gt_0p5=float((near > .5).mean()),
                between_gt_1=float((near > 1.).mean()))


@torch.no_grad()
def velocity_error(net, means, weights, d, n=20000, seed=7):
    g = np.random.default_rng(seed)
    out = []
    for t in (0., .05, .1, .25, .5, .75, .9, .95, .99):
        x0 = g.normal(size=(n, d))
        k = g.choice(len(weights), size=n, p=weights)
        x1 = means[k]
        xt = (1 - t) * x0 + t * x1
        vs = toy_velocity(xt, t, means, np.asarray(weights))
        vt = net(torch.cat((torch.tensor(xt, dtype=torch.float32), torch.full((n, 1), t)), 1)).double().numpy()
        tan = x1 - x0
        out.append(dict(t=t, approx=float(((vt - vs) ** 2).sum(1).mean()), irreducible=float(((vs - tan) ** 2).sum(1).mean()),
                        raw=float(((vt - tan) ** 2).sum(1).mean()), optimal_sq=float((vs ** 2).sum(1).mean())))
    return out


@torch.no_grad()
def split_point(net, means, weights, d, steps=200):
    """Source coordinate along n where the endpoint switches modes (1D: exact; dD: along n through 0)."""
    n_hat = means[1] / np.linalg.norm(means[1])
    s = np.linspace(-3, 3, 6001)
    x = s[:, None] * n_hat[None]
    xl = integrate_learned(net, torch.tensor(x, dtype=torch.float32), steps, 'euler')
    xa = toy_integrate(x, means, np.asarray(weights), steps=400, eps=EPS)
    res = {}
    for name, y in (('learned_euler200', xl), ('analytic_rk4', xa)):
        lab = np.linalg.norm(y[:, None] - means[None], axis=-1).argmin(1)
        ch = np.nonzero(np.diff(lab))[0]
        res[name] = [float((s[i] + s[i + 1]) / 2) for i in ch]
    from scipy.stats import norm
    res['gaussian_quantile_of_w0'] = float(norm.ppf(weights[0]))
    res['note'] = ('mode 0 is at -2 n; in 1D the analytical flow is monotone so x0 < Phi^-1(w0) -> mode 0. '
                   'In dD the split along the n axis through the origin equals Phi^-1(w0) because the flow '
                   'only couples the n component.')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--published', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    pub = json.loads(a.published.read_text(encoding='utf-8'))['results']
    res = []
    for r in pub:
        d, w = r['dimension'], tuple(r['weights'])
        nvec = np.ones(d) / math.sqrt(d)
        means = np.stack([-2 * nvec, 2 * nvec])
        net, losses = fit(means, w, d)
        x0 = initial(d)
        base = integrate_learned(net, x0, 200, 'euler')
        b = outcome(base, means, w[0])
        reproduced = (b['proportion_mode0'] == r['learned']['proportion_mode0']
                      and abs(float(np.median(np.linalg.norm(base[:, None] - means[None], axis=-1).min(1)))
                              - r['learned']['median_distance_to_nearest_mode']) < 1e-12
                      and abs(float(np.mean(losses[-100:])) - r['learned']['last_loss']) < 1e-9)
        row = dict(dimension=d, weights=w, published=r, reproduced_exactly=reproduced,
                   final_loss_mean_last100=float(np.mean(losses[-100:])))
        if reproduced:
            solver = {}
            for method in ('euler', 'heun', 'rk4'):
                for steps in (25, 50, 100, 200, 400, 800, 1600):
                    solver[f'{method}_{steps}'] = outcome(integrate_learned(net, x0, steps, method), means, w[0])
            row['learned_solver'] = solver
            xa = x0.double().numpy()
            row['analytic_solver'] = {f'euler_{s}': outcome(integrate_analytic_euler(xa, means, np.asarray(w), s), means, w[0])
                                      for s in (25, 50, 100, 200, 400, 800, 1600)}
            row['analytic_solver']['rk4_400_to_1-eps'] = outcome(toy_integrate(xa, means, np.asarray(w), steps=400, eps=EPS),
                                                                  means, w[0], scale=1 - EPS)
            row['velocity_error_over_time'] = velocity_error(net, means, list(w), d)
            row['split_point'] = split_point(net, means, list(w), d)
            conv = solver['rk4_1600']['proportion_mode0']
            ana = row['analytic_solver']['rk4_400_to_1-eps']['proportion_mode0']
            row['error_attribution'] = dict(
                total_learned_euler200_minus_target=b['proportion_mode0'] - w[0],
                numerical_learned_euler200_minus_learned_rk4_1600=b['proportion_mode0'] - conv,
                field_learned_rk4_1600_minus_analytic_rk4=conv - ana,
                analytic_rk4_minus_target=ana - w[0],
                analytic_euler200_minus_analytic_rk4=row['analytic_solver']['euler_200']['proportion_mode0'] - ana,
                note='same initial samples throughout; the binomial SE of each proportion is ~0.0032-0.0035, '
                     'but differences on identical samples are paired and much less noisy')
        res.append(row)
        print(json.dumps({k: row.get(k) for k in ('dimension', 'weights', 'reproduced_exactly', 'error_attribution')}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(note=__doc__, torch=torch.__version__, results=res), indent=1) + '\n',
                     encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
