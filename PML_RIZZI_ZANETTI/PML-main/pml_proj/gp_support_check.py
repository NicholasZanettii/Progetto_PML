import numpy as np
import torch
import slds
import gp_rollout as G
import rollout as R
import experiment as E

N_PART = 2000
HORIZONS = [5, 20, 40]

# Range [min, max] of velocity seen in training
def training_velocity_range(data):
    allv = np.vstack([data[m][0][:, :2] for m in range(3)])
    return allv.min(0), allv.max(0)   

# Copy of gp_rollout that also tracks, per horizon, the fraction of particles outside the training velocity range
def rollout_track_support(x, modes, T, horizons, gps, paths, noise, rng, vmin, vmax):
    N = x.shape[0]
    hset = set(horizons)
    out = {}
    span = (vmax - vmin)
    span[span < 1e-9] = 1.0
    for step in range(max(horizons)):
        t = T + step
        pos, vel = x[:, :2], x[:, 2:]
        pos = pos + vel
        phi = G._features(vel, t)
        Phi = torch.as_tensor(phi).unsqueeze(-2)
        vnew = np.empty_like(vel)
        for d in range(G.DIMS):
            cand = np.empty(N)
            for m in range(G.MODES):
                with torch.no_grad():
                    g = paths[(m, d)](Phi).squeeze(-1).numpy()
                sel = modes == m
                cand[sel] = g[sel] + noise[(m, d)] * rng.standard_normal(sel.sum())
            vnew[:, d] = cand
        x = np.concatenate([pos, vnew], axis=1)
        Prow = slds.PI[modes]
        u = rng.random(N)
        modes = (u[:, None] > np.cumsum(Prow, axis=1)).sum(1)
        h = step + 1
        if h in hset:
            below = vnew < vmin
            above = vnew > vmax
            outside = (below | above).any(axis=1)
            excess = np.maximum(np.maximum(vmin - vnew, 0),
                                np.maximum(vnew - vmax, 0)) / span
            out[h] = dict(frac=float(outside.mean()),
                          exc=float(excess.max()))
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    print("Training mode-aware GPs (once)...")
    data = G.make_training_data()
    torch.manual_seed(0)
    gps = G.fit_all(data)
    noise = G.estimate_noise(gps, data)
    vmin, vmax = training_velocity_range(data)
    print(f"  training velocity range: vx [{vmin[0]:.2f},{vmax[0]:.2f}]  "
          f"vy [{vmin[1]:.2f},{vmax[1]:.2f}]")

    rng = np.random.default_rng(404)
    cands = E.collect_origins(rng)
    strat = E.stratify(cands, rng)
    high = strat["high"]
    print(f"  tracking {len(high)} high-stratum origins\n")

    agg = {h: {"frac": [], "exc": []} for h in HORIZONS}
    for k, c in enumerate(high):
        post, T = c["post"], c["T"]
        paths, _ = G.draw_paths(gps, N_PART, 7 * k + 1 + 99, noise)
        xs, ms = R.init_particles(post, "mix", N_PART, np.random.default_rng(7 * k + 1))
        r = rollout_track_support(xs, ms, T, HORIZONS, gps, paths, noise, np.random.default_rng(7 * k + 2), vmin, vmax)
        for h in HORIZONS:
            agg[h]["frac"].append(r[h]["frac"])
            agg[h]["exc"].append(r[h]["exc"])

    print(f"{'H':>4} {'frac out-of-support':>20} {'max rel. excess':>18}")
    for h in HORIZONS:
        f = np.mean(agg[h]["frac"])
        e = np.mean(agg[h]["exc"])
        print(f"{h:>4} {f:>19.1%} {e:>18.2f}")
    print(f"\nelapsed {time.time()-t0:.0f}s")

