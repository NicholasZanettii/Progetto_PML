import numpy as np
import torch
import gpytorch
from botorch.models import SingleTaskVariationalGP
from botorch.sampling.pathwise import draw_matheron_paths
from botorch.sampling.pathwise.prior_samplers import draw_kernel_feature_paths
import slds

torch.set_default_dtype(torch.double)
DIMS = 2
MODES = 3

# Build the 4-D vector (vx, vy, sin(wt), cos(wt))
def _features(vel, t):
    s, c = np.sin(slds.OMEGA * t), np.cos(slds.OMEGA * t)
    n = vel.shape[0]
    return np.column_stack([vel[:, 0], vel[:, 1],
                            np.full(n, s), np.full(n, c)])

# Build per-mode training sets from the true simulator
def make_training_data(K=300, T=200, per_mode=5000, seed=1):
    rng = np.random.default_rng(seed)
    feats = {m: [] for m in range(MODES)}
    targs = {m: [] for m in range(MODES)}
    for _ in range(K):
        modes, x = slds.simulate(T, rng)
        for t in range(T):
            m = modes[t]
            phi = np.array([x[t, 2], x[t, 3],
                            np.sin(slds.OMEGA * t), np.cos(slds.OMEGA * t)])
            feats[m].append(phi)
            targs[m].append(x[t + 1, 2:] - x[t, 2:])  
    data = {}
    for m in range(MODES):
        F = np.array(feats[m]); Y = np.array(targs[m])
        idx = rng.permutation(len(F))[:per_mode]
        data[m] = (F[idx], Y[idx])
    return data

# Fit one SVGP for a single (mode, component), RBF kernel, variational ELBO via Adam
def fit_gp(F, y, M=64, steps=700):
    Ft = torch.as_tensor(F); yt = torch.as_tensor(y).unsqueeze(-1)
    ind = Ft[torch.randperm(Ft.shape[0])[:M]].clone()
    model = SingleTaskVariationalGP(
        Ft, yt, inducing_points=ind,
        covar_module=gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=4)))
    mll = gpytorch.mlls.VariationalELBO(model.likelihood, model.model,
                                        num_data=yt.shape[0])
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = -mll(model(Ft), yt.squeeze(-1))
        loss.backward(); opt.step()
    model.eval()
    return model

# Fit all SVGPs
def fit_all(data):
    gps = {}
    for m in range(MODES):
        F, Y = data[m]
        for d in range(DIMS):
            gps[(m, d)] = fit_gp(F, Y[:, d])
    return gps

# Sanity check
def validate_fit(gps, data):
    print("GP fit validation (RMSE of posterior mean vs true dv map):")
    rng = np.random.default_rng(9)
    vgrid = rng.uniform(-2, 2, size=(400, 2))
    tgrid = rng.integers(0, 200, size=400)
    for m in range(MODES):
        phi = _features(vgrid, 0)
        phi[:, 2] = np.sin(slds.OMEGA * tgrid)
        phi[:, 3] = np.cos(slds.OMEGA * tgrid)
        Pt = torch.as_tensor(phi)
        rms = []
        for d in range(DIMS):
            with torch.no_grad():
                pred = gps[(m, d)].posterior(Pt).mean.squeeze(-1).numpy()
            c = (slds.A_F * (np.sin if d == 0 else np.cos)(slds.OMEGA * tgrid)
                 if m == 2 else 0.0)
            # true dv = v_{t+1} - v_t = (F_m - 1)*v + c
            true = (slds.F_DIAG[m] - 1.0) * vgrid[:, d] + c
            rms.append(np.sqrt(np.mean((pred - true) ** 2)))
        print(f"  mode {m+1}: RMSE dim-x {rms[0]:.4f}  dim-y {rms[1]:.4f}  "
              f"(velocity scale ~{np.abs(vgrid).mean():.2f})")
    print("Data-driven noise (residual std) vs true process-noise sigma_m:")
    est = estimate_noise(gps, data)
    for m in range(MODES):
        e = np.mean([est[(m, d)] for d in range(DIMS)])
        print(f"  mode {m+1}: residual-std ~{e:.4f}   true {slds.SIGMA[m]:.4f}")


def estimate_noise(gps, data):
    est = {}
    for m in range(MODES):
        F, Y = data[m]
        Ft = torch.as_tensor(F)
        for d in range(DIMS):
            with torch.no_grad():
                mean = gps[(m, d)].posterior(Ft).mean.squeeze(-1).numpy()
            est[(m, d)] = float(np.std(Y[:, d] - mean))
    return est

# Draw a pathwise prior sample with a chosen number of random Fourier features
def _rff(model, sample_shape, num_rff=4096):
    return draw_kernel_feature_paths(model, sample_shape=sample_shape,
                                     num_features=num_rff)

# Draw one coherent Matheron path per particle, per (mode, component) GP
def draw_paths(gps, N, seed, noise_est):
    torch.manual_seed(seed)
    paths = {}
    for key, model in gps.items():
        paths[key] = draw_matheron_paths(
            model, sample_shape=torch.Size([N]),
            prior_sampler=lambda model, sample_shape: _rff(model, sample_shape, 4096))
    return paths, noise_est


# Propagate particles using the learned GP dynamics instead of the true dynamics
def gp_rollout(x, modes, T, horizons, gps, paths, noise, rng):
    N = x.shape[0]
    hset, out = set(horizons), {}
    for step in range(max(horizons)):
        t = T + step
        pos, vel = x[:, :2], x[:, 2:]
        pos = pos + vel
        phi = _features(vel, t)
        Phi = torch.as_tensor(phi).unsqueeze(-2)        
        dv = np.empty_like(vel)
        for d in range(DIMS):
            cand = np.empty(N)
            for m in range(MODES):
                with torch.no_grad():
                    g = paths[(m, d)](Phi).squeeze(-1).numpy()   
                sel = modes == m
                cand[sel] = g[sel] + noise[(m, d)] * rng.standard_normal(sel.sum())
            dv[:, d] = cand
        vnew = vel + dv   # GP predicts increment dv; v_{t+1} = v_t + dv
        x = np.concatenate([pos, vnew], axis=1)
        Prow = slds.PI[modes]
        u = rng.random(N)
        modes = (u[:, None] > np.cumsum(Prow, axis=1)).sum(1)
        h = step + 1
        if h in hset:
            out[h] = x.copy()          
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    print("Training per-mode velocity GPs...")
    data = make_training_data()
    gps = fit_all(data)
    print(f"  trained {len(gps)} SVGPs in {time.time()-t0:.0f}s\n")
    validate_fit(gps, data)
    print(f"\ntotal {time.time()-t0:.0f}s")

