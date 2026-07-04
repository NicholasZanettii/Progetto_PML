import warnings
import numpy as np
import torch
import gpytorch
from botorch.models import SingleTaskVariationalGP
from botorch.sampling.pathwise import draw_matheron_paths
from botorch.sampling.pathwise.prior_samplers import draw_kernel_feature_paths
import slds
import rollout as R
import experiment as E

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.double)

# reduced rollout scale 
N_PART = 2000     
HORIZONS = [5, 20, 40]

# GP fit capacity. 
M_IND = 256
STEPS = 3000
BATCH = 1024


# mode-blind training data 

# Build a training set of (z, dv) from the true simulator
def make_training_data_blind(K=200, T=300, n_keep=30000, seed=1):
    rng = np.random.default_rng(seed)
    Zs, DVs = [], []
    for _ in range(K):
        modes, x = slds.simulate(T, rng)          # modes deliberately ignored
        v = x[:, 2:]
        t = np.arange(T)
        z = np.column_stack([v[:-1, 0], v[:-1, 1],
                             np.sin(slds.OMEGA * t), np.cos(slds.OMEGA * t)])
        dv = v[1:] - v[:-1]
        Zs.append(z); DVs.append(dv)
    Z = np.vstack(Zs); DV = np.vstack(DVs)
    idx = rng.permutation(len(Z))[:n_keep]
    return Z[idx], DV[idx]


# fit two SVGPs (one per velocity component)
def fit_blind(Z, DV, M=M_IND, steps=STEPS, batch=BATCH, lr=0.01, seed=0):
    torch.manual_seed(seed)
    mu_z, sd_z = Z.mean(0), Z.std(0)
    sd_z[sd_z < 1e-8] = 1.0
    Zt = torch.as_tensor((Z - mu_z) / sd_z)
    n = Zt.shape[0]
    gps = []
    for d in range(2):
        yd = torch.as_tensor(DV[:, d:d + 1])
        ind = Zt[torch.randperm(n)[:M]].clone()
        model = SingleTaskVariationalGP(
            Zt, yd, inducing_points=ind,
            covar_module=gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(ard_num_dims=4)))
        mll = gpytorch.mlls.VariationalELBO(model.likelihood, model.model, num_data=n)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        for it in range(steps):
            idx = torch.randint(0, n, (batch,))
            opt.zero_grad()
            loss = -mll(model(Zt[idx]), yd[idx].squeeze(-1))
            loss.backward(); opt.step()
            if it % 500 == 0:
                print(f" [comp {d}] step {it:>4d} -loss = {- loss.item():.4f}")
        model.eval()
        gps.append(model)
    return gps, (mu_z, sd_z)


# sanity check
def fit_sanity(gps, transform, seed=7):
    mu_z, sd_z = transform
    Zte, DVte = make_training_data_blind(K=40, n_keep=8000, seed=seed)
    Zt = torch.as_tensor((Zte - mu_z) / sd_z)
    print("Mode-blind GP fit sanity (held-out):")
    print(f"  {'comp':>5} {'RMSE':>8} {'resid-std':>10} {'learned-noise':>14} "
          f"{'logdens/pt':>11}")
    for d in range(2):
        with torch.no_grad():
            post = gps[d].posterior(Zt)
            mean = post.mean.squeeze(-1).numpy()
            var = post.variance.squeeze(-1).numpy()
        resid = DVte[:, d] - mean
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        noise = float(gps[d].likelihood.noise.detach().sqrt())
        s2 = var + noise ** 2
        ll = float(-0.5 * np.mean(resid ** 2 / s2 + np.log(2 * np.pi * s2)))
        print(f"  {('x','y')[d]:>5} {rmse:>8.4f} {resid.std():>10.4f} "
              f"{noise:>14.4f} {ll:>11.3f}")
    print("  (resid-std >> process sigma is EXPECTED: the mode-marginalized")
    print("   spread the mode-blind GP cannot resolve. That is the design's point.)")


def estimate_noise_blind(gps, transform, Z, DV):
    mu_z, sd_z = transform
    Zt = torch.as_tensor((Z - mu_z) / sd_z)
    noise = []
    for d in range(2):
        with torch.no_grad():
            mean = gps[d].posterior(Zt).mean.squeeze(-1).numpy()
        noise.append(float(np.std(DV[:, d] - mean)))
    return noise

# pathwise mode-blind rollout 

# Draw a pathwise prior sample with a chosen number of random Fourier features
def _rff(model, sample_shape, num_rff=4096):
    return draw_kernel_feature_paths(model, sample_shape=sample_shape,
                                     num_features=num_rff)

# Draw one Matheron path per particle, per velocity component
def draw_paths_blind(gps, N, seed):
    torch.manual_seed(seed)
    return [draw_matheron_paths(g, sample_shape=torch.Size([N]),
            prior_sampler=lambda model, sample_shape: _rff(model, sample_shape, 4096))
            for g in gps]

# Propagate particles with the mode-blind GP dynamics
def blind_rollout(x, T, horizons, gps, transform, paths, noise, rng):
    mu_z, sd_z = transform
    N = x.shape[0]
    hset, out = set(horizons), {}
    for step in range(max(horizons)):
        t = T + step
        pos, vel = x[:, :2], x[:, 2:]
        pos = pos + vel
        s, c = np.sin(slds.OMEGA * t), np.cos(slds.OMEGA * t)
        z = np.column_stack([vel[:, 0], vel[:, 1], np.full(N, s), np.full(N, c)])
        Zt = torch.as_tensor((z - mu_z) / sd_z).unsqueeze(-2)
        dv = np.empty((N, 2))
        for d in range(2):
            with torch.no_grad():
                g = paths[d](Zt).squeeze(-1).numpy()
            dv[:, d] = g + noise[d] * rng.standard_normal(N)
        vel = vel + dv
        x = np.concatenate([pos, vel], axis=1)
        h = step + 1
        if h in hset:
            out[h] = x.copy()          
    return out

# Score all three arms under the blind propagator for one origin
def score_blind(c, gps, transform, noise, horizons, n_part, seed):
    post, T, truth_pos, truth_vel = (c["post"], c["T"],
                                     c["truth_pos"], c["truth_vel"])
    paths = draw_paths_blind(gps, n_part, seed + 99)
    si, sr = seed, seed + 1
    pit_rng = np.random.default_rng(seed + 2)
    rolls = {}
    for arm in ("mix", "collapse", "mix_coupled"):
        xs, _ = R.init_particles(post, arm, n_part, np.random.default_rng(si))
        rolls[arm] = blind_rollout(xs, T, horizons, gps, transform, paths, noise,
                                   np.random.default_rng(sr))
    res = {}
    for h in horizons:
        ypos = truth_pos[h]
        yvel = truth_vel[h]
        res[h] = {}
        for arm in ("mix", "collapse", "mix_coupled"):
            state = rolls[arm][h]           
            res[h][arm] = dict(
                crps=R.crps_position(state[:, :2], ypos),
                crps_vel=R.crps_velocity(state, yvel),
                cov=R.coverage_position(state[:, :2], ypos, 0.9),
                shp=R.sharpness_position(state[:, :2], 0.9),
                pit=R.pit_ranks_origin(state, ypos, yvel, pit_rng))
    return res


if __name__ == "__main__":
    import time
    t0 = time.time()
    print("=" * 70)
    print("GP-PROPAGATOR EXPERIMENT  --  mode-BLIND (the proposal's GP)")
    print("=" * 70)

    print(f"Training 2 mode-blind SVGPs (M={M_IND}, steps={STEPS}, batch={BATCH})...")
    Ztr, DVtr = make_training_data_blind()
    gps, transform = fit_blind(Ztr, DVtr)
    print(f"  trained in {time.time()-t0:.0f}s\n")
    fit_sanity(gps, transform)
    noise = estimate_noise_blind(gps, transform, Ztr, DVtr)
    print(f"\nrollout process-noise eta (data-driven): x={noise[0]:.4f}, y={noise[1]:.4f}\n")

    ARMS = ("mix", "collapse", "mix_coupled")
    rng = np.random.default_rng(404)
    cands = E.collect_origins(rng)
    strat = E.stratify(cands, rng)

    print(f"Mode-blind GP propagator (N_part={N_PART}):")
    for name, _, _ in E.STRATA:
        print(f"  {name:>4}: {len(strat[name])} origins "
              f"({len({c['sid'] for c in strat[name]})} unique seqs)")

    results = {name: {h: {arm: {"crps": [], "cov": [], "shp": [],
                                "crps_vel": [],
                                "pit": {coord: [] for coord in ("px","py","vx","vy")}}
                           for arm in ARMS}
                      for h in HORIZONS} for name, _, _ in E.STRATA}
    sids = {name: [] for name, _, _ in E.STRATA}

    for name in results:
        for k, c in enumerate(strat[name]):
            r = score_blind(c, gps, transform, noise, HORIZONS, N_PART, seed=7 * k + 1)
            sids[name].append(c["sid"])
            for h in HORIZONS:
                for arm in ARMS:
                    results[name][h][arm]["crps"].append(r[h][arm]["crps"])
                    results[name][h][arm]["crps_vel"].append(r[h][arm]["crps_vel"])
                    results[name][h][arm]["cov"].append(r[h][arm]["cov"])
                    results[name][h][arm]["shp"].append(r[h][arm]["shp"])
                    for coord in ("px", "py", "vx", "vy"):
                        results[name][h][arm]["pit"][coord].append(
                            r[h][arm]["pit"][coord])

    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'CRPS_mix':>9} {'CRPS_col':>9} {'dCRPS':>10} {'95% CI':>22} "
          f"{'cov_m':>6} {'cov_c':>6} {'shp_m':>7} {'shp_c':>7}")
    for name, lo, hi in E.STRATA:
        for h in HORIZONS:
            cm = results[name][h]["mix"]["crps"]
            cc = results[name][h]["collapse"]["crps"]
            d = [a - b for a, b in zip(cm, cc)]
            m, ci = E.paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(cm):>9.4f} {np.mean(cc):>9.4f} {m:>9.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}] "
                  f"{np.mean(results[name][h]['mix']['cov']):>6.2f} "
                  f"{np.mean(results[name][h]['collapse']['cov']):>6.2f} "
                  f"{np.mean(results[name][h]['mix']['shp']):>7.2f} "
                  f"{np.mean(results[name][h]['collapse']['shp']):>7.2f}")
    print(f"\n(* = 95% CI excludes 0.)")

    hi_arm = results["high"][20]
    cm, cc, cf = (hi_arm["mix"]["crps"], hi_arm["collapse"]["crps"],
                  hi_arm["mix_coupled"]["crps"])
    mn, ci_n = E.paired_bootstrap([a - b for a, b in zip(cm, cc)])
    print(f"\nPRIMARY (high, H=20): state collapse under mode-blind")
    print(f"  mix - collapse = {mn:+.4f}  [{ci_n[0]:+.4f},{ci_n[1]:+.4f}]")
    # degeneracy check: mix_coupled should equal mix (blind ignores mode)
    deg = np.mean([a - b for a, b in zip(cf, cm)])
    print(f"  degeneracy check  mix_coupled - mix = {deg:+.5f}  (should be ~0: blind has no mode)")

    #  velocity CRPS table 
    print(f"\n--- VELOCITY CRPS (mix - collapse, same structure as position) ---")
    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'vCRPS_mix':>10} {'vCRPS_col':>10} {'dvCRPS':>10} {'95% CI':>22}")
    for name, lo, hi in E.STRATA:
        for h in HORIZONS:
            cm = results[name][h]["mix"]["crps_vel"]
            cc = results[name][h]["collapse"]["crps_vel"]
            d = [a - b for a, b in zip(cm, cc)]
            m, ci = E.paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(cm):>10.4f} {np.mean(cc):>10.4f} {m:>9.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}]")
    print(f"(* = 95% CI excludes 0.  Negative dvCRPS => collapse hurts in velocity.)")

    #  PIT rank histograms 
    print(f"\n--- PIT RANK HISTOGRAMS (10 bins, uniform = calibrated) ---")
    print(f"Flat histogram => well-calibrated. U-shape => under-dispersed.")
    for name, lo, hi in E.STRATA:
        for h in HORIZONS:
            for arm in ("mix_coupled", "collapse"):
                for coord in ("px", "py", "vx", "vy"):
                    ranks = results[name][h][arm]["pit"][coord]
                    _, freq = R.pit_histogram(ranks, N_PART, n_bins=10)
                    bar = " ".join(f"{f:.2f}" for f in freq)
                    print(f"  {name:>4} h={h:>2} {arm:>12} {coord}: [{bar}]")

    print(f"\n[gp_blind done in {time.time()-t0:.0f}s]")


