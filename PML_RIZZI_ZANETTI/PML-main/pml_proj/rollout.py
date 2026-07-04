import numpy as np
import properscoring as ps
import slds

A_MATS = np.stack([slds._A(m) for m in range(3)])     
Q_MATS = np.stack([slds._Q(m) for m in range(3)])      

# Batched Cholesky decomposition of covariance matrices
def _chol_batch(P):
    return np.linalg.cholesky(P + 1e-10 * np.eye(P.shape[-1]))

# Draw N particles for one arm
def init_particles(post, arm, N, rng):
    mu, xhat, Phat, xbar, Pbar = post
    j = rng.choice(3, size=N, p=mu)
    z = rng.standard_normal((N, 4))
    m_indep = rng.choice(3, size=N, p=mu)
    if arm == "mix":
        L = _chol_batch(Phat)
        x = xhat[j] + np.einsum("nij,nj->ni", L[j], z)
        m = m_indep
    elif arm == "collapse":
        Lb = _chol_batch(Pbar[None])[0]
        x = xbar + z @ Lb.T
        m = m_indep
    elif arm == "mix_coupled":
        L = _chol_batch(Phat)
        x = xhat[j] + np.einsum("nij,nj->ni", L[j], z)
        m = j.copy()
    else:
        raise ValueError(arm)
    return x, m

# Propagate particles forward under the true switching dynamics from time T to each horizon
def oracle_rollout(x, modes, T, horizons, rng):
    hmax = max(horizons)
    hset = set(horizons)
    out = {}

    for step in range(hmax):
        t = T + step                           # transition t to t+1 with mode = m_t
        pos, vel = x[:, :2], x[:, 2:]
        pos = pos + vel                        
        f = slds.F_DIAG[modes][:, None]
        sig = slds.SIGMA[modes][:, None]
        c = np.zeros((x.shape[0], 2))
        is3 = modes == 2
        c[is3] = slds.A_F * np.array([np.sin(slds.OMEGA * t),
                                      np.cos(slds.OMEGA * t)])
        w = rng.standard_normal((x.shape[0], 2)) * sig
        vel = f * vel + c + w
        x = np.concatenate([pos, vel], axis=1)
        # mode transition m_t -> m_{t+1}
        Prow = slds.PI[modes]                  
        u = rng.random(x.shape[0])
        modes = (u[:, None] > np.cumsum(Prow, axis=1)).sum(1)
        h = step + 1
        if h in hset:
            out[h] = x.copy()                 
    return out

# Mean ensemble crps over the 2 position coordinates
def crps_position(samples_pos, truth_pos):
    return float(np.mean([ps.crps_ensemble(truth_pos[d], samples_pos[:, d])
                          for d in range(2)]))

# Per-coordinate central interval coverage indicator
def coverage_position(samples_pos, truth_pos, level):
    lo = (1 - level) / 2
    hits = []
    for d in range(2):
        q = np.quantile(samples_pos[:, d], [lo, 1 - lo])
        hits.append(q[0] <= truth_pos[d] <= q[1])
    return float(np.mean(hits))


# H=1 Gaussian-mixture predictive (validation the particle rollout)
def closed_form_h1(post, arm, T):
    mu, xhat, Phat, xbar, Pbar = post
    means, covs = [], []

    for j in range(3):
        Aj, Qj = A_MATS[j], Q_MATS[j]
        cj = np.zeros(4)
        if j == 2:
            cj[2:] = slds.forcing_u(T)
        if arm in ("mix", "mix_coupled"):
            mj = Aj @ xhat[j] + cj
            Cj = Aj @ Phat[j] @ Aj.T + Qj
        else:                              
            mj = Aj @ xbar + cj
            Cj = Aj @ Pbar @ Aj.T + Qj
        means.append(mj[:2]); covs.append(Cj[:2, :2])

    means = np.array(means); covs = np.array(covs)
    mbar = (mu[:, None] * means).sum(0)
    Cbar = sum(mu[j] * (covs[j] + np.outer(means[j] - mbar, means[j] - mbar))
               for j in range(3))
    return mbar, Cbar

# Per-coordinate central interval width
def sharpness_position(samples_pos, level):
    lo = (1 - level) / 2
    widths = []
    for d in range(2):
        q = np.quantile(samples_pos[:, d], [lo, 1 - lo])
        widths.append(q[1] - q[0])
    return float(np.mean(widths))


# Velocity CRPS
def crps_velocity(samples_state, truth_vel):
    samples_vel = samples_state[:, 2:]          
    return float(np.mean([ps.crps_ensemble(truth_vel[d], samples_vel[:, d])
                          for d in range(2)]))


# PIT / rank histogram
def pit_rank(samples_1d, truth_1d, rng):

    S = len(samples_1d)
    n_below = int(np.sum(samples_1d < truth_1d))
    n_equal = int(np.sum(samples_1d == truth_1d))
    if n_equal == 0:
        return n_below
    return n_below + int(rng.integers(0, n_equal + 1))

# PIT ranks for one origin/horizon
def pit_ranks_origin(samples_state, truth_pos, truth_vel, rng):
    names = ["px", "py", "vx", "vy"]
    truth = np.concatenate([truth_pos, truth_vel])   
    return {name: pit_rank(samples_state[:, d], truth[d], rng)
            for d, name in enumerate(names)}

# normalized rank histogram from a list of PIT ranks
def pit_histogram(ranks, n_particles, n_bins=10):
    ranks = np.asarray(ranks)
    edges = np.linspace(0, n_particles + 1, n_bins + 1)
    counts, _ = np.histogram(ranks, bins=edges)
    return edges, counts / counts.sum()


# Energy score (via unbiased U-statistic)
def energy_score(samples, truth):
    samples = np.asarray(samples)           
    truth   = np.asarray(truth)             
    S = samples.shape[0]
    term1 = np.mean(np.linalg.norm(samples - truth, axis=1))
    diff = samples[:, None, :] - samples[None, :, :]    
    pw = np.linalg.norm(diff, axis=2)                   
    term2 = (pw.sum() - np.diag(pw).sum()) / (S * (S - 1))
    return float(term1 - 0.5 * term2)

# restriction to the position components
def energy_score_position(samples_state, truth_pos):
    return energy_score(samples_state[:, :2], truth_pos)

# restriction to the velocity components
def energy_score_velocity(samples_state, truth_vel):
    return energy_score(samples_state[:, 2:], truth_vel)


# validation: particle rollout vs closed form at H=1 
if __name__ == "__main__":
    
    rng = np.random.default_rng(0)
    modes, x = slds.simulate(200, rng)
    y = slds.observe(x, 0.05, rng)
    T = 120
    post = slds.run_imm_multi(y, 0.05, [T])[T]
    N = 200_000
    print(f"H=1 validation (N={N} particles), origin T={T}:")
    for arm in ("mix", "collapse"):
        xs, ms = init_particles(post, arm, N, np.random.default_rng(7))
        state1 = oracle_rollout(xs, ms, T, [1], np.random.default_rng(7))[1]
        pos1 = state1[:, :2]               
        emp_m, emp_C = pos1.mean(0), np.cov(pos1.T)
        cf_m, cf_C = closed_form_h1(post, arm, T)
        print(f"  arm {arm}: |mean err| {np.abs(emp_m-cf_m).max():.4f}  "
              f"|cov err| {np.abs(emp_C-cf_C).max():.4f}  "
              f"(mean scale {np.abs(cf_m).max():.2f}, cov scale {np.abs(cf_C).max():.3f})")


