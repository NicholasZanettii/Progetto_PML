import numpy as np
import slds
import rollout as R

SIGMA_R = 0.05
SEQ_LEN = 200
ORIGINS = [60, 80, 100, 120, 140, 160]     # satisfy T + 40 <= SEQ_LEN
HORIZONS = [5, 20, 40]
N_PART = 2000
N_SEQ = 2000
TARGET_PER_STRATUM = 150
LEVEL = 0.90
LOG3 = np.log(3)
STRATA = [("low", 0.0, 0.35), ("high", 0.75, LOG3 + 1e-9)]

ARMS = ("mix", "collapse", "mix_coupled")

# Shannon entropy of the mode posterior mu
def entropy(mu):
    mu = np.clip(mu, 1e-12, 1.0)
    return float(-(mu * np.log(mu)).sum())

# Draw one random origin T per sequence and snapshot IMM posterior
def collect_origins(rng):
    cands = []
    for sid in range(N_SEQ):
        modes, x = slds.simulate(SEQ_LEN, rng)
        y = slds.observe(x, SIGMA_R, rng)
        T = int(rng.choice(ORIGINS))
        post = slds.run_imm_multi(y, SIGMA_R, [T])[T]
        cands.append(dict(
            H=entropy(post[0]), post=post, T=T, sid=sid,
            truth_pos={h: x[T + h, :2].copy() for h in HORIZONS},
            truth_vel={h: x[T + h, 2:].copy() for h in HORIZONS}))
    return cands

# Filter candidates into low-high entropy bands, shuffle, cap at target
def stratify(cands, rng):
    out = {}
    for name, lo, hi in STRATA:
        pool = [c for c in cands if lo <= c["H"] < hi]
        rng.shuffle(pool)
        out[name] = pool[:TARGET_PER_STRATUM]
    return out

# Propagate all 3 arms under CRN for one origin
def score_origin(c, seed):
    post, T = c["post"], c["T"]
    truth_pos, truth_vel = c["truth_pos"], c["truth_vel"]
    si, sr = seed, seed + 1
    pit_rng = np.random.default_rng(seed + 2)  
    rolls = {}
    for arm in ARMS:
        xs, ms = R.init_particles(post, arm, N_PART, np.random.default_rng(si))
        rolls[arm] = R.oracle_rollout(xs, ms, T, HORIZONS,
                                      np.random.default_rng(sr))
    res = {}
    for h in HORIZONS:
        ypos = truth_pos[h]
        yvel = truth_vel[h]
        res[h] = {}
        for arm in ARMS:
            state = rolls[arm][h]               
            res[h][arm] = dict(
                crps=R.crps_position(state[:, :2], ypos),
                crps_vel=R.crps_velocity(state, yvel),
                es_pos=R.energy_score_position(state, ypos),
                es_vel=R.energy_score_velocity(state, yvel),
                cov=R.coverage_position(state[:, :2], ypos, LEVEL),
                shp=R.sharpness_position(state[:, :2], LEVEL),
                pit=R.pit_ranks_origin(state, ypos, yvel, pit_rng))
    return res

# Percentile bootstrap over origins
def paired_bootstrap(deltas, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(deltas)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(1)
    return d.mean(), np.quantile(means, [0.025, 0.975])

# Percentile bootstrap resampling whole sequences (clusters) instead of origins
def cluster_bootstrap(deltas, sids, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(deltas); s = np.asarray(sids)
    groups = {u: d[s == u] for u in np.unique(s)}
    keys = list(groups.values())
    means = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), size=len(keys))
        means[b] = np.concatenate([keys[i] for i in pick]).mean()
    return d.mean(), np.quantile(means, [0.025, 0.975])


if __name__ == "__main__":
    import time
    t0 = time.time()
    rng = np.random.default_rng(2025)
    cands = collect_origins(rng)
    strat = stratify(cands, rng)
    Hs = np.array([c["H"] for c in cands])

    print(f"sigma_r={SIGMA_R}  N_seq={N_SEQ}  N_part={N_PART}")
    print(f"pool {len(cands)}  entropy mean {Hs.mean():.3f} p90 {np.quantile(Hs,0.9):.3f}")

    for name, lo, hi in STRATA:
        print(f"  {name:>4}: {len(strat[name])} origins "
              f"({len({c['sid'] for c in strat[name]})} unique seqs)")

    results = {name: {h: {arm: {"crps": [], "cov": [], "shp": [],
                                "crps_vel": [],
                                "es_pos": [], "es_vel": [],
                                "pit": {coord: [] for coord in ("px","py","vx","vy")}}
                           for arm in ARMS}
                      for h in HORIZONS} for name, _, _ in STRATA}
    sids = {name: [] for name, _, _ in STRATA}

    ORDER = {name: i for i, (name, _, _) in enumerate(STRATA)}
    for name in results:
        for k, c in enumerate(strat[name]):
            r = score_origin(c, seed=10_000 * ORDER[name] + 13 * k)
            sids[name].append(c["sid"])
            for h in HORIZONS:
                for arm in ARMS:
                    results[name][h][arm]["crps"].append(r[h][arm]["crps"])
                    results[name][h][arm]["crps_vel"].append(r[h][arm]["crps_vel"])
                    results[name][h][arm]["es_pos"].append(r[h][arm]["es_pos"])
                    results[name][h][arm]["es_vel"].append(r[h][arm]["es_vel"])
                    results[name][h][arm]["cov"].append(r[h][arm]["cov"])
                    results[name][h][arm]["shp"].append(r[h][arm]["shp"])
                    for coord in ("px", "py", "vx", "vy"):
                        results[name][h][arm]["pit"][coord].append(r[h][arm]["pit"][coord])

    # main table: contrast mix - collapse 
    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'CRPS_mix':>9} {'CRPS_col':>9} {'dCRPS':>10} {'95% CI':>22} "
          f"{'cov_m':>6} {'cov_c':>6} {'shp_m':>7} {'shp_c':>7}")
    
    for name, lo, hi in STRATA:
        for h in HORIZONS:
            cm = results[name][h]["mix"]["crps"]
            cc = results[name][h]["collapse"]["crps"]
            d = [a - b for a, b in zip(cm, cc)]
            m, ci = paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(cm):>9.4f} {np.mean(cc):>9.4f} {m:>9.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}] "
                  f"{np.mean(results[name][h]['mix']['cov']):>6.2f} "
                  f"{np.mean(results[name][h]['collapse']['cov']):>6.2f} "
                  f"{np.mean(results[name][h]['mix']['shp']):>7.2f} "
                  f"{np.mean(results[name][h]['collapse']['shp']):>7.2f}")
    print(f"\n(* = 95% CI excludes 0.  Negative dCRPS => collapse hurts.)")

    # primary endpoint 
    hi_arm = results["high"][20]
    cm, cc, cf = (hi_arm["mix"]["crps"], hi_arm["collapse"]["crps"],
                  hi_arm["mix_coupled"]["crps"])
    d_state = [a - b for a, b in zip(cm, cc)]          # mix - collapse
    mn, ci_n = paired_bootstrap(d_state)
    mc, ci_c = cluster_bootstrap(d_state, sids["high"])
    print(f"\nPRIMARY ENDPOINT (high, H=20): cost of collapsing the STATE posterior")
    print(f"  mean dCRPS (mix - collapse) = {mn:.4f}   (n={len(d_state)})")
    print(f"  paired  95% CI [{ci_n[0]:.4f}, {ci_n[1]:.4f}]")
    print(f"  cluster 95% CI [{ci_c[0]:.4f}, {ci_c[1]:.4f}]")

    # decomposition via the third arm 
    d_couple = [a - b for a, b in zip(cf, cm)]         # mix_coupled - mix
    d_total  = [a - b for a, b in zip(cf, cc)]         # mix_coupled - collapse
    mco, ci_co = paired_bootstrap(d_couple)
    mto, ci_to = paired_bootstrap(d_total)
    print(f"\nDECOMPOSITION (high, H=20):")
    print(f"  state collapse   (mix - collapse)        = {mn:+.4f} "
          f"[{ci_n[0]:+.4f},{ci_n[1]:+.4f}]")
    print(f"  coupling loss    (mix_coupled - mix)     = {mco:+.4f} "
          f"[{ci_co[0]:+.4f},{ci_co[1]:+.4f}]")
    print(f"  total collapse   (mix_coupled - collapse)= {mto:+.4f} "
          f"[{ci_to[0]:+.4f},{ci_to[1]:+.4f}]")
    add = mn + mco
    print(f"  additivity check: state + coupling = {add:+.4f}  vs  total = {mto:+.4f}"
          f"  (diff {abs(add-mto):.4f})")

    # sharpness & calibration of the state collapse
    sm = hi_arm["mix"]["shp"]; sc = hi_arm["collapse"]["shp"]
    dshp = [a - b for a, b in zip(sm, sc)]
    msh, ci_sh = paired_bootstrap(dshp)
    vm = hi_arm["mix"]["cov"]; vc = hi_arm["collapse"]["cov"]
    dev = [abs(a - LEVEL) - abs(b - LEVEL) for a, b in zip(vm, vc)]
    mdev, ci_dev = paired_bootstrap(dev)
    print(f"\nSECONDARY (high, H=20), state collapse mix - collapse:")
    print(f"  sharpness     = {msh:+.4f} [{ci_sh[0]:+.4f},{ci_sh[1]:+.4f}]")
    print(f"  calib. dev.   = {mdev:+.4f} [{ci_dev[0]:+.4f},{ci_dev[1]:+.4f}]")
    print(f"\nelapsed {time.time()-t0:.1f}s")

    # velocity CRPS table
    print(f"\n--- VELOCITY CRPS (mix - collapse, same structure as position) ---")
    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'vCRPS_mix':>10} {'vCRPS_col':>10} {'dvCRPS':>10} {'95% CI':>22}")
    for name, lo, hi in STRATA:
        for h in HORIZONS:
            cm = results[name][h]["mix"]["crps_vel"]
            cc = results[name][h]["collapse"]["crps_vel"]
            d = [a - b for a, b in zip(cm, cc)]
            m, ci = paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(cm):>10.4f} {np.mean(cc):>10.4f} {m:>9.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}]")
    print(f"(* = 95% CI excludes 0.  Negative dvCRPS => collapse hurts in velocity.)")

    # PIT rank histograms 
    print(f"\n--- PIT RANK HISTOGRAMS (10 bins, uniform = calibrated) ---")
    print(f"Flat histogram => well-calibrated. U-shape => under-dispersed.")
    for name, lo, hi in STRATA:
        for h in HORIZONS:
            for arm in ("mix_coupled", "collapse"):
                for coord in ("px", "py", "vx", "vy"):
                    ranks = results[name][h][arm]["pit"][coord]
                    _, freq = R.pit_histogram(ranks, N_PART, n_bins=10)
                    bar = " ".join(f"{f:.2f}" for f in freq)
                    print(f"  {name:>4} h={h:>2} {arm:>12} {coord}: [{bar}]")

    # energy score 
    print(f"\n--- ENERGY SCORE (optional; proposal excluded from primary endpoints) ---")
    print(f"ES is CRPS generalised to joint (px,py) or (vx,vy). "
          f"Negative dES => collapse hurts.")
    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'ES_pos_mix':>11} {'ES_pos_col':>11} {'dES_pos':>9} {'95% CI':>22}")
    for name, lo, hi in STRATA:
        for h in HORIZONS:
            em = results[name][h]["mix"]["es_pos"]
            ec = results[name][h]["collapse"]["es_pos"]
            d  = [a - b for a, b in zip(em, ec)]
            mv, ci = paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(em):>11.4f} {np.mean(ec):>11.4f} {mv:>8.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}]")
    print(f"\n{'stratum':>6} {'n':>4} {'H':>4} "
          f"{'ES_vel_mix':>11} {'ES_vel_col':>11} {'dES_vel':>9} {'95% CI':>22}")
    for name, lo, hi in STRATA:
        for h in HORIZONS:
            em = results[name][h]["mix"]["es_vel"]
            ec = results[name][h]["collapse"]["es_vel"]
            d  = [a - b for a, b in zip(em, ec)]
            mv, ci = paired_bootstrap(d)
            sig = "*" if (ci[1] < 0 or ci[0] > 0) else " "
            print(f"{name:>6} {len(d):>4} {h:>4} "
                  f"{np.mean(em):>11.4f} {np.mean(ec):>11.4f} {mv:>8.4f}{sig} "
                  f"[{ci[0]:>8.4f},{ci[1]:>8.4f}]")





