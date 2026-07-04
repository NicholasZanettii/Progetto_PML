import numpy as np

# Fixed benchmark parameters

DT = 1.0
N_MODES = 3
F_DIAG = np.array([1.0, 0.9, 1.0])          # F_m = f_m * I_2
SIGMA = np.array([0.02, 0.05, 0.05])        # Sigma_m = sigma_m^2 * I_2
A_F = 0.15                                  # forcing amplitude
OMEGA = 2.0 * np.pi / 40.0                  # forcing angular freq
PI_DIAG, PI_OFF = 0.95, 0.025               # transition matrix
H_OBS = np.array([[1.0, 0, 0, 0],
                  [0, 1.0, 0, 0]])

PI = np.full((N_MODES, N_MODES), PI_OFF)
np.fill_diagonal(PI, PI_DIAG)               # rows sum to 0.95 + 2*0.025 = 1

# State transition matrix A for a given mode
def _A(mode):
    f = F_DIAG[mode]
    return np.array([[1.0, 0, DT, 0],
                     [0, 1.0, 0, DT],
                     [0, 0, f, 0],
                     [0, 0, 0, f]])

# Process noise covariance Q for a given mode 
def _Q(mode):
    s2 = SIGMA[mode] ** 2
    return np.diag([0.0, 0.0, s2, s2])

# forcing vector
def forcing_u(t):
    return A_F * np.array([np.sin(OMEGA * t), np.cos(OMEGA * t)])

# Simulate one true trajectory of length T+1
def simulate(T, rng):
    modes = np.empty(T + 1, dtype=int)
    x = np.empty((T + 1, 4))
    modes[0] = rng.integers(N_MODES)
    v0 = rng.normal(0.0, 0.5, size=2)
    x[0] = np.array([0.0, 0.0, v0[0], v0[1]])

    for t in range(T):
        m = modes[t]
        c = np.zeros(4)
        if m == 2:                         
            c[2:] = forcing_u(t)
        w = np.zeros(4)
        w[2:] = rng.normal(0.0, SIGMA[m], size=2)
        x[t + 1] = _A(m) @ x[t] + c + w
        modes[t + 1] = rng.choice(N_MODES, p=PI[m])

    return modes, x

# Add Gaussian observation noise (sigma_r) to the true position
def observe(x, sigma_r, rng):
    pos = x[:, :2]
    return pos + rng.normal(0.0, sigma_r, size=pos.shape)



# Build the IMM as 3 per-mode Kalman filters
def _build_imm(sigma_r):
    from filterpy.kalman import IMMEstimator, KalmanFilter
    R = (sigma_r ** 2) * np.eye(2)
    B3 = np.array([[0.0, 0], [0, 0], [1.0, 0], [0, 1.0]])
    B0 = np.zeros((4, 2))
    filters = []
    for m in range(N_MODES):
        kf = KalmanFilter(dim_x=4, dim_z=2)
        kf.F = _A(m)
        kf.Q = _Q(m)
        kf.H = H_OBS.copy()
        kf.R = R.copy()
        kf.B = B3 if m == 2 else B0
        kf.x = np.zeros(4)
        kf.P = np.diag([1.0, 1.0, 0.5, 0.5])   
        filters.append(kf)
    mu0 = np.full(N_MODES, 1.0 / N_MODES)       
    return IMMEstimator(filters, mu0, PI)

# Run the IMM over a full observation sequence
def run_imm(y, sigma_r):
    imm = _build_imm(sigma_r)
    Tn = y.shape[0] - 1
    mu_trace = np.empty((Tn + 1, N_MODES))
    imm.update(y[0])
    mu_trace[0] = imm.mu.copy()

    for t in range(1, Tn + 1):
        imm.predict(u=forcing_u(t - 1))     # predict t-1 so t uses forcing(t-1)
        imm.update(y[t])
        mu_trace[t] = imm.mu.copy()

    x_hat = np.array([f.x.copy() for f in imm.filters])
    P_hat = np.array([f.P.copy() for f in imm.filters])
    
    return imm.mu.copy(), x_hat, P_hat, imm.x.copy(), imm.P.copy(), mu_trace


# Same IMM run, snapshot the posterior at multiple chosen origins in one pass
def run_imm_multi(y, sigma_r, origins):
    imm = _build_imm(sigma_r)
    want = sorted(int(o) for o in origins)
    out = {}
    imm.update(y[0])

    if want and want[0] == 0:
        out[0] = (imm.mu.copy(),
                  np.array([f.x.copy() for f in imm.filters]),
                  np.array([f.P.copy() for f in imm.filters]),
                  imm.x.copy(), imm.P.copy())
        
    Tmax = max(want)
    wset = set(want)

    for t in range(1, Tmax + 1):
        imm.predict(u=forcing_u(t - 1))
        imm.update(y[t])
        if t in wset:
            out[t] = (imm.mu.copy(),
                      np.array([f.x.copy() for f in imm.filters]),
                      np.array([f.P.copy() for f in imm.filters]),
                      imm.x.copy(), imm.P.copy())
            
    return out

