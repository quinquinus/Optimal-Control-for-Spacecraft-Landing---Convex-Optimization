"""Q5 guidance SOCP (self-contained: depends only on cvxpy, numpy and lander.params).

Lossless-convexified, minimum-fuel planar landing problem towards an approach gate, compiled once (DPP):
  variables  r (N+1,2), v (N+1,2), z = ln m (N+1), u = T/m (N,2), sigma = Gamma/m (N)
  dynamics   ZOH, exact for constant u and drift; acc_k = u_k + g + (shear/10) y_k e_x  (shear: y held on the interval)
  thrust     ||u_k|| <= sigma_k (lossless relaxation),
             a1_k (1 - dz + dz^2/2) <= sigma_k <= a2_k (1 - dz)   (conservative Taylor bounds of rho e^{-z})
             with a1 = lo_margin * rho1 e^{-z0}, a2 = thrust_frac * rho2 e^{-z0} (reserves for the feedback loop)
  tilt       u_y >= cos(theta_max) sigma                                                   (SOC, exact)
  gate       y_N = y_gate, v_N = (0, -v_gate), |x_N| <= x_tol
Q5 extensions (all convex):
  hazards    sos=True (default of the controller): the halfspace n_{k+1}^T r(t) >= b_{k+1} holds on the WHOLE interval
             [t_k, t_k+1], certified by a sum-of-squares (Lukacs) certificate: r(t) is quadratic in tau, and
             p(tau) = c0 + c1 tau + c2 tau^2 >= 0 on [0, 1]  <=>  p = sigma0 + tau (1 - tau) lam, sigma0 SOS, lam >= 0
             <=>  ||(c1 - lam, c0 - c2 - lam)|| <= c0 + c2 + lam, lam >= 0   (a 3-dim second-order cone: still an SOCP).
             sos=False: n_jk^T r_k >= b_jk - nu_jk and n_jk^T r_{k+1} >= b_jk - nu'_jk at the nodes only (sos_chord adds
             this chord constraint on top of the SOS certificate). l1 slack, exact penalty.
  slew       |u_{x,k+1} - u_{x,k}| <= du                       (rotation rate of the body, linear)
  vx final   |v_{x,k}| <= vxmax_k                              (lateral speed bound on the last nodes, linear)
  envelope   -v_{y,k} <= e0 + e1 (y_k - y_gate)                 (descent-rate envelope, linear)
  map        x_lo <= x_k <= x_hi, y_k <= y_max + zeta_k (soft ceiling, never makes a replan infeasible)
"""
from dataclasses import dataclass
import numpy as np
import cvxpy as cp

from lander.params import P as PARAMS


@dataclass
class Sol:
    tgo: float
    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    z: np.ndarray
    u: np.ndarray
    sigma: np.ndarray
    fuel: float        # kg
    fuel_s: float      # seconds of full thrust
    slack: float       # total hazard slack

    @property
    def relaxation_gap(self):
        return self.sigma - np.linalg.norm(self.u, axis=1)


class GateSOCP:
    def __init__(self, p=PARAMS, N=20, g=-10.0, theta_max_deg=25.0, gamma_deg=5.0, thrust_frac=0.9,
                 lo_margin=1.0, y_gate=0.35, v_gate=1.2, x_tol=0.15, shear=0.0, n_obs=0, w_slack=1e3,
                 map_limits=None, slew=True, vx_final=True, envelope=True, x_target=0.0, sos=False, sos_chord=False):
        self.p, self.N, self.g = p, N, g
        self.thrust_frac, self.lo_margin = thrust_frac, lo_margin
        self.r = r = cp.Variable((N + 1, 2), name="r")
        self.v = v = cp.Variable((N + 1, 2), name="v")
        self.z = z = cp.Variable(N + 1, name="z")
        self.u = u = cp.Variable((N, 2), name="u")
        self.s = s = cp.Variable(N, name="sigma")
        dz = cp.Variable(N, name="dz")

        self.x0 = cp.Parameter(4, name="x0")
        self.zinit = cp.Parameter(name="zinit")
        self.dt = cp.Parameter(nonneg=True, name="dt")
        self.dt2 = cp.Parameter(nonneg=True, name="dt2")
        self.adt = cp.Parameter(nonneg=True, name="alpha_dt")
        self.z0 = cp.Parameter(N, name="z0")
        self.a1 = cp.Parameter(N, nonneg=True, name="a1")
        self.a2 = cp.Parameter(N, nonneg=True, name="a2")
        self.zlo = cp.Parameter(N + 1, name="zlo")
        self.zhi = cp.Parameter(N + 1, name="zhi")
        self.tg = cp.Parameter(nonneg=True, name="tan_gamma", value=np.tan(np.radians(gamma_deg)))
        self.dvx = cp.Parameter(N, name="dvx", value=np.zeros(N))
        self.dpx = cp.Parameter(N, name="dpx", value=np.zeros(N))

        e1 = np.array([[1.0, 0.0]])
        gy = np.zeros((N, 2)); gy[:, 1] = g
        acc = u + gy
        if shear:
            acc = acc + cp.reshape((shear / 10.0) * r[:-1, 1], (N, 1), order="C") @ e1
        drift_v = cp.reshape(self.dvx, (N, 1), order="C") @ e1
        drift_r = cp.reshape(self.dpx, (N, 1), order="C") @ e1
        cons = [
            z[0] == self.zinit, r[0, :] == self.x0[:2], v[0, :] == self.x0[2:],
            v[1:] == v[:-1] + self.dt * acc + drift_v,
            r[1:] == r[:-1] + self.dt * v[:-1] + 0.5 * self.dt2 * acc + drift_r,
            z[1:] == z[:-1] - self.adt * s,
            cp.norm(u, 2, axis=1) <= s,
            dz == z[:-1] - self.z0,
            cp.multiply(self.a1, 1 - dz + 0.5 * cp.square(dz)) <= s,
            s <= cp.multiply(self.a2, 1 - dz),
            z >= self.zlo, z <= self.zhi, z[N] >= np.log(p.m_dry),
            u[:, 1] >= np.cos(np.radians(theta_max_deg)) * s,
        ]
        dx, dy = r[1:, 0] - r[N, 0], r[1:, 1] - r[N, 1]
        cons += [dy >= self.tg * dx, dy >= -self.tg * dx]                          # (shallow) glide slope
        cons += [r[N, 1] == y_gate, v[N, 0] == 0.0, v[N, 1] == -v_gate, cp.abs(r[N, 0] - x_target) <= x_tol]
        fuel = self.dt * cp.sum(s)
        obj = fuel

        self.H = [cp.Parameter((N + 1, 2), name=f"H{j}") for j in range(n_obs)]
        self.b = [cp.Parameter(N + 1, name=f"b{j}") for j in range(n_obs)]
        self.sos = sos
        self.Hv, self.Ha, self.hd = [], [], []
        slack = []
        for j, (H, b) in enumerate(zip(self.H, self.b)):
            if not sos:
                nu1, nu2 = cp.Variable(N, nonneg=True), cp.Variable(N - 1, nonneg=True)
                cons += [cp.sum(cp.multiply(H[1:], r[1:]), axis=1) >= b[1:] - nu1,       # node k
                         cp.sum(cp.multiply(H[1:N], r[2:]), axis=1) >= b[1:N] - nu2]      # node k+1 (whole chord)
                slack += [cp.sum(nu1), cp.sum(nu2)]
                continue
            # Sum-of-squares certificate of the halfspace on the WHOLE interval k (continuous time):
            # on [t_k, t_k+1], r(tau) = r_k + tau dt v_k + tau^2 (dt^2/2 acc_k + drift_r_k), tau in [0, 1], so
            # p(tau) = n.r(tau) - b + nu = c0 + c1 tau + c2 tau^2 >= 0 on [0, 1]
            #   <=> p = sigma0 + tau (1 - tau) lam,  sigma0 SOS of degree 2 (Gram matrix Q >= 0), lam >= 0  (Lukacs)
            # Q = [[c0, (c1 - lam)/2], [(c1 - lam)/2, c2 + lam]] >= 0  <=>  ||(c1 - lam, c0 - c2 - lam)|| <= c0 + c2 + lam
            Hv = cp.Parameter((N, 2), name=f"Hv{j}")        # dt * n_{k+1}
            Ha = cp.Parameter((N, 2), name=f"Ha{j}")        # dt^2/2 * n_{k+1}
            hd = cp.Parameter(N, name=f"hd{j}")             # n_{k+1,x} * drift_r_k
            self.Hv.append(Hv); self.Ha.append(Ha); self.hd.append(hd)
            nu, lam = cp.Variable(N, nonneg=True), cp.Variable(N, nonneg=True)
            c0 = cp.sum(cp.multiply(H[1:], r[:-1]), axis=1) - b[1:] + nu
            c1 = cp.sum(cp.multiply(Hv, v[:-1]), axis=1)
            c2 = cp.sum(cp.multiply(Ha, acc), axis=1) + hd
            cons += [cp.SOC(c0 + c2 + lam, cp.vstack([c1 - lam, c0 - c2 - lam]), axis=0)]
            slack += [cp.sum(nu)]
            if sos_chord:                    # extra (conservative) margin: node k+1 also in the halfspace of node k
                nu2 = cp.Variable(N - 1, nonneg=True)
                cons += [cp.sum(cp.multiply(H[1:N], r[2:]), axis=1) >= b[1:N] - nu2]
                slack += [cp.sum(nu2)]
        self.slack = cp.sum(cp.hstack(slack)) if slack else cp.Constant(0.0)
        obj = obj + w_slack * self.slack

        self.has_slew, self.has_vx, self.has_env = slew, vx_final, envelope
        if slew:
            self.du = cp.Parameter(nonneg=True, name="du", value=100.0)
            cons += [cp.abs(u[1:, 0] - u[:-1, 0]) <= self.du]
        if vx_final:
            self.vxmax = cp.Parameter(N + 1, nonneg=True, name="vxmax", value=np.full(N + 1, 100.0))
            cons += [cp.abs(v[:, 0]) <= self.vxmax]
        if envelope:
            self.e0 = cp.Parameter(nonneg=True, name="e0", value=100.0)
            self.e1 = cp.Parameter(nonneg=True, name="e1", value=0.0)
            cons += [-v[1:, 1] <= self.e0 + self.e1 * (r[1:, 1] - y_gate)]
        self.map_nom = None
        if map_limits is not None:
            (xlo, xhi), ymax = map_limits
            self.map_nom = (xlo, xhi, ymax)
            self.xlo = cp.Parameter(name="xlo", value=xlo)
            self.xhi = cp.Parameter(name="xhi", value=xhi)
            self.ymax = cp.Parameter(name="ymax", value=ymax)
            zmap = cp.Variable(N, nonneg=True)
            cons += [r[1:, 0] >= self.xlo, r[1:, 0] <= self.xhi, r[1:, 1] <= self.ymax + zmap]
            obj = obj + 100.0 * cp.sum(zmap)
        self.prob = cp.Problem(cp.Minimize(obj), cons)
        assert self.prob.is_dcp(dpp=True)

    def set_time(self, tgo, m0, allow_off):
        p, N = self.p, self.N
        dt = tgo / N
        t = np.arange(N + 1) * dt
        rho1, rho2 = self.lo_margin * p.rho1, self.thrust_frac * p.rho2
        self.dt.value, self.dt2.value, self.adt.value = dt, dt * dt, p.alpha * dt
        m_low = np.maximum(m0 - p.alpha * rho2 * t, 1e-6)
        m_high = m0 - p.alpha * rho1 * t
        self.z0.value = np.log(m_low[:N])
        self.a1.value = rho1 * np.exp(-self.z0.value)
        self.a2.value = rho2 * np.exp(-self.z0.value)
        self.zlo.value = np.log(m_low)
        self.zhi.value = np.log(m_high)
        self.zinit.value = np.log(m0)
        if allow_off:                       # engine may be off: thrust set {0} U [rho1, rho2] relaxed to [0, rho2]
            self.a1.value = np.zeros(N)
            self.zhi.value = np.full(N + 1, np.log(m0))
        return t

    def solve(self, x0, tgo, m0, wind=None, halfspaces=None, allow_off=False):
        N = self.N
        t = self.set_time(tgo, m0, allow_off)
        dt = tgo / N
        x0 = np.asarray(x0, float)
        self.x0.value = x0
        w = np.zeros(N) if wind is None else np.asarray(wind, float)
        self.dvx.value, self.dpx.value = dt * w, 0.5 * dt * dt * w
        for j, (Hm, bm) in enumerate(halfspaces or []):
            self.H[j].value, self.b[j].value = Hm, bm
            if self.sos:
                n = Hm[1:]
                self.Hv[j].value = dt * n
                self.Ha[j].value = 0.5 * dt * dt * n
                self.hd[j].value = n[:, 0] * self.dpx.value
        if self.map_nom is not None:        # never make the current state infeasible w.r.t. the side limits
            xlo, xhi, ymax = self.map_nom
            self.xlo.value = min(xlo, x0[0] + min(x0[2], 0.0) * 0.3 - 0.05)
            self.xhi.value = max(xhi, x0[0] + max(x0[2], 0.0) * 0.3 + 0.05)
            self.ymax.value = ymax
        try:
            self.prob.solve(solver=cp.CLARABEL)
        except Exception:
            return None
        if self.prob.status not in ("optimal", "optimal_inaccurate") or self.z.value is None:
            return None
        z = self.z.value
        fuel_kg = float(np.exp(z[0]) - np.exp(z[-1]))
        return Sol(tgo, t, self.r.value.copy(), self.v.value.copy(), z.copy(), self.u.value.copy(),
                   self.s.value.copy(), fuel_kg, fuel_kg / (self.p.alpha * self.p.F),
                   float(self.slack.value) if self.H else 0.0)
