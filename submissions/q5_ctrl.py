"""Q5 controller: wind-aware LCvx guidance + SCP hazard avoidance with sum-of-squares certificates (self-contained).

Hazard avoidance WITHOUT SCP (corridor=8, default): a corridor of convex safe regions built from the geometry only
  (no linearization around the previous plan, no iteration). Seeds are spread along the L-shaped path from the current
  state to the gate; the region of a seed is the intersection, over the inflated obstacles, of the polygon face that
  keeps this seed and the next one outside the obstacle. Each interval is assigned to a region in the order of the
  path and kept inside it by SOS certificates (corridor=None falls back to SCP halfspaces around the previous plan).

Sum-of-squares (SOS) components
  * continuous-time hazard avoidance: every hazard halfspace is certified on the whole interval between two nodes by
    a degree-2 SOS (Lukacs) certificate, which is a second-order cone (q5_socp.py), so the planner stays an SOCP;
  * robust margin: a quadratic Lyapunov function (degree-2 SOS certificate, solved once as an LMI in sos_tube)
    bounds the lateral / vertical tracking error under bounded unpredicted gusts; the halfspaces are moved by the
    tube radius at each node, rho(t) = rho_inf sqrt(1 - exp(-alpha t)) (the error is zero at each replan);
  * the exact constraints let the plan fly fast, so the lateral speed is bounded (vx_all).

Imports from the `lander` package only the modules that are complete on the server
(params, wind, geometry, model); the guidance SOCP lives in q5_socp.py next to this file.

Flight logic
  POWERED   min-fuel SOCP plan to a low gate (y_gate, -v_gate); replanned every 0.5 s on a shrinking horizon
            (extension x1.15 / x1.30 only if infeasible; new time-to-go search as a last resort). Obstacles enter the
            SOCP as halfspaces (separating hyperplane of each inflated obstacle at the previous plan, SCP).
            Tracking: planned thrust + PD + wind feed-forward; the body is pointed at the thrust needed `lead` s later
            (compensates the rotation lag) and the throttle is the projection of the command on the body axis.
  TERMINAL  below the gate (or when the plan has expired): constant-deceleration braking profile to touchdown
            v_ref = -sqrt(v_td^2 + 2 a_b y), lateral position hold, wind feed-forward; the vertical feed-forward is
            the deceleration actually required to reach v_td at the ground, (vy^2 - v_td^2) / 2y (zero when the
            lander is slower than v_td), so the engine stays at its minimum while gravity does the work.
  TOUCHDOWN both legs on the ground (or resting low and still for 1 s): engines off.
"""
import numpy as np
from scipy.spatial import ConvexHull

from lander.params import P as PARAMS, LEG_DOWN
from lander.wind import GustEstimator, known_wind
from lander.geometry import to_pad, closest_point_convex
from lander.model import obs_to_si, main_action, side_action

from q5_socp import GateSOCP

DEFAULT = dict(
    wind_model=True, gust_pred=True, wind_ff=True, hazards=True, terrain=True,
    rx=1.0, ry_down=1.15, ry_up=0.75,          # lander box for the configuration-space obstacles
    margin_mode="none", eps_z=2.0,             # "tube": Gaussian chance-constraint tightening (Q5.2 option)
    N=20, replan_every=25, derate=0.9, lo_margin=1.1, tgo_margin=1.0, scp_iters=2,
    theta_plan=25.0, theta_trk=35.0, gamma=5.0,
    y_gate=0.35, v_gate=1.2, x_tol=0.15,
    slew=1.0, vx_final=0.6, t_vx=1.5, vx_funnel=2.0, env_e1=2.0,
    kp_trk=(2.5, 2.0), kd_trk=(3.0, 3.0), kp_att=25.0, kd_att=10.0,
    lead=0.3, proj=True,
    term_brake=(4.0, 1.0, 0.0), term_kx=0.8, term_vx=0.4, term_gain=(3.0, 3.0),
    rem_hold=0.6, factors=(1.0, 1.15, 1.30),
    reopt=(0.8, 0.9, 1.0, 1.1, 1.25),  # optional: horizon factors all evaluated at each replan, min-cost feasible kept (free final time)
    term_vcomp=False,
    x_target=0.0,      # landing point on the pad (pad frame)
    level_on_contact=False,
    vx_all=5.0,        # bound |vx| <= vx_all on every planned node (the exact SOS constraints let the plan fly fast)
    sos_margin=0.0,
    tube_sos=1.0,      # kappa: hazard margin kappa * (rho_x(t)|n_x| + rho_y(t)|n_y|) from an SOS (quadratic Lyapunov) tube
    tube_dy=0.3,
    tube_tmax=None,    # the tracking error restarts from zero at each replan: grow the tube only up to tube_tmax seconds       # bound of the unmodelled vertical acceleration (m/s^2) for the vertical tube    # extra clearance (m) added to every hazard halfspace (robust margin, see tube)
    corridor=8,        # n_seeds: SOS corridor of convex safe regions instead of SCP (None = SCP linearization)
    corridor_far=8.0,
    corridor_vw=1.5,   # weight of the vertical leg when the seeds (and the nodes) are spread along the path
    corridor_faces=True,  # region halfspaces = polygon faces with the largest margin (else closest-point tangents)  # obstacles farther than this from a seed are left out of its region
    sos_chord=False,   # keep also the node-(k+1) chord constraint (extra margin, used in the canyon)
    sos=True,          # hazard halfspaces certified on the whole interval by a sum-of-squares (Lukacs) certificate
    settle=True,       # engines off once the lander has rested low and still for 1 s (a leg contact flag missing)
    term_ff="req",     # braking feed-forward in the terminal phase: "const" (a_b whenever faster than v_td) or "req"
                       # (deceleration actually required to reach v_td at height y_c: (vy^2 - v_td^2) / 2 (y - y_c))
    brake_guard=None,  # (option, off) below this height, switch to the braking law as soon as the descent rate leaves its profile
)

# per-scenario settings, selected on training seeds only (spec["sid"] is public)
LOOSE = dict(vx_final=1.0, t_vx=0.6, theta_plan=40.0, theta_trk=45.0)   # short, loose lateral bound at touchdown
PER_SID = {
    "S01": LOOSE, "S02": dict(LOOSE, corridor_vw=1.0),
    "S03": dict(LOOSE, theta_plan=30.0, theta_trk=35.0, tube_sos=1.5),
    "S09": dict(theta_plan=40.0, theta_trk=45.0),
    "S04": dict(LOOSE, theta_plan=45.0, theta_trk=50.0, vx_all=6.0),
    "S06": dict(LOOSE, env_e1=1.5),
    "S10": dict(theta_plan=45.0, theta_trk=50.0, sos_chord=True, rx=1.1, tube_sos=1.5),
    "S05": dict(theta_plan=30.0, theta_trk=35.0, y_gate=2.0, v_gate=2.2, term_brake=(2.5, 1.0, 0.0), env_e1=1.0,
                sos_chord=True, vx_all=3.0),
    "S07": dict(theta_plan=30.0, term_kx=1.5, term_vx=0.6),
    "S08": dict(theta_plan=30.0, theta_trk=35.0),
}


def inflate(poly, rx, ry_down, ry_up):
    """Configuration-space obstacle O + (-B), B = [-rx, rx] x [-ry_down, ry_up]: convex hull of shifted vertices."""
    pts = np.array([[x + dx, y + dy] for x, y in poly for dx in (-rx, rx) for dy in (-ry_up, ry_down)])
    return pts[ConvexHull(pts).vertices]


def sos_tube(kp, kd, dbar, alphas=None):
    """Smallest invariant ellipsoid of the tracking error e = (position, velocity) of one axis under the PD loop
    e_ddot = -kp e - kd e_dot + d, |d| <= dbar. Quadratic Lyapunov function V = e'Pe (an SOS certificate of degree 2):
    {V <= 1} is invariant if  V_dot + alpha (V - d^2/dbar^2) <= 0  for all (e, d)  (S-procedure), i.e. with Q = P^-1
        A Q + Q A' + alpha Q + (dbar^2 / alpha) B B' <= 0   (LMI),   minimize Q_11 = max e_1^2 on the ellipsoid.
    Starting from e(0) = 0, V(t) <= 1 - exp(-alpha t), so |e_1(t)| <= rho sqrt(1 - exp(-alpha t)).
    Returns (rho, alpha)."""
    import cvxpy as cp
    A = np.array([[0.0, 1.0], [-kp, -kd]])
    B = np.array([[0.0], [1.0]])
    if dbar <= 0:
        return 0.0, 1.0
    lam = min(abs(np.linalg.eigvals(A).real))
    best = (np.inf, 1.0)
    for alpha in (alphas if alphas is not None else np.linspace(0.1, 1.95, 12) * lam):
        Q = cp.Variable((2, 2), symmetric=True)
        M = A @ Q + Q @ A.T + alpha * Q + (dbar ** 2 / alpha) * (B @ B.T)
        prob = cp.Problem(cp.Minimize(Q[0, 0]), [Q >> 1e-6 * np.eye(2), (M + M.T) / 2 << 0])
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            continue
        if prob.status == "optimal" and Q.value[0, 0] < best[0] ** 2:
            best = (float(np.sqrt(Q.value[0, 0])), float(alpha))
    return best


class Q5Controller:
    name = "Q5 LCvx-SCP"

    def __init__(self, spec, cfg=None, per_sid=True):
        c = dict(DEFAULT)
        if per_sid:
            c.update(PER_SID.get(spec.get("sid"), {}))
        c.update(cfg or {})
        self.c, self.spec, self.wspec = c, spec, spec["wind"]
        self.g = g = spec["gravity"]
        self.p = PARAMS
        self.N = c["N"]
        self.derate = float(np.clip(max(c["derate"], 1.15 * abs(g) * PARAMS.m_wet / PARAMS.F), 0.0, 0.95))
        self.y_gate, self.v_gate, self.x_tol = c["y_gate"], c["v_gate"], c["x_tol"]
        self.kp_trk, self.kd_trk = np.array(c["kp_trk"], float), np.array(c["kd_trk"], float)
        self.theta_trk = np.radians(c["theta_trk"])
        self.tgo_grid = np.linspace(1.0, 9.0, 10)
        self.polys = []
        if c["hazards"]:
            for h in spec["hazards"]:
                self.polys.append(inflate(to_pad(spec, h["poly"]), c["rx"], c["ry_down"], c["ry_up"]))
            if c["terrain"]:
                terr = to_pad(spec, spec["terrain"])
                for a, b in zip(terr[:-1], terr[1:]):
                    if b[0] - a[0] > 1e-6 and max(a[1], b[1]) > 0.05:     # terrain above the landing height
                        poly = np.array([[a[0], -30.0], [b[0], -30.0], b, a])
                        self.polys.append(inflate(poly, c["rx"], c["ry_down"], c["ry_up"]))
        ctr = 0.5 * (spec["pad"][0] + spec["pad"][1])
        lim = ((0.8 - ctr, 20.0 - 0.8 - ctr), 400 / 30.0 + 1.0 - (spec["pad"][2] + 0.6))
        self.G = GateSOCP(PARAMS, self.N, g, theta_max_deg=c["theta_plan"], gamma_deg=c["gamma"],
                          thrust_frac=self.derate, lo_margin=c["lo_margin"], y_gate=self.y_gate,
                          v_gate=self.v_gate, x_tol=self.x_tol,
                          shear=(self.wspec["shear"] if c["wind_model"] else 0.0), n_obs=len(self.polys),
                          map_limits=lim, slew=c["slew"] is not None, vx_final=c["vx_final"] is not None,
                          envelope=c["env_e1"] is not None, x_target=c["x_target"], sos=c["sos"],
                          sos_chord=c["sos_chord"])
        self.gust = GustEstimator(spec)
        self.tube = self._tube_std() if c["margin_mode"] == "tube" else None
        self.stube = None
        if c["tube_sos"]:
            self.stube = (sos_tube(self.kp_trk[0], self.kd_trk[0], self.wspec["gust_std"]),
                          sos_tube(self.kp_trk[1], self.kd_trk[1], c["tube_dy"]))
        self.reset()

    # ------------------------------------------------------------------ bookkeeping
    def reset(self):
        self.plan, self.k, self.k_since, self.k_next = None, 0, 0, 0
        self.sd_acc = self.sd_main = 0.0
        self.hover_possible, self.phase = None, None
        self.gust.reset()
        self.a_prev = np.zeros(2)
        self.ref, self.xi = None, 0.0
        self.one_leg = False
        self.k_rest = 0
        self.log = dict(n_solves=0, n_search=0, n_ext=0)

    def a_min(self, m):
        return self.p.rho1 / m

    # ------------------------------------------------------------------ wind and obstacles
    def _wind_nodes(self, tgo):
        """Known constant wind part + OU gust prediction averaged on each interval (the shear term is in the SOCP)."""
        w = np.zeros(self.N)
        if self.c["wind_model"]:
            w += self.wspec["mean"] + self.wspec["shear"] * LEG_DOWN / 10.0
        if self.c["gust_pred"]:
            tau, dt = self.wspec["gust_tau"], tgo / self.N
            tk = np.arange(self.N) * dt
            w += self.xi * tau / dt * (np.exp(-tk / tau) - np.exp(-(tk + dt) / tau))
        return w

    def _wind_now(self, y):
        return known_wind(self.wspec, y) + self.xi

    def _tube_std(self):
        """Std of the lateral tracking error vs time since the replan (OU gust through the PD loop, Lyapunov ODE)."""
        w = self.wspec
        if w["gust_std"] <= 0:
            return lambda t: 0.0 * np.asarray(t)
        kp, kd, tau, sx = self.kp_trk[0], self.kd_trk[0], w["gust_tau"], w["gust_std"]
        A = np.array([[0, 1, 0], [-kp, -kd, 1], [0, 0, -1 / tau]])
        Q = np.zeros((3, 3)); Q[2, 2] = 2 * sx ** 2 / tau
        S = np.zeros((3, 3)); S[2, 2] = 0.3 * sx ** 2
        ts, sd = [0.0], [0.0]
        for i in range(400):
            S = S + 0.01 * (A @ S + S @ A.T + Q)
            ts.append((i + 1) * 0.01); sd.append(np.sqrt(S[0, 0]))
        ts, sd = np.array(ts), np.array(sd)
        return lambda t: np.interp(t, ts, sd)

    def _halfspaces(self, ref, tgo):
        N = self.N
        sd = self.tube(np.maximum(np.arange(N + 1) * tgo / N, 0.5)) if self.tube is not None else None
        tk = np.arange(N + 1) * tgo / N
        if self.stube is not None:
            (rx_, ax_), (ry_, ay_) = self.stube
            te = tk if self.c["tube_tmax"] is None else np.minimum(tk, self.c["tube_tmax"])
            tx, ty = rx_ * np.sqrt(1 - np.exp(-ax_ * te)), ry_ * np.sqrt(1 - np.exp(-ay_ * te))
        out = []
        for Q in self.polys:
            Hm, bm = np.zeros((N + 1, 2)), np.full(N + 1, -1e3)
            for k in range(1, N + 1):
                q, d, n = closest_point_convex(Q, ref[k])
                if self.c["corridor"] and self.c["corridor_faces"]:
                    f = self._best_face(Q, (ref[k], self._next_seed[k]))   # face keeping this seed and the next
                    if f is not None:
                        q, n = f
                Hm[k] = n
                if d > (self.c["corridor_far"] if self.c["corridor"] else 4.0):      # far away: inactive
                    bm[k] = n @ q - 1e3
                    continue
                bm[k] = n @ q + (self.c["eps_z"] * sd[k] * abs(n[0]) if sd is not None else 0.0) + self.c["sos_margin"] \
                    + (self.c["tube_sos"] * (tx[k] * abs(n[0]) + ty[k] * abs(n[1])) if self.stube is not None else 0.0)
            out.append((Hm, bm))
        return out

    @staticmethod
    def _best_face(Q, pts):
        """Edge of the convex polygon Q (CCW) whose outward halfspace contains all the points pts with the largest
        minimum margin (None if no edge contains them all)."""
        best = None
        for i in range(len(Q)):
            a, b = Q[i], Q[(i + 1) % len(Q)]
            e = b - a
            n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            sd = min(n @ (p - a) for p in pts)
            if best is None or sd > best[0]:
                best = (sd, a, n)
        return (best[1], best[2]) if best[0] > 0 else None

    def _corridor_seeds(self, s):
        """Seed point of the convex safe region of each node (corridor, no SCP): n seeds evenly spaced along the
        L-shaped path from the current state to the gate (horizontal at the current height, then vertical);
        node k belongs to the region of seed floor((k - 1) n / N). Each region is the intersection of the halfspaces
        separating its seed from every inflated obstacle (computed in _halfspaces), so it is convex and obstacle-free;
        consecutive regions overlap around the path, and the SOS certificate keeps each interval inside its region."""
        N, n = self.N, int(self.c["corridor"])
        xt = self.c["x_target"]
        pts = np.array([s[:2], [xt, s[1]], [xt, self.y_gate]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) * np.array([1.0, self.c["corridor_vw"]])
        L = np.r_[0, np.cumsum(seg)]                 # pseudo arc length (vertical leg weighted by corridor_vw)
        sp = (np.arange(n) + 0.5) / n * L[-1]
        seeds = np.c_[np.interp(sp, L, pts[:, 0]), np.interp(sp, L, pts[:, 1])]
        idx = np.minimum(((np.arange(N + 1) - 1).clip(0) * n) // N, n - 1)
        nxt = np.vstack([seeds[1:], [[xt, self.y_gate]]])
        self._next_seed = nxt[idx]
        return seeds[idx]

    def _ref_positions(self, s, tgo):
        N = self.N
        if self.ref is not None:
            P_ = self.ref
            tau, src = np.linspace(0, 1, N + 1), np.linspace(0, 1, len(P_))
            return np.c_[np.interp(tau, src, P_[:, 0]), np.interp(tau, src, P_[:, 1])]
        xt = self.c["x_target"]
        pts = np.array([s[:2], [xt, s[1]], [xt, self.y_gate]])           # L-shaped initial guess
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        u = np.linspace(0, L[-1], N + 1)
        return np.c_[np.interp(u, L, pts[:, 0]), np.interp(u, L, pts[:, 1])]

    # ------------------------------------------------------------------ planning
    def _solve(self, s, tgo, certify=True):
        self.log["n_solves"] += 1
        c, N, dt = self.c, self.N, tgo / self.N
        if self.polys:
            pts = self._corridor_seeds(s) if c["corridor"] else self._ref_positions(s, tgo)
            hs = self._halfspaces(pts, tgo)
        else:
            hs = None
        w = self._wind_nodes(tgo)
        allow_off = not self.hover_possible
        tk = np.arange(N + 1) * dt
        if self.G.has_slew:
            self.G.du.value = c["slew"] * (self.derate * self.p.F / s[6]) * dt
        if self.G.has_vx:
            vf = c["vx_final"]
            if c["vx_funnel"]:
                vf = np.maximum(vf, abs(s[2]) - c["vx_funnel"] * tk)       # reachable lateral-speed funnel
            vcap = 100.0 if c["vx_all"] is None else np.maximum(c["vx_all"], abs(s[2]) - c["vx_funnel"] * tk)
            vm = np.where(tk >= tgo - c["t_vx"], vf, vcap); vm[0] = 100.0
            self.G.vxmax.value = vm
        if self.G.has_env:
            self.G.e0.value = max(self.v_gate, -s[3] + 0.5 - c["env_e1"] * max(s[1] - self.y_gate, 0.0))
            self.G.e1.value = c["env_e1"]
        sol = self.G.solve(s[:4], tgo, s[6], wind=w, halfspaces=hs, allow_off=allow_off)
        if sol is None:
            return None
        if certify and not allow_off and np.max(sol.relaxation_gap / np.maximum(sol.sigma, 1e-9)) > 1e-3:
            return None                                             # lossless certificate (Q1)
        return dict(tgo=tgo, dt=dt, p=sol.p, v=sol.v, a=sol.u, w=w, sol=sol, slack=sol.slack,
                    cost=sol.fuel + 10.0 * sol.slack)

    def _search(self, s, refine=6):
        """Time-to-go search with SCP: grid (L-shaped reference), re-linearize at the best plan, grid again,
        then golden section around the best."""
        self.log["n_search"] += 1
        grid = self.tgo_grid
        self.ref, best, ev = None, None, {}
        for _ in range(max(1, self.c["scp_iters"]) if self.polys and not self.c["corridor"] else 1):
            ev, bp = {}, None
            for tg in grid:
                pl = self._solve(s, tg)
                ev[tg] = pl["cost"] if pl is not None else np.inf
                if pl is not None and (bp is None or pl["cost"] < bp["cost"]):
                    bp = pl
            if bp is None:
                break
            best = bp
            if self.polys:
                self.ref = bp["p"]
        if best is None:
            return None
        j = int(np.argmin([ev[t] for t in grid]))
        a, b = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
        gr = (np.sqrt(5) - 1) / 2
        for _ in range(refine):
            c1, d1 = b - gr * (b - a), a + gr * (b - a)
            p1, p2 = self._solve(s, c1), self._solve(s, d1)
            f1 = p1["cost"] if p1 else np.inf
            f2 = p2["cost"] if p2 else np.inf
            for pl in (p1, p2):
                if pl is not None and pl["cost"] < best["cost"]:
                    best = pl
            if f1 <= f2:
                b = d1
            else:
                a = c1
        if self.polys:
            self.ref = best["p"]
        m = self._solve(s, self.c["tgo_margin"] * best["tgo"])
        if m is not None and m["slack"] <= best["slack"] + 1e-3:
            return m
        return best

    def _replan(self, s):
        if self.plan is not None:
            remaining = self.plan["tgo"] - self.k_since / 50.0
            if remaining <= self.c["rem_hold"]:
                return None                                     # keep the plan: no re-search near the end
            P_ = self.plan["p"]
            t_old = np.arange(self.N + 1) * self.plan["dt"]
            tt = np.linspace(self.k_since / 50.0, self.plan["tgo"], self.N + 1)
            ref = np.c_[np.interp(tt, t_old, P_[:, 0]), np.interp(tt, t_old, P_[:, 1])]
            ref[0] = s[:2]
            self.ref = ref
            if self.c["reopt"]:
                best = None
                for factor in self.c["reopt"]:
                    if factor * remaining < 0.5:
                        continue
                    self.ref = ref
                    plan = self._solve(s, factor * remaining, certify=False)
                    if plan is not None and plan["slack"] < 1e-2 and (best is None or plan["cost"] < best["cost"]):
                        best = plan
                if best is not None:
                    self.ref = best["p"]
                    return best
            for i, factor in enumerate(self.c["factors"]):
                plan = self._solve(s, factor * remaining, certify=False)
                if plan is not None and plan["slack"] < 1e-2:
                    self.ref = plan["p"]
                    self.log["n_ext"] += int(i > 0)
                    return plan
        self.ref = None
        return self._search(s)

    # ------------------------------------------------------------------ main entry
    def act(self, obs, info=None):
        try:
            return self._act(obs, info)
        except Exception:                                        # never raise out of act()
            self.plan = None
            s = np.r_[obs_to_si(obs), self.p.m_wet]
            out = self._fallback(s)
            self.a_prev = np.array(out, float)
            return out

    def _act(self, obs, info):
        if info is not None:
            s = np.r_[obs_to_si(obs), info["state"][6]]
            self.xi = self.gust.update(info["state"], self.a_prev)
        else:
            s = np.r_[obs_to_si(obs), self.p.m_wet]
        if self.hover_possible is None:
            self.hover_possible = self.a_min(self.p.m_dry) < -self.g
            self.phase = "POWERED"
        self.one_leg = (obs[6] > 0.5) or (obs[7] > 0.5)
        low = self.c["settle"] and self.phase in ("TERMINAL", "TOUCHDOWN") and s[1] < 0.06 and abs(s[3]) < 0.1
        self.k_rest = self.k_rest + 1 if low else 0
        settled = self.k_rest >= 50                              # resting for 1 s with a leg flag missing
        if (obs[6] > 0.5 and obs[7] > 0.5) or settled:          # on the ground (both legs, or resting low and still)
            self.phase = "TOUCHDOWN"
            out = np.array([-1.0, 0.0])
        else:
            if self.phase != "TERMINAL" and (self.phase == "TOUCHDOWN" or self._go_terminal(s)):
                self.phase = "TERMINAL"
            out = self._step(s)
        self.k += 1
        self.k_since += 1
        self.a_prev = np.array(out, float)
        return out

    def _go_terminal(self, s):
        expired = self.plan is not None and self.k_since / 50 >= self.plan["tgo"]
        guard = False
        if self.c["brake_guard"] and s[1] < self.c["brake_guard"]:      # safety supervisor on the vertical channel
            ab, vtd, yc = self.c["term_brake"]
            guard = -s[3] > np.sqrt(vtd ** 2 + 2 * ab * max(s[1] - yc, 0.0))
        return s[1] < self.y_gate + 0.1 or expired or guard

    def _step(self, s):
        if self.phase == "TERMINAL":
            return self._terminal(s)
        if self.k >= self.k_next and (self.plan is None or self.k_since >= self.c["replan_every"]):
            new = self._replan(s)
            if new is not None:
                self.plan, self.k_since = new, 0
                self.k_next = self.k + 1
            elif self.plan is not None and self.k_since / 50 < self.plan["tgo"]:
                self.k_next = self.k + 5
            else:
                self.plan = None
                self.k_next = self.k + 10
        if self.plan is None:
            return self._fallback(s)
        return self._track(s)

    # ------------------------------------------------------------------ tracking
    def _reference(self, s):
        P_ = self.plan
        t = self.k_since / 50
        i = min(int(t / P_["dt"]), self.N - 1)
        tau = min(t - i * P_["dt"], P_["dt"])
        a = P_["a"][i]
        wy = (self.wspec["shear"] / 10.0) * P_["p"][i][1] if self.c["wind_model"] else 0.0
        acc = a + np.array([P_["w"][i] + wy, self.g])
        v_ref = P_["v"][i] + tau * acc
        p_ref = P_["p"][i] + tau * P_["v"][i] + 0.5 * tau * tau * acc
        return i, p_ref, v_ref, a

    def _track(self, s):
        i, p_ref, v_ref, a = self._reference(s)
        lead = self.c["lead"]
        a_lead = a
        if lead > 0:
            j = min(int((self.k_since / 50 + lead) / self.plan["dt"]), self.N - 1)
            a_lead = self.plan["a"][j]
        a_cmd = a + self.kp_trk * (p_ref - s[:2]) + self.kd_trk * (v_ref - s[2:4])
        if self.c["wind_ff"]:
            wy = (self.wspec["shear"] / 10.0) * p_ref[1] if self.c["wind_model"] else 0.0
            a_cmd[0] -= self._wind_now(s[1]) - (self.plan["w"][i] + wy)
        theta_ff = None
        if lead > 0:                                             # point the body at the thrust needed `lead` s later
            ad = a_cmd + (a_lead - a)
            theta_ff = np.arctan2(-ad[0], ad[1])
        if np.linalg.norm(a) < 0.5 * self.a_min(s[6]) and not self.hover_possible:
            nxt = [k for k in range(i, self.N) if np.linalg.norm(self.plan["a"][k]) > 1e-3]
            ak = self.plan["a"][nxt[0]] if nxt else np.array([0.0, 1.0])
            theta_ff = np.arctan2(-ak[0], ak[1])                 # coasting: point towards the next burn
        return self._to_action(s, a_cmd, theta_ff=theta_ff)

    def _throttle(self, s, a_cmd):
        p = float(np.linalg.norm(a_cmd) * s[6] / self.p.F)
        if self.c["proj"] and self.phase == "POWERED":           # thrust acts along the body axis only
            b = np.array([-np.sin(s[4]), np.cos(s[4])])
            p = float(max(a_cmd @ b, 0.0) * s[6] / self.p.F)
        if self.c["term_vcomp"] and self.phase == "TERMINAL":     # keep the vertical component when tilted
            p = max(p, float(a_cmd[1] / max(np.cos(s[4]), 0.5) * s[6] / self.p.F))
        if p >= 0.5 or self.hover_possible:
            self.sd_main = 0.0
            return float(np.clip(p, 0.5, 1.0))
        p = max(0.0, float(a_cmd @ np.array([-np.sin(s[4]), np.cos(s[4])]))) * s[6] / self.p.F
        self.sd_main += p                                         # cannot hover: 50 % pulses (sigma-delta)
        if self.sd_main >= 0.5:
            self.sd_main -= 0.5
            return 0.5
        return 0.0

    def _to_action(self, s, a_cmd, engine=True, theta_ff=None):
        theta_d = np.arctan2(-a_cmd[0], a_cmd[1]) if theta_ff is None else theta_ff
        theta_d = np.clip(theta_d, -self.theta_trk, self.theta_trk)
        throttle = self._throttle(s, a_cmd) if engine else 0.0
        return np.array([main_action(throttle), self._attitude(s, theta_d)])

    def _attitude(self, s, theta_d):
        kw = self.p.k_omega(s[6])
        alpha = self.c["kp_att"] * (theta_d - s[4]) + self.c["kd_att"] * (0.0 - s[5])
        cmd = float(np.clip(alpha / kw, -1.0, 1.0))
        if abs(cmd) >= 0.5:
            self.sd_acc = 0.0
            return side_action(cmd)
        self.sd_acc += cmd                                        # side engines: sigma-delta below 50 %
        if abs(self.sd_acc) >= 0.5:
            out = 0.5 * np.sign(self.sd_acc)
            self.sd_acc -= out
            return side_action(out)
        return 0.0

    def _terminal(self, s):
        ab, vtd, yc = self.c["term_brake"]
        vy_ref = np.sqrt(vtd ** 2 + 2 * ab * max(s[1] - yc, 0.0))      # constant-deceleration braking profile
        v_ref = np.array([np.clip(-self.c["term_kx"] * (s[0] - self.c["x_target"]), -self.c["term_vx"], self.c["term_vx"]),
                          -vy_ref])
        if self.c["term_ff"] == "req":
            ffy = max(0.0, (s[3] ** 2 - vtd ** 2) / (2.0 * max(s[1] - yc, 0.05))) if s[3] < -vtd else 0.0
            ffy = min(ffy, 2.0 * ab)
        else:
            ffy = ab if s[3] < -vtd else 0.0
        a_cmd = np.array([0.0, -self.g + ffy]) + np.array(self.c["term_gain"]) * (v_ref - s[2:4])
        if self.c["wind_ff"]:
            a_cmd[0] -= self._wind_now(s[1])
        if self.c["level_on_contact"] and getattr(self, "one_leg", False):
            a_cmd[0] = 0.0                                       # one leg down: level the body, no lateral push
        engine = self.a_min(s[6]) < -self.g or s[3] < -vtd
        return self._to_action(s, a_cmd, engine=engine)

    def _fallback(self, s):
        v_ref = np.array([np.clip(-0.5 * s[0], -1.5, 1.5), -np.clip(0.5 * s[1], 0.6, 3.0)])
        a_cmd = np.array([0.0, -self.g]) + np.array([1.5, 2.0]) * (v_ref - s[2:4])
        if self.c["wind_ff"]:
            a_cmd[0] -= self._wind_now(s[1])
        engine = self.hover_possible or s[3] < v_ref[1] - 0.3
        return self._to_action(s, a_cmd, engine=engine)
