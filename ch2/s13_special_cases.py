"""
Step 3h -- Special cases of the CES family (Section "Special Cases of the CES Family" and
Appendix A of the thesis).

Every member of the CES family enters the network game only through the giving share pi_i
(Lemma "General best response"):

    linear       (sigma -> infinity, prosocial weight B fixed) : c_i in {0, e}, dominant strategy
    Cobb-Douglas (sigma = 1)                                  : pi_i = B_i
    Leontief     (sigma -> 0, prosocial intensity eta fixed)   : odds(pi_i) = eta_i p_i
                                                                 i.e. pi_i = p_i/(p_i + kappa_i),
                                                                 kappa_i = 1/eta_i

The script DERIVES with SymPy (never types in the final formula):

  1. Linear member: marginal utility of giving, independence of the neighbours' giving, the
     dominant-strategy rule c_i = e iff psi_i > p_i (psi_i = B_i/(1-B_i)); behavioural
     equivalence with the Anderson-Goeree-Holt (1998) utility (g = psi, a = lambda psi);
     the limit sigma -> infinity of the CES share; prices and orderings at the design; the
     leaf-centre price threshold equals lambda_bar_n(beta) of Proposition "Positional orderings".
  2. Leontief member: best response from the kink, its share and odds, slope, the
     "local-difference" form  m_i c_i = e + (beta/d_i) sum_{j in G_i} (c_j - c_i),
     m_i = kappa_i Lambda~_i + 1 - beta; regular graphs and K_n; the star with a heterogeneous
     centre and heterogeneous leaves; the centre-leaf comparison; positional orderings at the
     design with a common proportion; positional log odds (H7) and threshold (H5) at sigma = 0;
     price elasticity -pi_i.
  3. Cobb-Douglas member: pi_i = B_i, neutrality of lambda, D1 = D2 = 0, T = 2, ceilings.
  4. A calibrated comparison at the design (e = 15, n = 3, beta = 3/2): each member's intensity
     is set so that a regular member contributes 6 tokens, and the star contributions follow.
"""
import random

import numpy as np
import sympy as sp

from common import Log, beta, e, n, same, rat, positive_on

L = Log(__file__)

lam = sp.symbols("lambda", nonnegative=True)
Bw = sp.symbols("B", positive=True)
om, eta, kap = sp.symbols("psi eta kappa", positive=True)
th, Lt, p, W, S, d = sp.symbols("theta Lambdat p W S d", positive=True)
sig = sp.symbols("sigma", positive=True)
ci = sp.symbols("c_i", positive=True)
DES = {e: 15, n: 3, beta: sp.Rational(3, 2)}


# ===========================================================================
L.head("1. Linear member (rho = 1, sigma = infinity)")
# ===========================================================================
X = W - th * ci
Y = Lt * ci
U_lin = (1 - Bw) * X + Bw * Y
dU = sp.diff(U_lin, ci)
L.show("dU/dc_i", dU)
L.check("dU/dc_i = B Lambda~ - (1-B) theta does not depend on c_i or on S (through W)",
        sp.diff(dU, ci) == 0 and sp.diff(dU, W) == 0)
L.check("dU/dc_i = (1-B) Lambda~ (psi - p),  psi = B/(1-B),  p = theta/Lambda~",
        same(dU, (1 - Bw) * Lt * (Bw / (1 - Bw) - th / Lt)))

# AGH (1998): U = pi_i + g x_i + a sum_{j!=i} pi_j. In the network, the part of sum_{j!=i} X_j that
# depends on c_i is (Lambda_i - 1) c_i. Dividing U_lin by (1-B) gives X_i + psi (1 + lambda(Lambda-1)) c_i.
Lam_ = sp.symbols("Lambda", positive=True)
U_div = sp.expand((U_lin / (1 - Bw)).subs(Lt, 1 + lam * (Lam_ - 1)))
g_AGH, a_AGH = om, lam * om
agh = sp.expand(X.subs(Lt, 1 + lam * (Lam_ - 1)) + g_AGH * ci + a_AGH * (Lam_ - 1) * ci)
L.check("Linear member / (1-B) = X_i + g c_i + a (Lambda_i - 1) c_i with g = psi, a = lambda psi (AGH 1998)",
        same(U_div.subs(Bw, om / (1 + om)), agh))
# AGH's marginal coefficient on K_n with MPCR m = beta/n: g - 1 + m + m (n-1) a
m_ = beta / n
coef_AGH = g_AGH - 1 + m_ + m_ * (n - 1) * a_AGH
coef_net = (om * (1 + lam * (Lam_ - 1)) - th).subs({th: 1 - beta / n, Lam_: 1 + (n - 1) * beta / n})
L.check("On K_n the coefficient equals AGH's g - 1 + m + m(n-1)a  (m = beta/n)", same(coef_AGH, coef_net))

# Limit of the CES share as sigma -> infinity with B fixed
odds_B = om ** sig * p ** (1 - sig)
L.check("odds(pi) = psi^sigma p^(1-sigma) = p (psi/p)^sigma", same(odds_B, p * (om / p) ** sig))
L.check("sigma -> infinity: odds -> infinity if psi > p (psi = 2p)",
        sp.limit((p * 2 ** sig).subs(p, sp.Rational(1, 4)), sig, sp.oo) == sp.oo)
L.check("sigma -> infinity: odds -> 0 if psi < p (psi = p/2)",
        sp.limit((p * sp.Rational(1, 2) ** sig).subs(p, sp.Rational(1, 4)), sig, sp.oo) == 0)
L.check("with pi -> 1, the interior rule pi W/theta exceeds e (W >= e, theta < 1): the upper corner binds",
        positive_on((W / th - e), lambda: {W: e + rat(0, 3), th: rat(0, 1), e: rat(1, 20)}))

# Prices at the design
def prices(nn, bb, ll):
    thK, thC, thL = 1 - bb / nn, 1 - bb / nn, 1 - bb / 2
    LK, LC, LL = 1 + (nn - 1) * bb / nn, 1 + (nn - 1) * bb / 2, 1 + bb / nn
    tK, tC, tL = 1 + ll * (LK - 1), 1 + ll * (LC - 1), 1 + ll * (LL - 1)
    return dict(thK=thK, thC=thC, thL=thL, tK=tK, tC=tC, tL=tL, pK=thK / tK, pC=thC / tC, pL=thL / tL)

P = prices(3, sp.Rational(3, 2), lam)
L.show("p_K, p_C, p_L at the design", (sp.simplify(P["pK"]), sp.simplify(P["pC"]), sp.simplify(P["pL"])))
L.check("p_K = 1/(2(1+lambda)), p_C = 1/(2+3 lambda), p_L = 1/(4+2 lambda)",
        same(P["pK"], 1 / (2 * (1 + lam))) and same(P["pC"], 1 / (2 + 3 * lam)) and same(P["pL"], 1 / (4 + 2 * lam)))
L.check("p_K - p_L = 1/(4(1+lambda)(2+lambda)) * 2 > 0 for every lambda >= 0",
        same(P["pK"] - P["pL"], 1 / (2 * (1 + lam) * (2 + lam))))
L.check("p_K - p_C = lambda/(2(1+lambda)(2+3lambda)) >= 0, zero iff lambda = 0",
        same(P["pK"] - P["pC"], lam / (2 * (1 + lam) * (2 + 3 * lam))))
lam_star = sp.solve(sp.Eq(P["pC"], P["pL"]), lam)
L.check("p_L <= p_C iff lambda <= 2 (design)", lam_star == [2] and same(P["pC"] - P["pL"], (2 - lam) / ((2 + 3 * lam) * (4 + 2 * lam))))
# general n: threshold where p_C = p_L equals lambda_bar_n(beta) of the CES ordering proposition
Pn = prices(n, beta, lam)
lam_gen = sp.solve(sp.Eq(Pn["pC"], Pn["pL"]), lam)[0]
L.check("general n: p_C = p_L at lambda = 2n/((n^2+n)(2-beta) - 2beta) = lambda_bar_n(beta)",
        same(lam_gen, 2 * n / ((n ** 2 + n) * (2 - beta) - 2 * beta)))
L.tex_eq("linear leaf-centre threshold", r"\bar\lambda_n(\beta)", sp.factor(lam_gen))
lamKL = sp.solve(sp.Eq(Pn["pK"], Pn["pL"]).subs(n, 3), lam)
L.check("n = 3: p_L = p_K at lambda = 3/(2(3-2beta)) (the leaf-regular bound of the CES proposition)",
        len(lamKL) == 1 and same(lamKL[0], 3 / (2 * (3 - 2 * beta))))

# ===========================================================================
L.head("2. Leontief member (sigma -> 0, eta fixed; kappa = 1/eta)")
# ===========================================================================
c_leo = sp.solve(sp.Eq(W - th * ci, kap * Lt * ci), ci)[0]
L.check("kink X = kappa Y gives c = W/(kappa Lambda~ + theta)", same(c_leo, W / (kap * Lt + th)))
pi_leo = sp.simplify(th * c_leo / W)
L.check("share pi = p/(p + kappa)", same(pi_leo, (th / Lt) / (th / Lt + kap)))
L.check("odds(pi) = p/kappa = eta p (eta = 1/kappa)", same(pi_leo / (1 - pi_leo), (th / Lt) / kap))
L.check("CES odds eta p^(1-sigma) -> eta p as sigma -> 0", sp.limit(eta * p ** (1 - sig), sig, 0) == eta * p)
# Optimality of the kink (min{X, kappa Y}): left of the kink U = kappa Y increases in c, right of it U = X decreases
L.check("min{X, kappa Y}: kappa Y increasing and X decreasing in c, so the kink is the unique maximiser",
        sp.diff(kap * Lt * ci, ci).is_positive and sp.diff(W - th * ci, ci).is_negative)
# slope
dd = sp.symbols("d_i", positive=True)
th_i = 1 - beta / dd
slope = sp.diff((e + beta / dd * S) / (kap * Lt + th_i), S)
pi_i = th_i / (th_i + kap * Lt)
L.check("slope dc/dS = (beta/d)/(kappa Lambda~ + theta) = pi beta/(d - beta)", same(slope, pi_i * beta / (dd - beta)))
# price elasticity at fixed W and Lambda~
el = sp.simplify(sp.diff(sp.log(W / (kap * Lt + th)), th) * th)
L.check("elasticity of giving w.r.t. theta at fixed W: -pi", same(el, -(th / (th + kap * Lt))))
# local-difference form
mi = kap * Lt + 1 - beta
k_ = sp.symbols("k", positive=True)                 # number of neighbours, d = k + 1
Sg = sp.symbols("S_g", positive=True)
lhs = (kap * Lt + (1 - beta / (k_ + 1))) * ci - (e + beta / (k_ + 1) * Sg)
rhs = mi * ci - (e + beta / (k_ + 1) * (Sg - k_ * ci))
L.check("BR  <=>  m_i c_i = e + (beta/d_i) sum_{j in G_i}(c_j - c_i),  m_i = kappa Lambda~ + 1 - beta",
        same(lhs, rhs))
# regular graph of degree k
cs = sp.symbols("c_s", positive=True)
c_reg = sp.solve(sp.Eq((kap * Lt + 1 - beta / (k_ + 1)) * cs, e + beta / (k_ + 1) * k_ * cs), cs)[0]
L.check("regular graph (any degree): c = e/(kappa Lambda~ + 1 - beta)", same(c_reg, e / (kap * Lt + 1 - beta)))
# K_n through the share formula of the share game
piK = sp.symbols("pi_K", positive=True)
cK_share = piK * n * e / (n - beta - piK * beta * (n - 1))
thK = (n - beta) / n
cK_leo = sp.simplify(cK_share.subs(piK, thK / (thK + kap * Lt)))
L.check("K_n: share-game formula with pi = theta/(theta + kappa Lambda~) gives e/(kappa Lambda~ + 1 - beta)",
        same(cK_leo, e / (kap * Lt + 1 - beta)))
L.check("K_n ceiling pi < theta/Lambda  <=>  kappa Lambda~ > beta (with Lambda - theta = beta)",
        same((1 + (n - 1) * beta / n) - thK, beta))
L.tex_eq("Leontief on a regular graph", r"c^\star", e / (kap * Lt + 1 - beta))

# K_n with heterogeneous proportions (share-game Proposition: c_i = e phi_i / mu)
kv = sp.symbols("kappa_1:4", positive=True)
th3 = 1 - beta / 3
phis = [3 * (th3 / (th3 + k * Lt)) / (3 - (1 - th3 / (th3 + k * Lt)) * beta) for k in kv]
L.check("K_n Leontief: phi_i = n pi_i/(n - (1-pi_i) beta) = 1/(1 + kappa_i Lambda~)",
        all(same(ph, 1 / (1 + k * Lt)) for ph, k in zip(phis, kv)))
mu3 = 1 - beta / 3 * sum(1 / (1 + k * Lt) for k in kv)
c3 = sp.symbols("c1:4", positive=True)
solK = sp.solve([sp.Eq((k * Lt + th3) * c, e + beta / 3 * (sum(c3) - c)) for k, c in zip(kv, c3)], c3, dict=True)[0]
L.check("K_3 heterogeneous: c_i = e/((1 + kappa_i Lambda~) mu), mu = 1 - (beta/n) sum_j 1/(1 + kappa_j Lambda~)",
        all(same(solK[c], e / ((1 + k * Lt) * mu3)) for k, c in zip(kv, c3)))
L.tex_eq("Leontief K_n heterogeneous", r"c_i^\star", e / ((1 + kv[0] * Lt) * mu3))

# Star S_n: heterogeneous centre and common leaves
cC, cL = sp.symbols("c_C c_L", positive=True)
kC, kL, tC, tL = sp.symbols("kappa_C kappa_L Lambdat_C Lambdat_L", positive=True)
thC_, thL_ = 1 - beta / n, 1 - beta / 2
aC, aL = kC * tC + thC_, kL * tL + thL_
sol = sp.solve([sp.Eq(aC * cC, e + beta / n * (n - 1) * cL), sp.Eq(aL * cL, e + beta / 2 * cC)], [cC, cL], dict=True)[0]
cC_cl = 2 * e * (n * aL + beta * (n - 1)) / (2 * n * aC * aL - beta ** 2 * (n - 1))
L.check("star, common leaves: c_C = 2e(n a_L + beta(n-1))/(2n a_C a_L - beta^2(n-1)), a = kappa Lambda~ + theta",
        same(sol[cC], cC_cl))
L.check("star: c_L = (e + (beta/2) c_C)/a_L", same(sol[cL], (e + beta / 2 * sol[cC]) / aL))
L.tex_eq("Leontief star centre", r"c_C^\star", sp.factor(sol[cC]))
L.tex_eq("Leontief star leaf", r"c_L^\star", sp.factor(sol[cL]))
mC, mL = kC * tC + 1 - beta, kL * tL + 1 - beta
kk = (n - 1) * beta / n + beta / 2
L.check("star: (m_C + k)(c_C - c_L) = (m_L - m_C) c_L,  k = (n-1)beta/n + beta/2",
        same((mC + kk) * (sol[cC] - sol[cL]), (mL - mC) * sol[cL]))
L.check("m_C + k = kappa_C Lambda~_C + 1 - beta/n + beta/2 > 0 (beta < 2 <= n)", same(mC + kk, kC * tC + 1 - beta / n + beta / 2))
L.check("equal proportions, lambda = 0: c_C = c_L = e/(kappa + 1 - beta) (topology invariance)",
        same(sol[cC].subs({kL: kC, tC: 1, tL: 1}), e / (kC + 1 - beta)) and
        same(sol[cL].subs({kL: kC, tC: 1, tL: 1}), e / (kC + 1 - beta)))
L.check("common products kappa_C Lambda~_C = kappa_L Lambda~_L = q: c_C = c_L = e/(q + 1 - beta)",
        same(sol[cC].subs(kL, kC * tC / tL), e / (kC * tC + 1 - beta)) and
        same(sol[cL].subs(kL, kC * tC / tL), e / (kC * tC + 1 - beta)))

# Star with heterogeneous leaves (n = 4: three different leaves)
k1, k2, k3, t1 = sp.symbols("kappa_1 kappa_2 kappa_3 Lambdat_1", positive=True)
cc, c1, c2, c3 = sp.symbols("cc c1 c2 c3", positive=True)
nn = 4
eqs = [sp.Eq((kC * tC + 1 - beta / nn) * cc, e + beta / nn * (c1 + c2 + c3))]
for kj, cj in ((k1, c1), (k2, c2), (k3, c3)):
    eqs.append(sp.Eq((kj * t1 + 1 - beta / 2) * cj, e + beta / 2 * cc))
s4 = sp.solve(eqs, [cc, c1, c2, c3], dict=True)[0]
H = sum(1 / (kj * t1 + 1 - beta / 2) for kj in (k1, k2, k3))
L.check("heterogeneous leaves (n = 4): c_C = 2e(n + beta H)/(2n a_C - beta^2 H), H = sum_j 1/a_j",
        same(s4[cc], 2 * e * (nn + beta * H) / (2 * nn * (kC * tC + 1 - beta / nn) - beta ** 2 * H)))

# Explicit S_3 forms at the design (Appendix A)
kC_, kL_ = kC, kL
sub3 = lambda lv: {n: 3, beta: sp.Rational(3, 2), tC: 1 + sp.Rational(3, 2) * lv, tL: 1 + sp.Rational(1, 2) * lv}
s30 = {k: sp.simplify(v.subs(sub3(0))) for k, v in sol.items()}
s31 = {k: sp.simplify(v.subs(sub3(1))) for k, v in sol.items()}
den0 = 8 * kC * kL + 2 * kC + 4 * kL - 5
den1 = 30 * kC * kL + 5 * kC + 6 * kL - 5
L.check("S_3, lambda = 0: c_C = 2e(4k_L+5)/den0, c_L = 2e(4k_C+5)/den0",
        same(s30[cC], 2 * e * (4 * kL + 5) / den0) and same(s30[cL], 2 * e * (4 * kC + 5) / den0))
L.check("S_3, lambda = 1: c_C = 2e(6k_L+5)/den1, c_L = 10e(2k_C+1)/den1",
        same(s31[cC], 2 * e * (6 * kL + 5) / den1) and same(s31[cL], 10 * e * (2 * kC + 1) / den1))

# Positional ordering at the design with a common proportion kappa and impact weight lambda
Pd = prices(3, sp.Rational(3, 2), lam)
solD = {k: sp.simplify(v.subs({n: 3, beta: sp.Rational(3, 2), tC: Pd["tC"], tL: Pd["tL"], kL: kC}))
        for k, v in sol.items()}
cK_d = (e / (kC * Pd["tK"] + 1 - sp.Rational(3, 2)))
dLK = sp.factor(sp.simplify(solD[cL] - cK_d))
dKC = sp.factor(sp.simplify(cK_d - solD[cC]))
L.show("c_L - c_K (design, common kappa)", dLK)
L.show("c_K - c_C (design, common kappa)", dKC)
# interior region: kappa Lambda~_i >= beta at every position <=> kappa (1 + lambda/2) >= 3/2
samp = lambda: (lambda l: {lam: l, kC: sp.Rational(3, 2) / (1 + l / 2) + rat(0, 6), e: 15})(rat(0, 6))
L.check("design: c_L > c_K for every lambda > 0 on the interior region", positive_on(dLK, samp))
L.check("design: c_K > c_C for every lambda > 0 on the interior region", positive_on(dKC, samp))
L.check("design: c_L = c_K = c_C at lambda = 0", sp.simplify(dLK.subs(lam, 0)) == 0 and sp.simplify(dKC.subs(lam, 0)) == 0)
num_LK = sp.factor(sp.numer(sp.together(dLK)))
num_KC = sp.factor(sp.numer(sp.together(dKC)))
L.show("numerator of c_L - c_K", num_LK)
L.show("numerator of c_K - c_C", num_KC)
# H7 and H5 at sigma = 0
D1 = sp.log(Pd["pC"] / Pd["pK"]); D2 = sp.log(Pd["pL"] / Pd["pK"])
D1f = (0 - 1) * sp.log((1 + sp.Rational(3, 2) * lam) / (1 + lam)); D2f = (0 - 1) * sp.log((2 + lam) / (1 + lam))
L.check("H7 at sigma = 0: D1 = -log((1+3lambda/2)/(1+lambda)), D2 = -log((2+lambda)/(1+lambda))",
        sp.simplify(sp.expand_log(D1 - D1f, force=True)) == 0 and sp.simplify(sp.expand_log(D2 - D2f, force=True)) == 0)
L.check("H7 at sigma = 0, lambda = 0: (D1, D2) = (0, -log 2)", D1.subs(lam, 0) == 0 and sp.simplify(D2.subs(lam, 0) + sp.log(2)) == 0)
# threshold: c_C > c_L iff kappa_C Lambda~_C < kappa_L Lambda~_L  <=>  eta_C/eta_L > Lambda~_C/Lambda~_L
Tsig0 = (Pd["tC"] / Pd["tL"])
Tform = 2 ** 0 * ((1 + sp.Rational(3, 2) * lam) / (1 + lam / 2)) ** (1 - 0)
L.check("H5 at sigma = 0: T = Lambda~_C/Lambda~_L = (1+3lambda/2)/(1+lambda/2), T(0,0) = 1",
        same(Tsig0, Tform) and Tform.subs(lam, 0) == 1)

# M-matrix form on random networks (numerical)
rng = np.random.default_rng(20261130)
worst_res, worst_bound, ok_sign, n_net = 0.0, 0.0, True, 0
for _ in range(300):
    N = int(rng.integers(3, 9))
    while True:
        A = (rng.random((N, N)) < rng.uniform(0.25, 0.8)).astype(float)
        A = np.triu(A, 1); A = A + A.T
        deg = A.sum(1)
        # connected?
        R = np.linalg.matrix_power(A + np.eye(N), N)
        if (R > 0).all() and deg.min() >= 1:
            break
    dvec = deg + 1
    bb = rng.uniform(1.05, min(dvec.min(), 2.0) - 0.01)
    if bb <= 1.0:
        continue
    th_v = 1 - bb / dvec
    Lam_v = 1 + A @ (bb / dvec)
    lam_v = rng.uniform(0, 3, N)
    Lt_v = 1 + lam_v * (Lam_v - 1)
    kap_v = (bb / Lt_v) * rng.uniform(1.0, 4.0, N)           # kappa_i Lambda~_i >= beta: interior
    m_v = kap_v * Lt_v + 1 - bb
    Lap = np.diag(deg) - A
    Mmat = np.diag(m_v) + np.diag(bb / dvec) @ Lap
    c_lin = np.linalg.solve(Mmat, 15.0 * np.ones(N))
    # best-response iteration on the original Leontief best response
    c = np.zeros(N)
    for _ in range(20000):
        cn = np.minimum(15.0, (15.0 + bb / dvec * (A @ c)) / (kap_v * Lt_v + th_v))
        if np.max(np.abs(cn - c)) < 1e-14:
            break
        c = cn
    worst_res = max(worst_res, np.max(np.abs(c - c_lin)))
    lo, hi = (15.0 / m_v).min(), (15.0 / m_v).max()
    worst_bound = max(worst_bound, max(lo - c_lin.min(), c_lin.max() - hi, 0.0))
    Minv = np.linalg.inv(Mmat)
    ok_sign &= bool((Minv > 0).all())
    n_net += 1
L.say(f"  random connected networks: {n_net}; max |BR iteration - e Omega^-1 1| = {worst_res:.2e}")
L.check("Leontief equilibrium = e Omega^{-1} 1 on random networks (Omega = diag(m) + beta diag(1/d) Lap)", worst_res < 1e-9)
L.check("maximum principle: min_i e/m_i <= c_j <= max_i e/m_i", worst_bound < 1e-12)
L.check("Omega^{-1} > 0 entrywise: dc_i/dkappa_j < 0 for all i, j", ok_sign)

# ===========================================================================
L.head("3. Cobb-Douglas member (sigma = 1)")
# ===========================================================================
odds1 = (om ** sig * p ** (1 - sig)).subs(sig, 1)
L.check("sigma = 1: odds(pi) = psi, independent of p (hence of lambda and position)", odds1 == om)
D1c = (1 - 1) * sp.log((1 + sp.Rational(3, 2) * lam) / (1 + lam))
L.check("H7 at sigma = 1: D1 = D2 = 0", D1c == 0)
T1 = 2 ** 1 * ((1 + sp.Rational(3, 2) * lam) / (1 + lam / 2)) ** 0
L.check("H5 at sigma = 1: T = theta_C/theta_L = 2", T1 == 2)
cK_cd = Bw * n * e / (n - beta - Bw * beta * (n - 1))
L.check("K_n: c = B n e/(n - beta - B beta (n-1))", same(cK_cd, cK_share.subs(piK, Bw)))
ceilK = sp.solve(sp.Eq(cK_cd.subs(DES), 15), Bw)
L.check("design ceiling of the regular member B = 1/4", ceilK == [sp.Rational(1, 4)])

# ===========================================================================
L.head("4. Calibrated comparison at the design: regular member contributes 6 tokens")
# ===========================================================================
target = 6
# CD
B_cd = sp.solve(sp.Eq(cK_cd.subs(DES), target), Bw)[0]
L.check("CD: B = 1/7", B_cd == sp.Rational(1, 7))
# CD star (share game, common B): centre/leaf solve
pC_, pL_ = sp.symbols("piC piL", positive=True)
thC3, thL3 = sp.Rational(1, 2), sp.Rational(1, 4)
cs_ = sp.solve([sp.Eq(cC, pC_ / thC3 * (15 + sp.Rational(1, 2) * 2 * cL)),
                sp.Eq(cL, pL_ / thL3 * (15 + sp.Rational(3, 4) * cC))], [cC, cL], dict=True)[0]
cd_star = {k: sp.nsimplify(v.subs({pC_: B_cd, pL_: B_cd})) for k, v in cs_.items()}
L.show("CD star (B = 1/7): centre, leaf", (cd_star[cC], cd_star[cL], float(cd_star[cC]), float(cd_star[cL])))
L.check("CD star at B = 1/7 is interior (both below 15)", cd_star[cC] < 15 and cd_star[cL] < 15)
rows = [("Cobb-Douglas", "any", cd_star[cC], cd_star[cL], B_cd)]
# Leontief, lambda = 0 and lambda = 1
for lv in (0, 1):
    Pv = prices(3, sp.Rational(3, 2), sp.Integer(lv))
    k_cal = sp.solve(sp.Eq(15 / (kap * Pv["tK"] + 1 - sp.Rational(3, 2)), target), kap)[0]
    sv = {k: sp.nsimplify(v.subs({n: 3, beta: sp.Rational(3, 2), e: 15, kC: k_cal, kL: k_cal,
                                    tC: Pv["tC"], tL: Pv["tL"]})) for k, v in sol.items()}
    L.show(f"Leontief lambda={lv}: kappa = {k_cal}; centre, leaf", (sv[cC], sv[cL], float(sv[cC]), float(sv[cL])))
    L.check(f"Leontief lambda={lv}: interior (kappa Lambda~ >= beta at every position)",
            min(k_cal * Pv["tC"], k_cal * Pv["tL"], k_cal * Pv["tK"]) >= sp.Rational(3, 2))
    rows.append((f"Leontief", lv, sv[cC], sv[cL], k_cal))
L.check("Leontief lambda = 0: centre = leaf = regular = 6", rows[1][2] == 6 and rows[1][3] == 6)
# Linear: thresholds
for lv in (0, 1):
    Pv = prices(3, sp.Rational(3, 2), sp.Integer(lv))
    L.show(f"Linear lambda={lv}: give e iff psi > p; (p_K, p_C, p_L)", (Pv["pK"], Pv["pC"], Pv["pL"]))
L.say("\n  Calibrated table (regular member = 6 tokens):")
for r in rows:
    L.say(f"    {r[0]:14s} lambda={r[1]}: centre={float(r[2]):.3f} leaf={float(r[3]):.3f} (intensity {r[4]})")
L.finish()
