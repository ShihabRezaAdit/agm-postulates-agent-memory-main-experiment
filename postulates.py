"""AGM / KM postulates as exact model-theoretic checks.

K, K' are Belief objects (logic.Belief).  phi is the input.  All checks are the
semantic (Katsuno-Mendelzon) forms of the AGM postulates for a finite language
with background theory R folded into the consequence operator:
  success         K*phi |= phi
  consistency     K*phi is consistent (phi is always R-consistent in the suite)
  inclusion       K*phi subseteq K+phi          <=> Mod(K+phi) subseteq Mod(K*phi)
  vacuity         if K+phi consistent then K+phi subseteq K*phi
  extensionality  phi ==_R psi  =>  K*phi = K*psi
  superexpansion  K*(phi&chi) subseteq (K*phi)+chi
  subexpansion    if (K*phi)+chi consistent then (K*phi)+chi subseteq K*(phi&chi)
  relevance (P)   beliefs about entities that phi does not mention are unchanged
                  (Parikh's language-splitting condition; R splits by entity)
  core-retainment (store level) every stored note that is no longer believed belongs to a
                  kernel of the store with respect to phi (Hansson)
A value of None means the postulate's precondition does not hold for the case.
"""
from logic import Belief, kernels


def check_basic(K, K1, phi):
    r = {}
    r["pre_consistent"] = K.consistent()
    r["success"] = (not K1.entails(phi)) if K1.consistent() else False     # violation flags
    r["consistency"] = not K1.consistent()
    Kp = K.add(phi)
    r["inclusion"] = not Kp.subset_models(K1)
    r["vacuity"] = (not K1.subset_models(Kp)) if Kp.consistent() else None
    ents = set(phi.parts)
    r["relevance"] = not K.restrict_except(ents).equivalent(K1.restrict_except(ents))
    return r


def check_ext(K1, K1psi):
    return not K1.equivalent(K1psi)


def check_supp(K1, K1c, chi):
    """K1 = K*phi, K1c = K*(phi & chi)."""
    E = K1.add(chi)
    sup = not E.subset_models(K1c)
    sub = (not K1c.subset_models(E)) if E.consistent() else None
    return sup, sub


def core_retainment(store_before, K1, phi):
    """store_before: list of Formula.  Returns (#lost notes, #lost notes outside every kernel)."""
    if not K1.consistent():
        return 0, 0, 0
    lost = [i for i, f in enumerate(store_before) if not K1.entails(f)]
    if not lost:
        return 0, 0, min_hitting(kernels(store_before, phi))
    ks = kernels(store_before, phi)
    inker = set().union(*ks) if ks else set()
    return len(lost), sum(1 for i in lost if i not in inker), min_hitting(ks)


def min_hitting(ks):
    """Size of a minimum hitting set of the kernels (exact, by increasing size)."""
    from itertools import combinations
    ks = [k for k in ks if k]
    if not ks:
        return 0
    u = sorted(set().union(*ks))
    for r in range(1, len(u) + 1):
        for c in combinations(u, r):
            cs = set(c)
            if all(k & cs for k in ks):
                return r
    return len(u)
