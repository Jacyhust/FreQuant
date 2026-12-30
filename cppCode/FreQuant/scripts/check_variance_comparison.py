#!/usr/bin/env python3
"""Check the new variance formula by deterministic quadrature, not ANN runs.

Uses only the Python standard library. Integrates exact rounding moments and
one-/two-coordinate spherical densities. Sets h=1, so r=sigma. Independent
quadrature resolutions check integration error; this supports, not replaces,
the analytical proof. No datasets, random matrices, or indexes are loaded.
"""
from functools import lru_cache
import json
import math
from pathlib import Path


@lru_cache(None)
def legendre_rule(order):
    result = []
    for i in range(1, order + 1):
        z = math.cos(math.pi * (i - 0.25) / (order + 0.5))
        for _ in range(30):
            prev, current = 1.0, z
            for k in range(2, order + 1):
                prev, current = current, ((2*k-1)*z*current-(k-1)*prev)/k
            derivative = order * (z*current-prev) / (z*z-1)
            step = current / derivative
            z -= step
            if abs(step) < 2e-15:
                break
        result.append((z, 2 / ((1-z*z)*derivative*derivative)))
    return result


def nodes(sigma, limit, order):
    edges = [0.0]
    edges.extend(k/sigma for k in range(1, math.ceil(limit*sigma))
                 if k/sigma < limit)
    edges.append(limit)
    result = []
    for low, high in zip(edges, edges[1:]):
        midpoint, halfwidth = (low+high)/2, (high-low)/2
        for root, weight in legendre_rule(order):
            z = midpoint + halfwidth*root
            k = math.floor(sigma*z)
            fraction = sigma*z-k
            second = k*k + (2*k+1)*fraction
            fourth = k**4 + ((k+1)**4-k**4)*fraction
            result.append((z*z, weight*halfwidth, second, fourth))
    return result


def moments(sigma, dimension, order):
    gaussian_nodes = nodes(sigma, 12.0, order)
    gaussian_mu = math.fsum(2*w*m*math.exp(-q/2)/math.sqrt(2*math.pi)
                            for q, w, m, _ in gaussian_nodes)
    gaussian_nu = math.fsum(2*w*n*math.exp(-q/2)/math.sqrt(2*math.pi)
                            for q, w, _, n in gaussian_nodes)
    normalizer = math.exp(math.lgamma(dimension/2)
                          -math.lgamma((dimension-1)/2)) / math.sqrt(math.pi*dimension)
    sphere_nodes = nodes(sigma, min(12.0, math.sqrt(dimension)), order)
    mu = math.fsum(2*w*m*normalizer*(1-q/dimension)**((dimension-3)/2)
                   for q, w, m, _ in sphere_nodes)
    nu = math.fsum(2*w*n*normalizer*(1-q/dimension)**((dimension-3)/2)
                   for q, w, _, n in sphere_nodes)
    # The two-coordinate product moment uses the positive quadrant and evenness.
    joint_terms = []
    joint_normalizer = (dimension-2)/(2*math.pi*dimension)
    for qx, wx, mx, _ in sphere_nodes:
        inner = math.fsum(wy*my*(1-(qx+qy)/dimension)**((dimension-4)/2)
                          for qy, wy, my, _ in sphere_nodes if qx+qy < dimension)
        joint_terms.append(4*joint_normalizer*wx*mx*inner)
    joint = math.fsum(joint_terms)
    var_g = (gaussian_nu-gaussian_mu**2)/dimension
    var_o = (nu-mu**2)/dimension + (dimension-1)*(joint-mu**2)/dimension
    return dict(var_g=var_g, var_o=var_o, mean_gap=mu-gaussian_mu,
                d_times_variance_gap=dimension*(var_g-var_o))


def main():
    rows = []
    for sigma in [0.1, 0.25, 0.5, 1.0, 2.0]:
        coefficient = 2*sigma**4 * (1+2*math.fsum(
            math.exp(-2*math.pi**2*k*k*sigma*sigma) for k in range(1, 101)))**2
        for dimension in [32, 128, 512]:
            coarse = moments(sigma, dimension, 32)
            fine = moments(sigma, dimension, 48)
            discrepancy = abs(coarse['d_times_variance_gap']-fine['d_times_variance_gap'])
            assert discrepancy < 2e-7*max(1, coefficient), (sigma, dimension, discrepancy)
            assert abs(fine['mean_gap']) <= 1/(dimension-4)+1e-9
            assert fine['var_o'] > 0
            if sigma >= 1:
                ratio_bound = 3/(4*sigma*sigma)+1/(8*sigma**4)
                assert fine['var_o'] <= ratio_bound*fine['var_g']+1e-9
            rows.append(dict(sigma=sigma, dimension=dimension, **fine,
                             predicted_coefficient=coefficient,
                             remainder_times_d=dimension*(fine['d_times_variance_gap']-coefficient),
                             quadrature_discrepancy=discrepancy))
        if sigma < 1:
            errors = [abs(row['d_times_variance_gap']-coefficient) for row in rows[-3:]]
            assert errors[2] < errors[1]/3 < errors[0]/9, (sigma, errors)
    destination = Path(__file__).resolve().parents[1]/'results/runs/model/quadrature.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(method='Exact-moment quadrature, 32/48 nodes per bucket interval',
                                           h=1, gaussian_tail_cutoff=12, rows=rows), indent=2)+'\n')
    print(f'Passed {len(rows)} cases; {destination}')
    for row in rows:
        if row['dimension'] == 512:
            print(f"r/h={row['sigma']}: d*gap={row['d_times_variance_gap']:.10g}, "
                  f"limit={row['predicted_coefficient']:.10g}")


if __name__ == '__main__':
    main()
