from unittest import TestCase
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

from pycheops.models import power2, qpower2, _get_power2_kernel


def _reference_power2_scalar(z, k, c, a):
    """Independent radial quadrature reference for the power-2 transit flux."""
    zt = abs(float(z))
    if zt >= 1.0 + k:
        return 1.0
    if k > 1.0 and zt <= k - 1.0:
        return 0.0
    I0 = (a + 2.0) / (np.pi * (a - c * a + 2.0))

    def I(r):
        s = max(0.0, 1.0 - r * r)
        return 1.0 - c + c * (s ** (0.5 * a))

    if zt == 0.0:
        r_max = min(1.0, k)
        val, _ = quad(lambda r: 2.0 * np.pi * r * I(r), 0.0, r_max,
                      epsabs=1e-13, epsrel=1e-13, limit=200)
        return 1.0 - I0 * val

    total = 0.0
    if zt < k:
        r_inner = min(1.0, k - zt)
        val_in, _ = quad(lambda r: 2.0 * np.pi * r * I(r), 0.0, r_inner,
                         epsabs=1e-13, epsrel=1e-13, limit=200)
        total += val_in
        lo = r_inner
    else:
        lo = zt - k
    hi = min(1.0, zt + k)
    if hi > lo:
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)

        def integrand(u):
            r = mid - half * np.cos(u)
            arg = np.clip((r * r + zt * zt - k * k) / (2.0 * r * zt), -1.0, 1.0)
            return 2.0 * r * I(r) * np.arccos(arg) * half * np.sin(u)

        val_ring, _ = quad(integrand, 0.0, np.pi,
                           epsabs=1e-13, epsrel=1e-13, limit=300)
        total += val_ring
    return 1.0 - I0 * total


def _reference_power2(z, k, c, a):
    return np.array([_reference_power2_scalar(zi, k, c, a) for zi in z])


class TestPower2Kernel(TestCase):

    def test_accuracy_against_radial_reference(self):
        c, a = 0.69, 0.62
        for k, tol in ((0.01, 1e-7), (0.1, 2e-7), (0.2, 1e-6), (0.5, 5e-6)):
            z = np.array([
                -1.05, 0.0, 0.5 * k, k, 0.5,
                1.0 - k - 1e-4, 1.0 - k + 1e-4,
                1.0 - 0.5 * k, 1.0, 1.0 + 0.5 * k,
                1.0 + k - 1e-4, 1.0 + k + 1e-4, 100.0,
            ])
            ref = _reference_power2(z, k, c, a)
            got = power2(z, k, c, a)
            err = np.max(np.abs(got - ref))
            self.assertLess(
                err, tol,
                msg=f"k={k}: max flux error {err:.2e} exceeds {tol:.2e}",
            )

    def test_unbiased_stellar_density_recovery(self):
        c, a = 0.69, 0.62
        k0, b0, R0 = 0.1, 0.3, 0.1
        W = np.sqrt((1.0 + k0) ** 2 - b0 ** 2) * R0 / np.pi
        t = np.linspace(-0.55 * W, 0.55 * W, 401)

        def lc(fn, k, b, R):
            ph = 2.0 * np.pi * t
            z = np.sqrt(np.sin(ph) ** 2 + (b * R * np.cos(ph)) ** 2) / R
            return fn(z, k, c, a)

        y_true = lc(_reference_power2, k0, b0, R0)
        res = least_squares(
            lambda x: (lc(power2, x[0], x[1], x[2]) - y_true) * 1e4,
            [k0, b0, R0],
            xtol=1e-12,
            ftol=1e-12,
        )
        dR_rel = abs(res.x[2] / R0 - 1.0)
        drho_rel = abs((R0 / res.x[2]) ** 3 - 1.0)
        self.assertLess(dR_rel, 5e-6)
        self.assertLess(drho_rel, 1.5e-5)

    def test_legacy_qpower2_preserved(self):
        z = np.linspace(0.0, 1.2, 25)
        f = qpower2(z, 0.1, 0.5, 0.7)
        self.assertEqual(f.shape, z.shape)
        self.assertAlmostEqual(f[-1], 1.0, places=12)
        self.assertLess(f[0], 1.0)

    def test_kernel_selector(self):
        self.assertIs(_get_power2_kernel('power2'), power2)
        self.assertIs(_get_power2_kernel('qpower2'), qpower2)
        with self.assertRaises(ValueError):
            _get_power2_kernel('unknown')
