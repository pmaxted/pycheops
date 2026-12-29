import numpy as np
from unittest import TestCase

from celerite2 import GaussianProcess

from pycheops.multivisit import CosineTerm

class TestCosineTerm(TestCase):

    def test_kernel_value(self):
        # k(tau) = sigma_j**2 cos(omega_j tau)
        omega_j, sigma_j = 2*np.pi/(98.725/1440), 2.8e-4
        term = CosineTerm(omega_j=omega_j, sigma_j=sigma_j)
        tau = np.array([0, 0.01, 0.03])
        k = term.get_value(tau)
        assert np.allclose(k, sigma_j**2*np.cos(omega_j*tau),
                           rtol=1e-12, atol=0)

    def test_marginal_likelihood(self):
        # The log-likelihood for CosineTerm kernels must equal the likelihood
        # with the coefficients of sin(j.Omega.t) and cos(j.Omega.t)
        # marginalised over independent Gaussian priors of standard
        # deviation sigma_j, i.e. covariance C + sigma_j**2 A A^T
        rng = np.random.default_rng(1)
        t = np.sort(rng.uniform(0, 0.5, 200))
        Omega = 2*np.pi/(98.725/1440)
        sigma_w = 2.5e-4
        y = (3e-4*np.sin(Omega*t) - 2e-4*np.cos(2*Omega*t) +
             rng.normal(0, sigma_w, t.size))
        sigma_j = np.std(y)
        nroll = 3
        kernel = CosineTerm(omega_j=Omega, sigma_j=sigma_j)
        for j in range(2, nroll+1):
            kernel = kernel + CosineTerm(omega_j=j*Omega, sigma_j=sigma_j)
        gp = GaussianProcess(kernel)
        yvar = np.full_like(t, sigma_w**2)
        gp.compute(t, diag=yvar, quiet=True)
        lnlike_gp = gp.log_likelihood(y)

        A = np.column_stack([f(j*Omega*t) for j in range(1, nroll+1)
                             for f in (np.sin, np.cos)])
        K = np.diag(yvar) + sigma_j**2 * A @ A.T
        _, logdet = np.linalg.slogdet(K)
        lnlike_dense = -0.5*(y @ np.linalg.solve(K, y) + logdet
                             + t.size*np.log(2*np.pi))
        assert abs(lnlike_gp - lnlike_dense) < 1e-6
