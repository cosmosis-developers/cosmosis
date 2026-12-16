"""A tiny Gaussian likelihood for the ROSE sampler tests.

The theory vector is a smooth function of the two parameters, so a small
network learns it quickly, and the module is a GaussianLikelihood subclass, so
ROSE can emulate the whole pipeline. With from_block = T it instead reads the
theory vector written by rose_test_theory.py, for testing partial emulation.
"""
import numpy as np
from cosmosis.gaussian_likelihood import GaussianLikelihood

X = np.linspace(0.0, 1.0, 6)


def model(p1, p2):
    return 1.0 + p1 + p2 * X + 0.3 * p1 * X**2


class RoseTestLikelihood(GaussianLikelihood):
    like_name = "rose_test"
    x_section = "rose_theory"
    x_name = "x"
    y_section = "rose_theory"
    y_name = "y"

    def __init__(self, options):
        super().__init__(options)
        self.from_block = options.get_bool("from_block", False)

    def build_data(self):
        return X, model(0.3, -0.2)

    def build_covariance(self):
        return np.diag(np.full(X.size, 0.3**2))

    def extract_theory_points(self, block):
        if self.from_block:
            return super().extract_theory_points(block)
        return model(block["parameters", "p1"], block["parameters", "p2"])


setup, execute, cleanup = RoseTestLikelihood.build_module()
