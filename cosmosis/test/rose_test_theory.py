"""Theory module for the ROSE partial-emulation test: writes the theory
vector of rose_test_module.py to the block, for the likelihood to read."""
import numpy as np
from rose_test_module import X, model


def setup(options):
    return {}


def execute(block, config):
    block["rose_theory", "x"] = X
    block["rose_theory", "y"] = model(block["parameters", "p1"], block["parameters", "p2"])
    return 0
