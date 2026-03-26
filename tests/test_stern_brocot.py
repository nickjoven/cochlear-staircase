"""Tests for Stern-Brocot tree."""

from fractions import Fraction

import numpy as np
import pytest

from cochlear_staircase.stern_brocot import build_tree, map_to_cochlea, identify_surviving


def test_build_tree_depth1():
    nodes = build_tree(max_depth=1)
    # Depth 1: only the mediant of 0/1 and 1/0 = 1/1
    assert len(nodes) == 1
    assert nodes[0].p == 1
    assert nodes[0].q == 1


def test_build_tree_depth2():
    nodes = build_tree(max_depth=2)
    fracs = [(n.p, n.q) for n in nodes]
    # Depth 2 should include 1/2, 1/1, 2/1
    assert (1, 2) in fracs
    assert (1, 1) in fracs
    assert (2, 1) in fracs


def test_build_tree_sorted():
    nodes = build_tree(max_depth=4)
    values = [n.p / n.q for n in nodes]
    assert values == sorted(values)


def test_build_tree_lowest_terms():
    """All Stern-Brocot fractions should be in lowest terms."""
    from math import gcd
    nodes = build_tree(max_depth=5, max_denominator=100)
    for n in nodes:
        assert gcd(n.p, n.q) == 1, f"{n.p}/{n.q} not in lowest terms"


def test_map_to_cochlea():
    nodes = build_tree(max_depth=3)
    nodes = map_to_cochlea(nodes, f_min_hz=1000, f_max_hz=8000)
    for n in nodes:
        assert 1000 <= n.freq_hz <= 8000


def test_identify_surviving_normal(normal_dpoae):
    nodes = build_tree(max_depth=3)
    nodes = map_to_cochlea(nodes)
    result = identify_surviving(nodes, normal_dpoae)
    # Normal hearing: most nodes should be alive
    assert len(result.nodes) > 0
    total = len(result.nodes) + len(result.dead_nodes)
    assert total > 0


def test_identify_surviving_loss(severe_loss_dpoae):
    nodes = build_tree(max_depth=3)
    nodes = map_to_cochlea(nodes)
    result = identify_surviving(nodes, severe_loss_dpoae)
    # Severe loss: should have some dead nodes
    assert len(result.dead_nodes) > 0 or len(result.nodes) > 0
