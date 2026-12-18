# -*- coding: utf-8 -*-
"""
dq0 transformation in the convention of the KTH course EJ2201, Lecture 10 (L. Peretti, "Reference frames and
space vectors for three-phase systems"), the same functions as IM/imdq/cage.py:

    vartheta : electrical angle from the phase-a axis to the d axis (d axis = magnet (north-pole) axis of pole 0)
    order    : d, q, 0
    gain     : 2/3, amplitude invariant (peak values kept)
    space vector g = g_d + j g_q = (g_alpha + j g_beta) exp(-j vartheta)

    [g_d, g_q, g_0] = T_abc_dq0(vartheta) [g_a, g_b, g_c]
    i_a = i_d cos(vartheta) - i_q sin(vartheta) + i_0, b and c with vartheta - 2 pi/3, vartheta - 4 pi/3

The IPMSM FEMM pipeline and opt/dq.py use the same axes and gain (I_d, I_q peak, psi_d, psi_q); pmdq only makes the
angle origin (vartheta from a to d), the order (d, q, 0) and the zero-sequence row explicit.
"""
from __future__ import annotations

import numpy as np

__all__ = ["T_abc_dq0", "T_dq0_abc", "dq0", "abc"]

_A = 2 * np.pi / 3


def T_abc_dq0(vt: float) -> np.ndarray:
    """[g_d, g_q, g_0] = T_abc_dq0(vartheta) @ [g_a, g_b, g_c]  (Lecture 10, slide 27)."""
    return (2 / 3) * np.array([
        [np.cos(vt), np.cos(vt - _A), np.cos(vt - 2 * _A)],
        [-np.sin(vt), -np.sin(vt - _A), -np.sin(vt - 2 * _A)],
        [0.5, 0.5, 0.5],
    ])


def T_dq0_abc(vt: float) -> np.ndarray:
    """inverse of T_abc_dq0 (Lecture 10, slide 28)."""
    return np.array([
        [np.cos(vt), -np.sin(vt), 1.0],
        [np.cos(vt - _A), -np.sin(vt - _A), 1.0],
        [np.cos(vt - 2 * _A), -np.sin(vt - 2 * _A), 1.0],
    ])


def dq0(g_abc, vt):
    return T_abc_dq0(vt) @ np.asarray(g_abc, float)


def abc(g_dq0, vt):
    g = np.zeros(3)
    g[:len(g_dq0)] = g_dq0
    return T_dq0_abc(vt) @ g
