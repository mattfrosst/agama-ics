"""
Rotate a snapshot into the frame of the stellar disc, for runs in which the disc tilts or
precesses (e.g. in a tilted triaxial halo, tilted_halo.py). Fixed-frame measurements of such a
disc are contaminated by the tilt: a disc inclined by i projects face-on as an ellipse with axis
ratio cos(i), which alone gives A2 ~ 0.1 at i = 35 deg, and its rotation velocity leaks into
|z| and v_z.

Frame: origin at the disc centre of mass / mean velocity; z' along the angular momentum of disc
particles within r < rmax of the centre; x' = the fixed x axis projected into the disc plane (so
the azimuth is continuous between snapshots), y' = z' x x'.
"""
import numpy as np


def disc_frame(pos, vel, mass, rmax=4.0):
    """Returns (centre, vcentre, M) with M a 3x3 matrix whose columns are the disc-frame axes in
    fixed-frame coordinates, so that pos_disc = (pos - centre) @ M."""
    xc = np.average(pos, axis=0, weights=mass)
    vc = np.average(vel, axis=0, weights=mass)
    p, v = pos - xc, vel - vc
    s = np.sum(p ** 2, axis=1) < rmax ** 2
    L = np.sum(np.cross(p[s], v[s]) * mass[s, None], axis=0)
    e3 = L / np.linalg.norm(L)
    x = np.array([1.0, 0, 0]) if abs(e3[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = x - x.dot(e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return xc, vc, np.column_stack((e1, e2, e3))


def tilt_angles(M):
    """Inclination of the disc normal from the fixed z axis and its azimuth [deg]."""
    n = M[:, 2]
    return np.degrees(np.arccos(np.clip(n[2], -1, 1))), np.degrees(np.arctan2(n[1], n[0]))


def to_disc_frame(M, xc, vc, pos, vel):
    return (pos - xc) @ M, (vel - vc) @ M
