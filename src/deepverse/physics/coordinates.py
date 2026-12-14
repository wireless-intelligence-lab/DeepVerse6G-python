"""Canonical coordinate system and 3D Euler rotations for DeepVerse.

Canonical Coordinate Convention (3GPP TR 38.901 / Wireless InSite compatible)
-----------------------------------------------------------------------------
- Global Cartesian axes: right-handed ``(x, y, z)``.
- Unrotated antenna panel lies in the ``y-z`` plane with boresight pointing along ``+x``,
  horizontal elements distributed along ``+y``, and vertical elements along ``+z``.
- Spherical angles:
  - Zenith (polar) angle ``theta`` in ``[0, pi]`` measured from ``+z`` (horizon is ``pi/2``).
  - Azimuth angle ``phi`` in ``[-pi, pi]`` measured from ``+x`` toward ``+y``.
  - Unit direction vector:
    ``u(theta, phi) = [sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)]``.
- Array orientation ``rotation = (gamma, beta, alpha)`` in degrees follows 3GPP TR 38.901
  Section 7.1.3 (and legacy 0.x ``Antenna.py``):
  - ``alpha``: bearing / yaw about ``+z``
  - ``beta``: downtilt / pitch about ``+y``
  - ``gamma``: slant / roll about ``+x``
  The Global-to-Local rotation transforming a GCS direction vector into the antenna LCS is:
  ``R_gcs_to_lcs = R_x(-gamma) @ R_y(-beta) @ R_z(-alpha) = (R_z(alpha) @ R_y(beta) @ R_x(gamma))^T``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def spherical_to_cartesian(
    theta: np.ndarray | float,
    phi: np.ndarray | float,
) -> np.ndarray:
    """Convert spherical zenith ``theta`` and azimuth ``phi`` (radians) to unit 3D vectors ``(..., 3)``."""
    theta_arr = np.asarray(theta, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    sin_t = np.sin(theta_arr)
    x = sin_t * np.cos(phi_arr)
    y = sin_t * np.sin(phi_arr)
    z = np.cos(theta_arr)
    return np.stack([x, y, z], axis=-1)


def cartesian_to_spherical(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3D direction vectors ``(..., 3)`` to spherical ``(theta, phi)`` in radians.

    ``theta`` lies in ``[0, pi]`` and ``phi`` lies in ``[-pi, pi]``.
    """
    vec = np.asarray(xyz, dtype=np.float64)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    unit = vec / safe_norm

    z = np.clip(unit[..., 2], -1.0, 1.0)
    theta = np.arccos(z)
    phi = np.arctan2(unit[..., 1], unit[..., 0])
    return theta, phi


def gcs_to_lcs_rotation(
    gamma_deg: float,
    beta_deg: float,
    alpha_deg: float,
) -> Rotation:
    """Build the 3GPP TR 38.901 Global-to-Local ``scipy.spatial.transform.Rotation``.

    Parameters
    ----------
    gamma_deg : float
        Slant / roll angle about the x-axis (degrees).
    beta_deg : float
        Downtilt / pitch angle about the y-axis (degrees).
    alpha_deg : float
        Bearing / yaw angle about the z-axis (degrees).
    """
    lcs_to_gcs = Rotation.from_euler(
        "ZYX",
        [float(alpha_deg), float(beta_deg), float(gamma_deg)],
        degrees=True,
    )
    return lcs_to_gcs.inv()


def lcs_to_gcs_rotation(
    gamma_deg: float,
    beta_deg: float,
    alpha_deg: float,
) -> Rotation:
    """Build the 3GPP TR 38.901 Local-to-Global ``scipy.spatial.transform.Rotation``."""
    return Rotation.from_euler(
        "ZYX",
        [float(alpha_deg), float(beta_deg), float(gamma_deg)],
        degrees=True,
    )


def rotate_spherical_angles(
    theta: np.ndarray,
    phi: np.ndarray,
    rotation_deg: tuple[float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform global spherical angles ``(theta, phi)`` (radians) into local antenna frame.

    Parameters
    ----------
    theta, phi : np.ndarray
        Global zenith and azimuth angles in radians.
    rotation_deg : tuple[float, float, float] | None
        Antenna orientation ``(gamma, beta, alpha)`` in degrees. If ``None``, returns copies unchanged.
    """
    theta_arr = np.asarray(theta, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    if rotation_deg is None:
        return theta_arr.copy(), phi_arr.copy()

    gamma_deg, beta_deg, alpha_deg = rotation_deg
    if gamma_deg == 0.0 and beta_deg == 0.0 and alpha_deg == 0.0:
        return theta_arr.copy(), phi_arr.copy()

    orig_shape = np.broadcast_shapes(theta_arr.shape, phi_arr.shape)
    if int(np.prod(orig_shape)) == 0:
        return np.empty(orig_shape, dtype=np.float64), np.empty(orig_shape, dtype=np.float64)

    rot = gcs_to_lcs_rotation(gamma_deg, beta_deg, alpha_deg)
    u_gcs = spherical_to_cartesian(
        np.broadcast_to(theta_arr, orig_shape),
        np.broadcast_to(phi_arr, orig_shape),
    )
    u_lcs = rot.apply(u_gcs.reshape(-1, 3)).reshape(*orig_shape, 3)
    return cartesian_to_spherical(u_lcs)
