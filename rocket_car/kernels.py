"""Pure-float32 Numba rigid-body physics kernels for the vectorized rocket car simulator."""

from __future__ import annotations

import numpy as np
from numba import njit, prange, types


FASTMATH = {"contract", "reassoc", "arcp", "nsz"}

F0 = np.float32(0.0)
F1 = np.float32(1.0)
F2 = np.float32(2.0)
F3 = np.float32(3.0)
F05 = np.float32(0.5)
PI = np.float32(np.pi)
TWO_PI = np.float32(2.0 * np.pi)
EPS = np.float32(1e-6)
EPS_SQ = np.float32(1e-12)
BIG = np.float32(1e30)
INV_24 = np.float32(1.0 / 16777216.0)
INV_VEL = np.float32(1.0 / 50.0)
INV_ANGVEL = np.float32(1.0 / 10.0)
INV_GOAL = np.float32(1.0 / 50.0)
INV_HEIGHT = np.float32(1.0 / 20.0)
F4 = np.float32(4.0)
F15 = np.float32(15.0)
F180 = np.float32(180.0)
F10 = np.float32(10.0)
F_NEG_BIG = np.float32(-1e30)
F_MIN_PEN = np.float32(0.005)
F_SWEEP_PAD = np.float32(0.002)
F_SWEEP_THRESH_SQ = np.float32(0.0004)
F_REST_VN = np.float32(-1.0)
F_VT_EPS = np.float32(1e-4)
F_TIME_PEN = np.float32(0.005)
F_VEL_BRAKE = np.float32(0.5)
F_CAR_R = np.float32(2.65)
F_COL_THRESH = np.float32(0.35)
F_OBB_HX = np.float32(0.96)
F_OBB_HY = np.float32(0.535)
F_OBB_HZ = np.float32(2.15)
F_OBB_CY = np.float32(0.185)
F_SAT_EPS = np.float32(1e-5)
F_SAT_PAD = np.float32(0.002)
F_AA_THRESH = np.float32(0.9999)
F_INV_BIG = np.float32(1e12)


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _clamp_f32(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _smoothstep_f32(x):
    t = _clamp_f32(x, F0, F1)
    return t * t * (F3 - F2 * t)


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _rotl32(x, k):
    return np.uint32((x << np.uint32(k)) | (x >> np.uint32(32 - k)))


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _xoshiro128plus_next(s0, s1, s2, s3):
    res = np.uint32(s0 + s3)
    t = np.uint32(s1 << np.uint32(9))
    s2 = np.uint32(s2 ^ s0)
    s3 = np.uint32(s3 ^ s1)
    s1 = np.uint32(s1 ^ s2)
    s0 = np.uint32(s0 ^ s3)
    s2 = np.uint32(s2 ^ t)
    s3 = _rotl32(s3, 11)
    return res, s0, s1, s2, s3


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _rng_uniform(s0, s1, s2, s3):
    r, s0, s1, s2, s3 = _xoshiro128plus_next(s0, s1, s2, s3)
    u = np.float32(r >> np.uint32(8)) * INV_24
    return u, s0, s1, s2, s3


@njit(cache=True)
def seed_rng_kernel(rng_state, base_seed):
    """Deterministic per-car SplitMix64 -> xoshiro128+ seeding (independent of thread count)."""
    n = rng_state.shape[0]
    for i in range(n):
        z = np.uint64(base_seed) + np.uint64(i + 1) * np.uint64(0x9E3779B97F4A7C15)
        for j in range(2):
            z = np.uint64(z + np.uint64(0x9E3779B97F4A7C15))
            x = z
            x = np.uint64((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
            x = np.uint64((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
            x = np.uint64(x ^ (x >> np.uint64(31)))
            rng_state[i, 2 * j] = np.uint32(x & np.uint64(0xFFFFFFFF))
            rng_state[i, 2 * j + 1] = np.uint32(x >> np.uint64(32))
        # Ensure non-zero state
        if (
            rng_state[i, 0] == np.uint32(0)
            and rng_state[i, 1] == np.uint32(0)
            and rng_state[i, 2] == np.uint32(0)
            and rng_state[i, 3] == np.uint32(0)
        ):
            rng_state[i, 0] = np.uint32(1)


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _quat_to_mat(qw, qx, qy, qz):
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    r00 = F1 - F2 * (yy + zz)
    r01 = F2 * (xy - wz)
    r02 = F2 * (xz + wy)
    r10 = F2 * (xy + wz)
    r11 = F1 - F2 * (xx + zz)
    r12 = F2 * (yz - wx)
    r20 = F2 * (xz - wy)
    r21 = F2 * (yz + wx)
    r22 = F1 - F2 * (xx + yy)
    return r00, r01, r02, r10, r11, r12, r20, r21, r22


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _ray_box(ox, oy, oz, dx, dy, dz, max_t, cx, cy, cz, hx, hy, hz, rot_row):
    """Analytic ray vs OBB intersection. Returns (t, nx, ny, nz) or (BIG, 0, 0, 0)."""
    # Transform ray origin and direction into box local frame (R^T * v)
    rx = ox - cx
    ry = oy - cy
    rz = oz - cz
    b00 = rot_row[0]
    b01 = rot_row[1]
    b02 = rot_row[2]
    b10 = rot_row[3]
    b11 = rot_row[4]
    b12 = rot_row[5]
    b20 = rot_row[6]
    b21 = rot_row[7]
    b22 = rot_row[8]

    lox = b00 * rx + b10 * ry + b20 * rz
    loy = b01 * rx + b11 * ry + b21 * rz
    loz = b02 * rx + b12 * ry + b22 * rz

    ldx = b00 * dx + b10 * dy + b20 * dz
    ldy = b01 * dx + b11 * dy + b21 * dz
    ldz = b02 * dx + b12 * dy + b22 * dz

    tmin = F_NEG_BIG
    tmax = max_t
    hit_axis = np.int32(-1)
    hit_sign = F1

    # X slab
    if np.abs(ldx) < EPS:
        if lox < -hx or lox > hx:
            return BIG, F0, F0, F0
    else:
        inv_d = F1 / ldx
        t1 = (-hx - lox) * inv_d
        t2 = (hx - lox) * inv_d
        s = -F1
        if t1 > t2:
            tmp = t1
            t1 = t2
            t2 = tmp
            s = F1
        if t1 > tmin:
            tmin = t1
            hit_axis = np.int32(0)
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return BIG, F0, F0, F0

    # Y slab
    if np.abs(ldy) < EPS:
        if loy < -hy or loy > hy:
            return BIG, F0, F0, F0
    else:
        inv_d = F1 / ldy
        t1 = (-hy - loy) * inv_d
        t2 = (hy - loy) * inv_d
        s = -F1
        if t1 > t2:
            tmp = t1
            t1 = t2
            t2 = tmp
            s = F1
        if t1 > tmin:
            tmin = t1
            hit_axis = np.int32(1)
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return BIG, F0, F0, F0

    # Z slab
    if np.abs(ldz) < EPS:
        if loz < -hz or loz > hz:
            return BIG, F0, F0, F0
    else:
        inv_d = F1 / ldz
        t1 = (-hz - loz) * inv_d
        t2 = (hz - loz) * inv_d
        s = -F1
        if t1 > t2:
            tmp = t1
            t1 = t2
            t2 = tmp
            s = F1
        if t1 > tmin:
            tmin = t1
            hit_axis = np.int32(2)
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return BIG, F0, F0, F0

    if tmin < F0 or tmin > max_t or hit_axis < np.int32(0):
        return BIG, F0, F0, F0

    # Rotate local face normal back to world frame
    if hit_axis == np.int32(0):
        return tmin, b00 * hit_sign, b10 * hit_sign, b20 * hit_sign
    elif hit_axis == np.int32(1):
        return tmin, b01 * hit_sign, b11 * hit_sign, b21 * hit_sign
    else:
        return tmin, b02 * hit_sign, b12 * hit_sign, b22 * hit_sign


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _wrap_angle_f32(a):
    if a > PI:
        a = a - TWO_PI
    elif a < -PI:
        a = a + TWO_PI
    if a > PI:
        a = a - TWO_PI
    elif a < -PI:
        a = a + TWO_PI
    return a


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _ray_arc(ox, oy, oz, dx, dy, dz, max_t, cx, cy, cz, rot_row, p_row):
    """Analytic ray vs cylindrical arc slab (inner + outer shells + side caps)."""
    rx = ox - cx
    ry = oy - cy
    rz = oz - cz
    b00 = rot_row[0]
    b01 = rot_row[1]
    b02 = rot_row[2]
    b10 = rot_row[3]
    b11 = rot_row[4]
    b12 = rot_row[5]
    b20 = rot_row[6]
    b21 = rot_row[7]
    b22 = rot_row[8]

    lox = b00 * rx + b10 * ry + b20 * rz
    loy = b01 * rx + b11 * ry + b21 * rz
    loz = b02 * rx + b12 * ry + b22 * rz

    ldx = b00 * dx + b10 * dy + b20 * dz
    ldy = b01 * dx + b11 * dy + b21 * dz
    ldz = b02 * dx + b12 * dy + b22 * dz

    rad = p_row[0]
    half_w = p_row[1]
    half_t = p_row[2]
    th_c = p_row[3]
    th_h = p_row[4]
    r_out = rad + half_t
    r_in = rad - half_t
    if r_in < EPS:
        r_in = EPS

    best_t = max_t
    hit = False
    lnx = F0
    lny = F0
    lnz = F0

    a = ldy * ldy + ldz * ldz
    if a > EPS_SQ:
        b = F2 * (loy * ldy + loz * ldz)
        o_r2 = loy * loy + loz * loz
        inv_2a = F05 / a

        # Test outer shell (nsign=+1) and inner shell (nsign=-1)
        for shell in range(2):
            rc = r_out if shell == 0 else r_in
            nsign = F1 if shell == 0 else -F1
            c = o_r2 - rc * rc
            disc = b * b - F4 * a * c
            if disc >= F0:
                sd = np.sqrt(disc)
                for root_idx in range(2):
                    t = (-b - sd) * inv_2a if root_idx == 0 else (-b + sd) * inv_2a
                    if F0 <= t < best_t:
                        hx = lox + t * ldx
                        if np.abs(hx) <= half_w:
                            hy = loy + t * ldy
                            hz = loz + t * ldz
                            dth = _wrap_angle_f32(np.arctan2(hz, hy) - th_c)
                            if np.abs(dth) <= th_h:
                                inv_rc = nsign / rc
                                best_t = t
                                lnx = F0
                                lny = hy * inv_rc
                                lnz = hz * inv_rc
                                hit = True

    # Test side caps x = +/- half_w
    if np.abs(ldx) > EPS:
        inv_ldx = F1 / ldx
        r_in2 = r_in * r_in
        r_out2 = r_out * r_out
        for side in range(2):
            sx = half_w if side == 0 else -half_w
            t = (sx - lox) * inv_ldx
            if F0 <= t < best_t:
                hy = loy + t * ldy
                hz = loz + t * ldz
                r2 = hy * hy + hz * hz
                if r_in2 <= r2 <= r_out2:
                    dth = _wrap_angle_f32(np.arctan2(hz, hy) - th_c)
                    if np.abs(dth) <= th_h:
                        best_t = t
                        lnx = F1 if side == 0 else -F1
                        lny = F0
                        lnz = F0
                        hit = True

    if not hit:
        return BIG, F0, F0, F0

    wnx = b00 * lnx + b01 * lny + b02 * lnz
    wny = b10 * lnx + b11 * lny + b12 * lnz
    wnz = b20 * lnx + b21 * lny + b22 * lnz
    return best_t, wnx, wny, wnz


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _ray_hits_sphere(ox, oy, oz, dx, dy, dz, max_t, cx, cy, cz, r_sq):
    """Fast conservative ray-vs-sphere early-out."""
    rx = cx - ox
    ry = cy - oy
    rz = cz - oz
    proj = rx * dx + ry * dy + rz * dz
    if proj < F0:
        return (rx * rx + ry * ry + rz * rz) <= r_sq
    if proj > max_t:
        ex = rx - max_t * dx
        ey = ry - max_t * dy
        ez = rz - max_t * dz
        return (ex * ex + ey * ey + ez * ez) <= r_sq
    d2 = (rx * rx + ry * ry + rz * rz) - proj * proj
    return d2 <= r_sq


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _raycast_world(
    ox, oy, oz, dx, dy, dz, max_t,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
):
    """Raycast against all OBBs and cylindrical arcs. Returns (hit_t, nx, ny, nz)."""
    best_t = max_t
    bnx = F0
    bny = F0
    bnz = F0
    hit = False

    n_box = box_center.shape[0]
    for m in range(n_box):
        t, nx, ny, nz = _ray_box(
            ox, oy, oz, dx, dy, dz, best_t,
            box_center[m, 0], box_center[m, 1], box_center[m, 2],
            box_half[m, 0], box_half[m, 1], box_half[m, 2],
            box_rot[m],
        )
        if t < best_t:
            best_t = t
            bnx = nx
            bny = ny
            bnz = nz
            hit = True

    n_arc = arc_center.shape[0]
    for k in range(n_arc):
        if not _ray_hits_sphere(
            ox, oy, oz, dx, dy, dz, best_t,
            arc_bsphere[k, 0], arc_bsphere[k, 1], arc_bsphere[k, 2], arc_bsphere[k, 3],
        ):
            continue
        t, nx, ny, nz = _ray_arc(
            ox, oy, oz, dx, dy, dz, best_t,
            arc_center[k, 0], arc_center[k, 1], arc_center[k, 2],
            arc_rot[k], arc_params[k],
        )
        if t < best_t:
            best_t = t
            bnx = nx
            bny = ny
            bnz = nz
            hit = True

    if not hit:
        return BIG, F0, F0, F0
    return best_t, bnx, bny, bnz


@njit(fastmath=FASTMATH, cache=True, inline="always")
def _point_world_penetration(
    px, py, pz,
    box_center, box_half, box_rot, box_bsphere,
    arc_center, arc_rot, arc_params, arc_bsphere,
):
    """Test if world point is inside any OBB or arc slab.
    Returns (penetration > 0, nx, ny, nz) with outward surface normal.
    """
    best_pen = F0
    bnx = F0
    bny = F0
    bnz = F0

    n_box = box_center.shape[0]
    for m in range(n_box):
        rx = px - box_center[m, 0]
        ry = py - box_center[m, 1]
        rz = pz - box_center[m, 2]
        if rx * rx + ry * ry + rz * rz > box_bsphere[m, 3]:
            continue
        b00 = box_rot[m, 0]
        b01 = box_rot[m, 1]
        b02 = box_rot[m, 2]
        b10 = box_rot[m, 3]
        b11 = box_rot[m, 4]
        b12 = box_rot[m, 5]
        b20 = box_rot[m, 6]
        b21 = box_rot[m, 7]
        b22 = box_rot[m, 8]

        lx = b00 * rx + b10 * ry + b20 * rz
        ly = b01 * rx + b11 * ry + b21 * rz
        lz = b02 * rx + b12 * ry + b22 * rz

        dx = box_half[m, 0] - np.abs(lx)
        if dx <= F0:
            continue
        dy = box_half[m, 1] - np.abs(ly)
        if dy <= F0:
            continue
        dz = box_half[m, 2] - np.abs(lz)
        if dz <= F0:
            continue

        # Minimum penetration axis
        if dx <= dy and dx <= dz:
            pen = dx
            s = F1 if lx >= F0 else -F1
            nx = b00 * s
            ny = b10 * s
            nz = b20 * s
        elif dy <= dz:
            pen = dy
            s = F1 if ly >= F0 else -F1
            nx = b01 * s
            ny = b11 * s
            nz = b21 * s
        else:
            pen = dz
            s = F1 if lz >= F0 else -F1
            nx = b02 * s
            ny = b12 * s
            nz = b22 * s

        if pen > best_pen:
            best_pen = pen
            bnx = nx
            bny = ny
            bnz = nz

    n_arc = arc_center.shape[0]
    for k in range(n_arc):
        rx = px - arc_center[k, 0]
        ry = py - arc_center[k, 1]
        rz = pz - arc_center[k, 2]
        if rx * rx + ry * ry + rz * rz > arc_bsphere[k, 3]:
            continue
        b00 = arc_rot[k, 0]
        b01 = arc_rot[k, 1]
        b02 = arc_rot[k, 2]
        b10 = arc_rot[k, 3]
        b11 = arc_rot[k, 4]
        b12 = arc_rot[k, 5]
        b20 = arc_rot[k, 6]
        b21 = arc_rot[k, 7]
        b22 = arc_rot[k, 8]

        lx = b00 * rx + b10 * ry + b20 * rz
        half_w = arc_params[k, 1]
        d_side = half_w - np.abs(lx)
        if d_side <= F0:
            continue

        ly = b01 * rx + b11 * ry + b21 * rz
        lz = b02 * rx + b12 * ry + b22 * rz
        r = np.sqrt(ly * ly + lz * lz)
        rad = arc_params[k, 0]
        half_t = arc_params[k, 2]
        r_out = rad + half_t
        r_in = rad - half_t
        if r < r_in or r > r_out:
            continue

        dth = _wrap_angle_f32(np.arctan2(lz, ly) - arc_params[k, 3])
        if np.abs(dth) > arc_params[k, 4]:
            continue

        d_out = r_out - r
        d_in = r - r_in
        inv_r = F1 / (r + EPS)

        if d_out <= d_in and d_out <= d_side:
            pen = d_out
            lnx = F0
            lny = ly * inv_r
            lnz = lz * inv_r
        elif d_in <= d_side:
            pen = d_in
            lnx = F0
            lny = -ly * inv_r
            lnz = -lz * inv_r
        else:
            pen = d_side
            lnx = F1 if lx >= F0 else -F1
            lny = F0
            lnz = F0

        if pen > best_pen:
            best_pen = pen
            bnx = b00 * lnx + b01 * lny + b02 * lnz
            bny = b10 * lnx + b11 * lny + b12 * lnz
            bnz = b20 * lnx + b21 * lny + b22 * lnz

    return best_pen, bnx, bny, bnz


@njit(fastmath=FASTMATH, cache=True)
def _car_obb_vs_box_sat(
    cx, cy, cz,
    a00, a01, a02, a10, a11, a12, a20, a21, a22,
    bx, by, bz, bhx, bhy, bhz, brot,
):
    """Exact 3D OBB-vs-OBB Separating Axis Theorem (15 axes) for solid car body vs world box.

    Returns (penetration > 0, nx, ny, nz) where normal points from box -> car (push direction).
    Zero hollow gaps: a thin wall of ANY thickness can never slip between vertices or impale the car.
    """
    b00 = brot[0]
    b01 = brot[1]
    b02 = brot[2]
    b10 = brot[3]
    b11 = brot[4]
    b12 = brot[5]
    b20 = brot[6]
    b21 = brot[7]
    b22 = brot[8]

    # Vector from box center to car OBB center in world frame
    tx = cx - bx
    ty = cy - by
    tz = cz - bz

    # Transform t into car frame A
    ta0 = a00 * tx + a10 * ty + a20 * tz
    ta1 = a01 * tx + a11 * ty + a21 * tz
    ta2 = a02 * tx + a12 * ty + a22 * tz

    # R_ij = A_i . B_j
    r00 = a00 * b00 + a10 * b10 + a20 * b20
    r01 = a00 * b01 + a10 * b11 + a20 * b21
    r02 = a00 * b02 + a10 * b12 + a20 * b22
    r10 = a01 * b00 + a11 * b10 + a21 * b20
    r11 = a01 * b01 + a11 * b11 + a21 * b21
    r12 = a01 * b02 + a11 * b12 + a21 * b22
    r20 = a02 * b00 + a12 * b10 + a22 * b20
    r21 = a02 * b01 + a12 * b11 + a22 * b21
    r22 = a02 * b02 + a12 * b12 + a22 * b22

    ar00 = np.abs(r00) + F_SAT_EPS
    ar01 = np.abs(r01) + F_SAT_EPS
    ar02 = np.abs(r02) + F_SAT_EPS
    ar10 = np.abs(r10) + F_SAT_EPS
    ar11 = np.abs(r11) + F_SAT_EPS
    ar12 = np.abs(r12) + F_SAT_EPS
    ar20 = np.abs(r20) + F_SAT_EPS
    ar21 = np.abs(r21) + F_SAT_EPS
    ar22 = np.abs(r22) + F_SAT_EPS

    ahx = F_OBB_HX
    ahy = F_OBB_HY
    ahz = F_OBB_HZ

    min_pen = BIG
    nx = F0
    ny = F0
    nz = F0

    # --- 3 axes of A (car local X, Y, Z) ---
    # A0
    ra = ahx
    rb = bhx * ar00 + bhy * ar01 + bhz * ar02
    ov = ra + rb - np.abs(ta0)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if ta0 >= F0 else -F1
        nx = a00 * s
        ny = a10 * s
        nz = a20 * s

    # A1
    ra = ahy
    rb = bhx * ar10 + bhy * ar11 + bhz * ar12
    ov = ra + rb - np.abs(ta1)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if ta1 >= F0 else -F1
        nx = a01 * s
        ny = a11 * s
        nz = a21 * s

    # A2
    ra = ahz
    rb = bhx * ar20 + bhy * ar21 + bhz * ar22
    ov = ra + rb - np.abs(ta2)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if ta2 >= F0 else -F1
        nx = a02 * s
        ny = a12 * s
        nz = a22 * s

    # --- 3 axes of B (box local X, Y, Z) ---
    tb0 = b00 * tx + b10 * ty + b20 * tz
    ra = ahx * ar00 + ahy * ar10 + ahz * ar20
    ov = ra + bhx - np.abs(tb0)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if tb0 >= F0 else -F1
        nx = b00 * s
        ny = b10 * s
        nz = b20 * s

    tb1 = b01 * tx + b11 * ty + b21 * tz
    ra = ahx * ar01 + ahy * ar11 + ahz * ar21
    ov = ra + bhy - np.abs(tb1)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if tb1 >= F0 else -F1
        nx = b01 * s
        ny = b11 * s
        nz = b21 * s

    tb2 = b02 * tx + b12 * ty + b22 * tz
    ra = ahx * ar02 + ahy * ar12 + ahz * ar22
    ov = ra + bhz - np.abs(tb2)
    if ov <= F0:
        return F0, F0, F0, F0
    if ov < min_pen:
        min_pen = ov
        s = F1 if tb2 >= F0 else -F1
        nx = b02 * s
        ny = b12 * s
        nz = b22 * s

    # --- 9 cross-product axes A_i x B_j (needed for angled edge-vs-edge contacts) ---
    # A0 x B0..B2
    for j in range(3):
        if j == 0:
            rj0, rj1, rj2 = r00, r10, r20
            arj0, arj1, arj2 = ar00, ar10, ar20
            bjx, bjy, bjz = b00, b10, b20
            rb = bhy * ar02 + bhz * ar01
        elif j == 1:
            rj0, rj1, rj2 = r01, r11, r21
            arj0, arj1, arj2 = ar01, ar11, ar21
            bjx, bjy, bjz = b01, b11, b21
            rb = bhx * ar02 + bhz * ar00
        else:
            rj0, rj1, rj2 = r02, r12, r22
            arj0, arj1, arj2 = ar02, ar12, ar22
            bjx, bjy, bjz = b02, b12, b22
            rb = bhx * ar01 + bhy * ar00
        ra = ahy * arj2 + ahz * arj1
        dist = ta2 * rj1 - ta1 * rj2
        ov = ra + rb - np.abs(dist)
        if ov <= F0:
            return F0, F0, F0, F0
        lx = a10 * bjz - a20 * bjy
        ly = a20 * bjx - a00 * bjz
        lz = a00 * bjy - a10 * bjx
        l2 = lx * lx + ly * ly + lz * lz
        if l2 > F_SAT_EPS:
            inv_l = F1 / np.sqrt(l2)
            pen_n = ov * inv_l
            if pen_n < min_pen:
                min_pen = pen_n
                s = F1 if (tx * lx + ty * ly + tz * lz) >= F0 else -F1
                nx = lx * inv_l * s
                ny = ly * inv_l * s
                nz = lz * inv_l * s

    # A1 x B0..B2
    for j in range(3):
        if j == 0:
            rj0, rj1, rj2 = r00, r10, r20
            arj0, arj1, arj2 = ar00, ar10, ar20
            bjx, bjy, bjz = b00, b10, b20
            rb = bhy * ar12 + bhz * ar11
        elif j == 1:
            rj0, rj1, rj2 = r01, r11, r21
            arj0, arj1, arj2 = ar01, ar11, ar21
            bjx, bjy, bjz = b01, b11, b21
            rb = bhx * ar12 + bhz * ar10
        else:
            rj0, rj1, rj2 = r02, r12, r22
            arj0, arj1, arj2 = ar02, ar12, ar22
            bjx, bjy, bjz = b02, b12, b22
            rb = bhx * ar11 + bhy * ar10
        ra = ahx * arj2 + ahz * arj0
        dist = ta0 * rj2 - ta2 * rj0
        ov = ra + rb - np.abs(dist)
        if ov <= F0:
            return F0, F0, F0, F0
        lx = a11 * bjz - a21 * bjy
        ly = a21 * bjx - a01 * bjz
        lz = a01 * bjy - a11 * bjx
        l2 = lx * lx + ly * ly + lz * lz
        if l2 > F_SAT_EPS:
            inv_l = F1 / np.sqrt(l2)
            pen_n = ov * inv_l
            if pen_n < min_pen:
                min_pen = pen_n
                s = F1 if (tx * lx + ty * ly + tz * lz) >= F0 else -F1
                nx = lx * inv_l * s
                ny = ly * inv_l * s
                nz = lz * inv_l * s

    # A2 x B0..B2
    for j in range(3):
        if j == 0:
            rj0, rj1, rj2 = r00, r10, r20
            arj0, arj1, arj2 = ar00, ar10, ar20
            bjx, bjy, bjz = b00, b10, b20
            rb = bhy * ar22 + bhz * ar21
        elif j == 1:
            rj0, rj1, rj2 = r01, r11, r21
            arj0, arj1, arj2 = ar01, ar11, ar21
            bjx, bjy, bjz = b01, b11, b21
            rb = bhx * ar22 + bhz * ar20
        else:
            rj0, rj1, rj2 = r02, r12, r22
            arj0, arj1, arj2 = ar02, ar12, ar22
            bjx, bjy, bjz = b02, b12, b22
            rb = bhx * ar21 + bhy * ar20
        ra = ahx * arj1 + ahy * arj0
        dist = ta1 * rj0 - ta0 * rj1
        ov = ra + rb - np.abs(dist)
        if ov <= F0:
            return F0, F0, F0, F0
        lx = a12 * bjz - a22 * bjy
        ly = a22 * bjx - a02 * bjz
        lz = a02 * bjy - a12 * bjx
        l2 = lx * lx + ly * ly + lz * lz
        if l2 > F_SAT_EPS:
            inv_l = F1 / np.sqrt(l2)
            pen_n = ov * inv_l
            if pen_n < min_pen:
                min_pen = pen_n
                s = F1 if (tx * lx + ty * ly + tz * lz) >= F0 else -F1
                nx = lx * inv_l * s
                ny = ly * inv_l * s
                nz = lz * inv_l * s

    return min_pen, nx, ny, nz


@njit(fastmath=FASTMATH, cache=True)
def _write_obs_for_car(
    i,
    px, py, pz,
    r00, r01, r02, r10, r11, r12, r20, r21, r22,
    vx, vy, vz,
    wbx, wby, wbz,
    wc0, wc1, wc2, wc3,
    suction_s,
    actions,
    goal_x, goal_y, goal_z,
    obs_ray_dirs, obs_ray_max,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
    obs,
):
    """Write normalized 50-dim observation in place for car i (43..49 = hull collision sensors)."""
    # 0..2: body-frame linear velocity
    obs[i, 0] = _clamp_f32((r00 * vx + r10 * vy + r20 * vz) * INV_VEL, -F2, F2)
    obs[i, 1] = _clamp_f32((r01 * vx + r11 * vy + r21 * vz) * INV_VEL, -F2, F2)
    obs[i, 2] = _clamp_f32((r02 * vx + r12 * vy + r22 * vz) * INV_VEL, -F2, F2)

    # 3..5: body-frame angular velocity
    obs[i, 3] = _clamp_f32(wbx * INV_ANGVEL, -F2, F2)
    obs[i, 4] = _clamp_f32(wby * INV_ANGVEL, -F2, F2)
    obs[i, 5] = _clamp_f32(wbz * INV_ANGVEL, -F2, F2)

    # 6..8: gravity direction (0, -1, 0) in body frame = -row 1 of R
    obs[i, 6] = -r10
    obs[i, 7] = -r11
    obs[i, 8] = -r12

    # 9..11: goal position in body frame
    gx = goal_x - px
    gy = goal_y - py
    gz = goal_z - pz
    obs[i, 9] = _clamp_f32((r00 * gx + r10 * gy + r20 * gz) * INV_GOAL, -F2, F2)
    obs[i, 10] = _clamp_f32((r01 * gx + r11 * gy + r21 * gz) * INV_GOAL, -F2, F2)
    obs[i, 11] = _clamp_f32((r02 * gx + r12 * gy + r22 * gz) * INV_GOAL, -F2, F2)

    # 12: normalized height
    obs[i, 12] = _clamp_f32(py * INV_HEIGHT, -F2, F2)

    # 13..16: wheel contacts
    obs[i, 13] = wc0
    obs[i, 14] = wc1
    obs[i, 15] = wc2
    obs[i, 16] = wc3

    # 17: suction state
    obs[i, 17] = suction_s

    # 18..26: previous action (9 floats)
    for a_idx in range(9):
        obs[i, 18 + a_idx] = actions[i, a_idx]

    # 27..42: 16 distance rays in body frame
    inv_max = F1 / obs_ray_max
    for r_idx in range(16):
        bdx = obs_ray_dirs[r_idx, 0]
        bdy = obs_ray_dirs[r_idx, 1]
        bdz = obs_ray_dirs[r_idx, 2]
        wdx = r00 * bdx + r01 * bdy + r02 * bdz
        wdy = r10 * bdx + r11 * bdy + r12 * bdz
        wdz = r20 * bdx + r21 * bdy + r22 * bdz
        t, _, _, _ = _raycast_world(
            px, py, pz, wdx, wdy, wdz, obs_ray_max,
            box_center, box_half, box_rot,
            arc_center, arc_rot, arc_params, arc_bsphere,
        )
        if t < obs_ray_max:
            obs[i, 27 + r_idx] = t * inv_max
        else:
            obs[i, 27 + r_idx] = F1


@njit(parallel=True, fastmath=FASTMATH, cache=True)
def reset_all_kernel(
    pos, quat, vel, angvel,
    wheel_comp, wheel_contact, wheel_spin, wheel_steer,
    suction_strength, suction_normal, thruster_level,
    hull_collision,
    prev_action, step_count, rng_state,
    obs, rew, terminated, truncated, done,
    params, obs_ray_dirs,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
):
    """Reset all N cars in parallel using per-car RNG states."""
    n = pos.shape[0]
    spawn_x = params[30]
    spawn_y = params[31]
    spawn_z = params[32]
    spawn_pos_noise = params[33]
    spawn_yaw_noise = params[34]
    goal_x = params[35]
    goal_y = params[36]
    goal_z = params[37]
    obs_ray_max = params[28]

    for i in prange(n):
        s0 = rng_state[i, 0]
        s1 = rng_state[i, 1]
        s2 = rng_state[i, 2]
        s3 = rng_state[i, 3]

        u0, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
        u1, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
        u2, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)

        px = spawn_x + (u0 * F2 - F1) * spawn_pos_noise
        py = spawn_y
        pz = spawn_z + (u1 * F2 - F1) * spawn_pos_noise
        yaw = (u2 * F2 - F1) * spawn_yaw_noise
        half_yaw = F05 * yaw
        qw = np.cos(half_yaw)
        qx = F0
        qy = np.sin(half_yaw)
        qz = F0

        rng_state[i, 0] = s0
        rng_state[i, 1] = s1
        rng_state[i, 2] = s2
        rng_state[i, 3] = s3

        pos[i, 0] = px
        pos[i, 1] = py
        pos[i, 2] = pz
        quat[i, 0] = qw
        quat[i, 1] = qx
        quat[i, 2] = qy
        quat[i, 3] = qz
        vel[i, 0] = F0
        vel[i, 1] = F0
        vel[i, 2] = F0
        angvel[i, 0] = F0
        angvel[i, 1] = F0
        angvel[i, 2] = F0

        for w in range(4):
            wheel_comp[i, w] = F0
            wheel_contact[i, w] = F0
            wheel_spin[i, w] = F0
        wheel_steer[i, 0] = F0
        wheel_steer[i, 1] = F0

        suction_strength[i] = F0
        suction_normal[i, 0] = F0
        suction_normal[i, 1] = F1
        suction_normal[i, 2] = F0
        for th in range(6):
            thruster_level[i, th] = F0
        for cs in range(7):
            hull_collision[i, cs] = F0
            obs[i, 43 + cs] = F0
        for a_idx in range(9):
            prev_action[i, a_idx] = F0

        step_count[i] = np.int32(0)
        rew[i] = F0
        terminated[i] = False
        truncated[i] = False
        done[i] = False

        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_mat(qw, qx, qy, qz)
        _write_obs_for_car(
            i,
            px, py, pz,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            F0, F0, F0,
            F0, F0, F0,
            F0, F0, F0, F0,
            F0,
            prev_action,
            goal_x, goal_y, goal_z,
            obs_ray_dirs, obs_ray_max,
            box_center, box_half, box_rot,
            arc_center, arc_rot, arc_params, arc_bsphere,
            obs,
        )


@njit(parallel=True, fastmath=FASTMATH, cache=True)
def step_kernel(
    actions,
    substeps,
    max_episode_steps,
    auto_reset,
    # State arrays
    pos, quat, vel, angvel,
    wheel_comp, wheel_contact, wheel_spin, wheel_steer,
    suction_strength, suction_normal, thruster_level,
    hull_collision,
    prev_action, step_count, rng_state,
    # Output arrays
    obs, rew, terminated, truncated, done,
    # Static config & world arrays
    params, wheel_mounts, hull_points,
    thruster_pos, thruster_dir, thruster_force, obs_ray_dirs,
    box_center, box_half, box_rot, box_bsphere,
    arc_center, arc_rot, arc_params, arc_bsphere,
):
    """Advance all N cars by `substeps` physics substeps in a single parallel region."""
    n = pos.shape[0]

    # Unpack scalar physics parameters (all float32)
    dt = params[0]
    inv_mass = params[1]
    inv_ix = params[2]
    inv_iy = params[3]
    inv_iz = params[4]
    ix = params[5]
    iy = params[6]
    iz = params[7]
    gravity = params[8]
    lin_drag = params[9]
    ang_drag = params[10]
    wheel_radius = params[11]
    rest_len = params[12]
    k_susp = params[13]
    c_susp = params[14]
    drive_f_wheel = params[15]
    brake_f_wheel = params[16]
    max_steer = params[17]
    c_lat = params[18]
    mu_tire = params[19]
    hull_rest = params[20]
    hull_mu = params[21]
    hull_slop = params[22]
    hull_pos_corr = params[23]
    suc_max_f = params[24]
    suc_max_d = params[25]
    suc_min_cos = params[26]
    suc_ray_y = params[27]
    obs_ray_max = params[28]
    fall_y = params[29]
    spawn_x = params[30]
    spawn_y = params[31]
    spawn_z = params[32]
    spawn_pos_noise = params[33]
    spawn_yaw_noise = params[34]
    goal_x = params[35]
    goal_y = params[36]
    goal_z = params[37]
    goal_r2 = params[38] * params[38]

    wheel_ray_len = rest_len + wheel_radius
    inv_wheel_r = F1 / wheel_radius
    inv_suc_d = F1 / suc_max_d
    inv_suc_cos_span = F1 / (F1 - suc_min_cos)
    lin_damp_fac = _clamp_f32(F1 - lin_drag * dt, F0, F1)
    ang_damp_fac = _clamp_f32(F1 - ang_drag * dt, F0, F1)
    sweep_thresh_sq = F_SWEEP_THRESH_SQ

    for i in prange(n):
        # Load state into registers
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        qw = quat[i, 0]
        qx = quat[i, 1]
        qy = quat[i, 2]
        qz = quat[i, 3]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        wbx = angvel[i, 0]
        wby = angvel[i, 1]
        wbz = angvel[i, 2]

        ws0 = wheel_spin[i, 0]
        ws1 = wheel_spin[i, 1]
        ws2 = wheel_spin[i, 2]
        ws3 = wheel_spin[i, 3]
        wc0 = F0
        wc1 = F0
        wc2 = F0
        wc3 = F0
        wcomp0 = F0
        wcomp1 = F0
        wcomp2 = F0
        wcomp3 = F0

        # Clamp and unpack actions
        a_thr = _clamp_f32(actions[i, 0], -F1, F1)
        a_str = _clamp_f32(actions[i, 1], -F1, F1)
        t0 = _clamp_f32(actions[i, 2], F0, F1)
        t1 = _clamp_f32(actions[i, 3], F0, F1)
        t2 = _clamp_f32(actions[i, 4], F0, F1)
        t3 = _clamp_f32(actions[i, 5], F0, F1)
        t4 = _clamp_f32(actions[i, 6], F0, F1)
        t5 = _clamp_f32(actions[i, 7], F0, F1)
        a_suc = _clamp_f32(actions[i, 8], F0, F1)

        prev_action[i, 0] = a_thr
        prev_action[i, 1] = a_str
        prev_action[i, 2] = t0
        prev_action[i, 3] = t1
        prev_action[i, 4] = t2
        prev_action[i, 5] = t3
        prev_action[i, 6] = t4
        prev_action[i, 7] = t5
        prev_action[i, 8] = a_suc

        thruster_level[i, 0] = t0
        thruster_level[i, 1] = t1
        thruster_level[i, 2] = t2
        thruster_level[i, 3] = t3
        thruster_level[i, 4] = t4
        thruster_level[i, 5] = t5

        steer_ang = a_str * max_steer
        cos_str = np.cos(steer_ang)
        sin_str = np.sin(steer_ang)
        wheel_steer[i, 0] = steer_ang
        wheel_steer[i, 1] = steer_ang

        # Precompute body-frame thruster force & torque once per policy step
        tb_fx = F0
        tb_fy = F0
        tb_fz = F0
        tb_tx = F0
        tb_ty = F0
        tb_tz = F0
        for th_idx in range(6):
            if th_idx == 0:
                lv = t0
            elif th_idx == 1:
                lv = t1
            elif th_idx == 2:
                lv = t2
            elif th_idx == 3:
                lv = t3
            elif th_idx == 4:
                lv = t4
            else:
                lv = t5
            if lv > F0:
                fmag = lv * thruster_force[th_idx]
                fx_b = thruster_dir[th_idx, 0] * fmag
                fy_b = thruster_dir[th_idx, 1] * fmag
                fz_b = thruster_dir[th_idx, 2] * fmag
                tb_fx = tb_fx + fx_b
                tb_fy = tb_fy + fy_b
                tb_fz = tb_fz + fz_b
                rx_b = thruster_pos[th_idx, 0]
                ry_b = thruster_pos[th_idx, 1]
                rz_b = thruster_pos[th_idx, 2]
                tb_tx = tb_tx + (ry_b * fz_b - rz_b * fy_b)
                tb_ty = tb_ty + (rz_b * fx_b - rx_b * fz_b)
                tb_tz = tb_tz + (rx_b * fy_b - ry_b * fx_b)

        # Previous distance to goal (for delta-distance reward)
        dgx0 = goal_x - px
        dgy0 = goal_y - py
        dgz0 = goal_z - pz
        prev_dist = np.sqrt(dgx0 * dgx0 + dgy0 * dgy0 + dgz0 * dgz0)

        suc_s = F0
        suc_nx = F0
        suc_ny = F1
        suc_nz = F0

        # Per-side hull collision sensors + master non-wheel hull collision (accumulated over substeps)
        c_front = F0
        c_back = F0
        c_left = F0
        c_right = F0
        c_top = F0
        c_bot = F0
        c_any = F0

        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_mat(qw, qx, qy, qz)

        # ---- Physics substeps (all in registers) ----
        for _ in range(substeps):
            # Save previous pose for swept hull anti-tunnelling
            p_px = px
            p_py = py
            p_pz = pz
            pr00 = r00
            pr01 = r01
            pr02 = r02
            pr10 = r10
            pr11 = r11
            pr12 = r12
            pr20 = r20
            pr21 = r21
            pr22 = r22

            # World angular velocity
            wwx = r00 * wbx + r01 * wby + r02 * wbz
            wwy = r10 * wbx + r11 * wby + r12 * wbz
            wwz = r20 * wbx + r21 * wby + r22 * wbz

            # Accumulate world force (start with gravity + thrusters)
            fx_w = r00 * tb_fx + r01 * tb_fy + r02 * tb_fz
            fy_w = r10 * tb_fx + r11 * tb_fy + r12 * tb_fz - gravity / inv_mass
            fz_w = r20 * tb_fx + r21 * tb_fy + r22 * tb_fz

            # Accumulate body torque (start with thrusters)
            tx_b = tb_tx
            ty_b = tb_ty
            tz_b = tb_tz

            # --- Underbody suction ---
            suc_s = F0
            if a_suc > F0:
                # Ray from underbody (0, suc_ray_y, 0) along body -Y
                sox = px + r01 * suc_ray_y
                soy = py + r11 * suc_ray_y
                soz = pz + r21 * suc_ray_y
                sdx = -r01
                sdy = -r11
                sdz = -r21
                st, snx, sny, snz = _raycast_world(
                    sox, soy, soz, sdx, sdy, sdz, suc_max_d,
                    box_center, box_half, box_rot,
                    arc_center, arc_rot, arc_params, arc_bsphere,
                )
                if st < suc_max_d:
                    cos_a = r01 * snx + r11 * sny + r21 * snz
                    if cos_a > suc_min_cos:
                        fd = _smoothstep_f32(F1 - st * inv_suc_d)
                        fa = _smoothstep_f32((cos_a - suc_min_cos) * inv_suc_cos_span)
                        suc_s = a_suc * fd * fa
                        f_suc = suc_s * suc_max_f
                        fx_w = fx_w - f_suc * snx
                        fy_w = fy_w - f_suc * sny
                        fz_w = fz_w - f_suc * snz
                        suc_nx = snx
                        suc_ny = sny
                        suc_nz = snz

            # --- Four raycast wheels ---
            wc0 = F0
            wc1 = F0
            wc2 = F0
            wc3 = F0
            wcomp0 = F0
            wcomp1 = F0
            wcomp2 = F0
            wcomp3 = F0

            # Body -Y ray direction in world frame
            wdx = -r01
            wdy = -r11
            wdz = -r21

            for w in range(4):
                mx = wheel_mounts[w, 0]
                my = wheel_mounts[w, 1]
                mz = wheel_mounts[w, 2]

                # World offset and mount position
                rmx = r00 * mx + r01 * my + r02 * mz
                rmy = r10 * mx + r11 * my + r12 * mz
                rmz = r20 * mx + r21 * my + r22 * mz
                wox = px + rmx
                woy = py + rmy
                woz = pz + rmz

                wt, wnx, wny, wnz = _raycast_world(
                    wox, woy, woz, wdx, wdy, wdz, wheel_ray_len,
                    box_center, box_half, box_rot,
                    arc_center, arc_rot, arc_params, arc_bsphere,
                )

                if wt < wheel_ray_len:
                    comp = wheel_ray_len - wt
                    if comp > rest_len:
                        comp = rest_len
                    # Contact point offset from CoM in world frame
                    rcx = rmx + wdx * wt
                    rcy = rmy + wdy * wt
                    rcz = rmz + wdz * wt

                    # Velocity of contact point in world frame
                    vpx = vx + (wwy * rcz - wwz * rcy)
                    vpy = vy + (wwz * rcx - wwx * rcz)
                    vpz = vz + (wwx * rcy - wwy * rcx)

                    # Suspension spring-damper along surface normal
                    vn = vpx * wnx + vpy * wny + vpz * wnz
                    fn = k_susp * comp - c_susp * vn
                    if fn < F0:
                        fn = F0

                    if fn > F0:
                        # Wheel forward direction in body frame (steered for front wheels 0, 1)
                        if w < 2:
                            bfx = sin_str
                            bfz = cos_str
                        else:
                            bfx = F0
                            bfz = F1
                        wfx = r00 * bfx + r02 * bfz
                        wfy = r10 * bfx + r12 * bfz
                        wfz = r20 * bfx + r22 * bfz

                        # Project wheel forward onto contact plane
                        dot_fn = wfx * wnx + wfy * wny + wfz * wnz
                        pfx = wfx - dot_fn * wnx
                        pfy = wfy - dot_fn * wny
                        pfz = wfz - dot_fn * wnz
                        pf_len = np.sqrt(pfx * pfx + pfy * pfy + pfz * pfz) + EPS
                        inv_pf = F1 / pf_len
                        pfx = pfx * inv_pf
                        pfy = pfy * inv_pf
                        pfz = pfz * inv_pf

                        # Lateral direction = normal x forward
                        plx = wny * pfz - wnz * pfy
                        ply = wnz * pfx - wnx * pfz
                        plz = wnx * pfy - wny * pfx

                        v_long = vpx * pfx + vpy * pfy + vpz * pfz
                        v_lat = vpx * plx + vpy * ply + vpz * plz

                        # Drive / brake longitudinal force
                        if a_thr >= F0:
                            f_long = a_thr * drive_f_wheel
                        else:
                            # Brake if moving forward, reverse if slow/backward
                            if v_long > F_VEL_BRAKE:
                                f_long = a_thr * brake_f_wheel
                            else:
                                f_long = a_thr * drive_f_wheel * F05

                        # Mild rolling resistance to prevent drift at rest
                        f_long = f_long - F180 * v_long

                        # Lateral cornering force (clamped to avoid overshoot at low speed)
                        f_lat = -c_lat * v_lat

                        # Coulomb friction circle limit
                        max_ft = mu_tire * fn
                        ft_sq = f_long * f_long + f_lat * f_lat
                        if ft_sq > max_ft * max_ft:
                            scale = max_ft / (np.sqrt(ft_sq) + EPS)
                            f_long = f_long * scale
                            f_lat = f_lat * scale

                        # Total world force from this wheel
                        twx = fn * wnx + f_long * pfx + f_lat * plx
                        twy = fn * wny + f_long * pfy + f_lat * ply
                        twz = fn * wnz + f_long * pfz + f_lat * plz

                        fx_w = fx_w + twx
                        fy_w = fy_w + twy
                        fz_w = fz_w + twz

                        # Torque in world frame -> rotate to body frame
                        qtx = rcy * twz - rcz * twy
                        qty = rcz * twx - rcx * twz
                        qtz = rcx * twy - rcy * twx
                        tx_b = tx_b + (r00 * qtx + r10 * qty + r20 * qtz)
                        ty_b = ty_b + (r01 * qtx + r11 * qty + r21 * qtz)
                        tz_b = tz_b + (r02 * qtx + r12 * qty + r22 * qtz)

                        # Update wheel spin from ground speed
                        dspin = v_long * inv_wheel_r * dt
                        if w == 0:
                            ws0 = ws0 + dspin
                            wc0 = F1
                            wcomp0 = comp
                        elif w == 1:
                            ws1 = ws1 + dspin
                            wc1 = F1
                            wcomp1 = comp
                        elif w == 2:
                            ws2 = ws2 + dspin
                            wc2 = F1
                            wcomp2 = comp
                        else:
                            ws3 = ws3 + dspin
                            wc3 = F1
                            wcomp3 = comp
                else:
                    # Airborne wheel spin response
                    dspin = a_thr * F15 * dt
                    if w == 0:
                        ws0 = ws0 + dspin
                    elif w == 1:
                        ws1 = ws1 + dspin
                    elif w == 2:
                        ws2 = ws2 + dspin
                    else:
                        ws3 = ws3 + dspin

            # --- Semi-implicit Euler integration ---
            vx = (vx + fx_w * inv_mass * dt) * lin_damp_fac
            vy = (vy + fy_w * inv_mass * dt) * lin_damp_fac
            vz = (vz + fz_w * inv_mass * dt) * lin_damp_fac

            # Euler's equations in body frame: alpha = I^-1 (tau - w x (I w))
            iwx = ix * wbx
            iwy = iy * wby
            iwz = iz * wbz
            gx_b = wby * iwz - wbz * iwy
            gy_b = wbz * iwx - wbx * iwz
            gz_b = wbx * iwy - wby * iwx

            wbx = (wbx + (tx_b - gx_b) * inv_ix * dt) * ang_damp_fac
            wby = (wby + (ty_b - gy_b) * inv_iy * dt) * ang_damp_fac
            wbz = (wbz + (tz_b - gz_b) * inv_iz * dt) * ang_damp_fac

            px = px + vx * dt
            py = py + vy * dt
            pz = pz + vz * dt

            # Quaternion integration: dq = 0.5 * q * (0, wb)
            dqw = F05 * (-qx * wbx - qy * wby - qz * wbz)
            dqx = F05 * (qw * wbx + qy * wbz - qz * wby)
            dqy = F05 * (qw * wby - qx * wbz + qz * wbx)
            dqz = F05 * (qw * wbz + qx * wby - qy * wbx)
            qw = qw + dqw * dt
            qx = qx + dqx * dt
            qy = qy + dqy * dt
            qz = qz + dqz * dt
            inv_qn = F1 / (np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + EPS)
            qw = qw * inv_qn
            qx = qx * inv_qn
            qy = qy * inv_qn
            qz = qz * inv_qn

            r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_mat(qw, qx, qy, qz)

            # --- Hull contacts (car-level broadphase + swept anti-tunnelling + static penetration) ---
            n_box = box_center.shape[0]
            n_arc = arc_center.shape[0]
            has_hull_cand = False
            if n_box > 0 or n_arc > 0:
                cmx = F05 * (p_px + px)
                cmy = F05 * (p_py + py)
                cmz = F05 * (p_pz + pz)
                cdx = px - p_px
                cdy = py - p_py
                cdz = pz - p_pz
                car_r = F_CAR_R + F05 * np.sqrt(cdx * cdx + cdy * cdy + cdz * cdz)
                for m in range(n_box):
                    bx = cmx - box_center[m, 0]
                    by = cmy - box_center[m, 1]
                    bz = cmz - box_center[m, 2]
                    lx = box_rot[m, 0] * bx + box_rot[m, 3] * by + box_rot[m, 6] * bz
                    if np.abs(lx) <= box_half[m, 0] + car_r:
                        ly = box_rot[m, 1] * bx + box_rot[m, 4] * by + box_rot[m, 7] * bz
                        if np.abs(ly) <= box_half[m, 1] + car_r:
                            lz = box_rot[m, 2] * bx + box_rot[m, 5] * by + box_rot[m, 8] * bz
                            if np.abs(lz) <= box_half[m, 2] + car_r:
                                has_hull_cand = True
                                break
                if not has_hull_cand:
                    for k in range(n_arc):
                        ax = cmx - arc_bsphere[k, 0]
                        ay = cmy - arc_bsphere[k, 1]
                        az = cmz - arc_bsphere[k, 2]
                        r_sum = car_r + np.sqrt(arc_bsphere[k, 3])
                        if ax * ax + ay * ay + az * az <= r_sum * r_sum:
                            has_hull_cand = True
                            break

            corr_x = F0
            corr_y = F0
            corr_z = F0
            n_static_hits = np.int32(0)
            sweep_x = F0
            sweep_y = F0
            sweep_z = F0

            if has_hull_cand:
              for hp in range(10):
                hbx = hull_points[hp, 0]
                hby = hull_points[hp, 1]
                hbz = hull_points[hp, 2]

                # Current world position of hull point
                rhx = r00 * hbx + r01 * hby + r02 * hbz
                rhy = r10 * hbx + r11 * hby + r12 * hbz
                rhz = r20 * hbx + r21 * hby + r22 * hbz
                hcx = px + rhx
                hcy = py + rhy
                hcz = pz + rhz

                # Previous world position of hull point
                hpx = p_px + (pr00 * hbx + pr01 * hby + pr02 * hbz)
                hpy = p_py + (pr10 * hbx + pr11 * hby + pr12 * hbz)
                hpz = p_pz + (pr20 * hbx + pr21 * hby + pr22 * hbz)

                sdx = hcx - hpx
                sdy = hcy - hpy
                sdz = hcz - hpz
                sdist_sq = sdx * sdx + sdy * sdy + sdz * sdz

                pen = F0
                cnx = F0
                cny = F0
                cnz = F0
                is_swept = False

                # Swept check catches thin walls at high speed
                if sdist_sq > sweep_thresh_sq:
                    sdist = np.sqrt(sdist_sq)
                    inv_sd = F1 / sdist
                    st, snx, sny, snz = _raycast_world(
                        hpx, hpy, hpz, sdx * inv_sd, sdy * inv_sd, sdz * inv_sd, sdist,
                        box_center, box_half, box_rot,
                        arc_center, arc_rot, arc_params, arc_bsphere,
                    )
                    if st < sdist:
                        # Penetration past entry surface
                        hit_x = hpx + sdx * inv_sd * st
                        hit_y = hpy + sdy * inv_sd * st
                        hit_z = hpz + sdz * inv_sd * st
                        pen = -((hcx - hit_x) * snx + (hcy - hit_y) * sny + (hcz - hit_z) * snz)
                        if pen < F_MIN_PEN:
                            pen = F_MIN_PEN
                        cnx = snx
                        cny = sny
                        cnz = snz
                        is_swept = True

                # Static penetration fallback (handles resting & slow contacts)
                if pen <= F0:
                    pen, cnx, cny, cnz = _point_world_penetration(
                        hcx, hcy, hcz,
                        box_center, box_half, box_rot, box_bsphere,
                        arc_center, arc_rot, arc_params, arc_bsphere,
                    )

                if pen > F0:
                    # Normal in body frame (inward reaction force normal on the car)
                    nbx = r00 * cnx + r10 * cny + r20 * cnz
                    nby = r01 * cnx + r11 * cny + r21 * cnz
                    nbz = r02 * cnx + r12 * cny + r22 * cnz

                    # Record per-side + master non-wheel hull collision detectors
                    c_any = F1
                    if nbz < -F_COL_THRESH:
                        c_front = F1
                    if nbz > F_COL_THRESH:
                        c_back = F1
                    if nbx < -F_COL_THRESH:
                        c_left = F1
                    if nbx > F_COL_THRESH:
                        c_right = F1
                    if nby < -F_COL_THRESH:
                        c_top = F1
                    if nby > F_COL_THRESH:
                        c_bot = F1

                    # World angular velocity (updated as impulses apply)
                    wwx = r00 * wbx + r01 * wby + r02 * wbz
                    wwy = r10 * wbx + r11 * wby + r12 * wbz
                    wwz = r20 * wbx + r21 * wby + r22 * wbz

                    vpx = vx + (wwy * rhz - wwz * rhy)
                    vpy = vy + (wwz * rhx - wwx * rhz)
                    vpz = vz + (wwx * rhy - wwy * rhx)
                    vn = vpx * cnx + vpy * cny + vpz * cnz

                    if vn < F0:
                        # r_b x n_b
                        rn_x = hby * nbz - hbz * nby
                        rn_y = hbz * nbx - hbx * nbz
                        rn_z = hbx * nby - hby * nbx

                        denom = inv_mass + rn_x * rn_x * inv_ix + rn_y * rn_y * inv_iy + rn_z * rn_z * inv_iz
                        # Zero restitution for gentle resting contacts to eliminate jitter
                        e = hull_rest if vn < F_REST_VN else F0
                        jn = -(F1 + e) * vn / (denom + EPS)
                        if jn < F0:
                            jn = F0

                        vx = vx + jn * cnx * inv_mass
                        vy = vy + jn * cny * inv_mass
                        vz = vz + jn * cnz * inv_mass
                        wbx = wbx + jn * rn_x * inv_ix
                        wby = wby + jn * rn_y * inv_iy
                        wbz = wbz + jn * rn_z * inv_iz

                        # Coulomb friction impulse
                        vtx = vpx - vn * cnx
                        vty = vpy - vn * cny
                        vtz = vpz - vn * cnz
                        vt_len = np.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                        if vt_len > F_VT_EPS:
                            inv_vt = F1 / vt_len
                            tx_w = vtx * inv_vt
                            ty_w = vty * inv_vt
                            tz_w = vtz * inv_vt

                            tbx = r00 * tx_w + r10 * ty_w + r20 * tz_w
                            tby = r01 * tx_w + r11 * ty_w + r21 * tz_w
                            tbz = r02 * tx_w + r12 * ty_w + r22 * tz_w
                            rt_x = hby * tbz - hbz * tby
                            rt_y = hbz * tbx - hbx * tbz
                            rt_z = hbx * tby - hby * tbx

                            denom_t = inv_mass + rt_x * rt_x * inv_ix + rt_y * rt_y * inv_iy + rt_z * rt_z * inv_iz
                            jt = -vt_len / (denom_t + EPS)
                            max_jt = hull_mu * jn
                            if jt < -max_jt:
                                jt = -max_jt
                            elif jt > max_jt:
                                jt = max_jt

                            vx = vx + jt * tx_w * inv_mass
                            vy = vy + jt * ty_w * inv_mass
                            vz = vz + jt * tz_w * inv_mass
                            wbx = wbx + jt * rt_x * inv_ix
                            wby = wby + jt * rt_y * inv_iy
                            wbz = wbz + jt * rt_z * inv_iz

                    # Position correction: full pushback for swept hits (anti-tunnelling), gentle Baumgarte for static
                    if is_swept:
                        need = pen + F_SWEEP_PAD
                        already = sweep_x * cnx + sweep_y * cny + sweep_z * cnz
                        if need > already:
                            diff = need - already
                            sweep_x = sweep_x + diff * cnx
                            sweep_y = sweep_y + diff * cny
                            sweep_z = sweep_z + diff * cnz
                    elif pen > hull_slop:
                        n_static_hits = n_static_hits + np.int32(1)
                        pc = (pen - hull_slop) * hull_pos_corr
                        corr_x = corr_x + cnx * pc
                        corr_y = corr_y + cny * pc
                        corr_z = corr_z + cnz * pc

            px = px + sweep_x
            py = py + sweep_y
            pz = pz + sweep_z
            if n_static_hits > np.int32(0):
                inv_hits = F1 / np.float32(n_static_hits)
                px = px + corr_x * inv_hits
                py = py + corr_y * inv_hits
                pz = pz + corr_z * inv_hits

            # --- Exact solid Car-OBB vs World-Box SAT (eliminates ALL thin-wall straddling & impaling!) ---
            if has_hull_cand and n_box > 0:
                for m in range(n_box):
                    ocx = px + r01 * F_OBB_CY
                    ocy = py + r11 * F_OBB_CY
                    ocz = pz + r21 * F_OBB_CY
                    dx_b = ocx - box_center[m, 0]
                    dy_b = ocy - box_center[m, 1]
                    dz_b = ocz - box_center[m, 2]
                    # Fast sphere cull against box
                    r_b = F_CAR_R + box_half[m, 0] + box_half[m, 1] + box_half[m, 2]
                    if dx_b * dx_b + dy_b * dy_b + dz_b * dz_b > r_b * r_b:
                        continue
                    spen, snx, sny, snz = _car_obb_vs_box_sat(
                        ocx, ocy, ocz,
                        r00, r01, r02, r10, r11, r12, r20, r21, r22,
                        box_center[m, 0], box_center[m, 1], box_center[m, 2],
                        box_half[m, 0], box_half[m, 1], box_half[m, 2],
                        box_rot[m],
                    )
                    if spen > hull_slop:
                        # Immediate solid MTV separation so car can NEVER straddle or pass through a wall
                        push = spen - hull_slop + F_SAT_PAD
                        px = px + snx * push
                        py = py + sny * push
                        pz = pz + snz * push
                        # Update collision sensors in body frame
                        snbx = r00 * snx + r10 * sny + r20 * snz
                        snby = r01 * snx + r11 * sny + r21 * snz
                        snbz = r02 * snx + r12 * sny + r22 * snz
                        c_any = F1
                        if snbz < -F_COL_THRESH:
                            c_front = F1
                        if snbz > F_COL_THRESH:
                            c_back = F1
                        if snbx < -F_COL_THRESH:
                            c_left = F1
                        if snbx > F_COL_THRESH:
                            c_right = F1
                        if snby < -F_COL_THRESH:
                            c_top = F1
                        if snby > F_COL_THRESH:
                            c_bot = F1
                        # Cancel inward velocity along MTV normal
                        svn = vx * snx + vy * sny + vz * snz
                        if svn < F0:
                            e_s = hull_rest if svn < F_REST_VN else F0
                            vx = vx - (F1 + e_s) * svn * snx
                            vy = vy - (F1 + e_s) * svn * sny
                            vz = vz - (F1 + e_s) * svn * snz

        # ---- End of substeps: check termination / truncation / NaN ----
        sc = step_count[i] + np.int32(1)
        step_count[i] = sc

        dgx = goal_x - px
        dgy = goal_y - py
        dgz = goal_z - pz
        dist_sq = dgx * dgx + dgy * dgy + dgz * dgz
        dist = np.sqrt(dist_sq)

        is_nan = (
            np.isnan(px) or np.isnan(py) or np.isnan(pz)
            or np.isnan(vx) or np.isnan(vy) or np.isnan(vz)
            or np.isnan(qw) or np.isnan(qx) or np.isnan(qy) or np.isnan(qz)
        )
        fell = py < fall_y
        reached = dist_sq <= goal_r2

        term = is_nan or fell or reached
        trunc = (not term) and (sc >= max_episode_steps)
        is_done = term or trunc

        # Basic delta-distance reward + success/fall/time
        r_val = (prev_dist - dist) - F_TIME_PEN
        if reached:
            r_val = r_val + F10
        elif fell or is_nan:
            r_val = -F10

        rew[i] = r_val
        terminated[i] = term
        truncated[i] = trunc
        done[i] = is_done

        # In-kernel auto-reset (preserves per-car RNG stream)
        if is_done and auto_reset:
            s0 = rng_state[i, 0]
            s1 = rng_state[i, 1]
            s2 = rng_state[i, 2]
            s3 = rng_state[i, 3]
            u0, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
            u1, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
            u2, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
            rng_state[i, 0] = s0
            rng_state[i, 1] = s1
            rng_state[i, 2] = s2
            rng_state[i, 3] = s3

            px = spawn_x + (u0 * F2 - F1) * spawn_pos_noise
            py = spawn_y
            pz = spawn_z + (u1 * F2 - F1) * spawn_pos_noise
            yaw = (u2 * F2 - F1) * spawn_yaw_noise
            half_yaw = F05 * yaw
            qw = np.cos(half_yaw)
            qx = F0
            qy = np.sin(half_yaw)
            qz = F0
            vx = F0
            vy = F0
            vz = F0
            wbx = F0
            wby = F0
            wbz = F0
            ws0 = F0
            ws1 = F0
            ws2 = F0
            ws3 = F0
            wc0 = F0
            wc1 = F0
            wc2 = F0
            wc3 = F0
            wcomp0 = F0
            wcomp1 = F0
            wcomp2 = F0
            wcomp3 = F0
            suc_s = F0
            c_front = F0
            c_back = F0
            c_left = F0
            c_right = F0
            c_top = F0
            c_bot = F0
            c_any = F0
            step_count[i] = np.int32(0)
            for a_idx in range(9):
                prev_action[i, a_idx] = F0
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_mat(qw, qx, qy, qz)

        # Write state back to memory once per policy step
        pos[i, 0] = px
        pos[i, 1] = py
        pos[i, 2] = pz
        quat[i, 0] = qw
        quat[i, 1] = qx
        quat[i, 2] = qy
        quat[i, 3] = qz
        vel[i, 0] = vx
        vel[i, 1] = vy
        vel[i, 2] = vz
        angvel[i, 0] = wbx
        angvel[i, 1] = wby
        angvel[i, 2] = wbz

        wheel_comp[i, 0] = wcomp0
        wheel_comp[i, 1] = wcomp1
        wheel_comp[i, 2] = wcomp2
        wheel_comp[i, 3] = wcomp3
        wheel_contact[i, 0] = wc0
        wheel_contact[i, 1] = wc1
        wheel_contact[i, 2] = wc2
        wheel_contact[i, 3] = wc3
        wheel_spin[i, 0] = ws0
        wheel_spin[i, 1] = ws1
        wheel_spin[i, 2] = ws2
        wheel_spin[i, 3] = ws3
        suction_strength[i] = suc_s
        suction_normal[i, 0] = suc_nx
        suction_normal[i, 1] = suc_ny
        suction_normal[i, 2] = suc_nz
        hull_collision[i, 0] = c_front
        hull_collision[i, 1] = c_back
        hull_collision[i, 2] = c_left
        hull_collision[i, 3] = c_right
        hull_collision[i, 4] = c_top
        hull_collision[i, 5] = c_bot
        hull_collision[i, 6] = c_any

        # Write observations in place
        _write_obs_for_car(
            i,
            px, py, pz,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            vx, vy, vz,
            wbx, wby, wbz,
            wc0, wc1, wc2, wc3,
            suc_s,
            prev_action,
            goal_x, goal_y, goal_z,
            obs_ray_dirs, obs_ray_max,
            box_center, box_half, box_rot,
            arc_center, arc_rot, arc_params, arc_bsphere,
            obs,
        )
        obs[i, 43] = c_front
        obs[i, 44] = c_back
        obs[i, 45] = c_left
        obs[i, 46] = c_right
        obs[i, 47] = c_top
        obs[i, 48] = c_bot
        obs[i, 49] = c_any


@njit(parallel=True, fastmath=FASTMATH, cache=True)
def _lidar_batch_kernel(
    pos, quat,
    ray_dirs, max_dist,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
    out,
):
    """Fast parallel Lidar raycast with per-car distance culling + branchless AABB slabs."""
    n = pos.shape[0]
    n_rays = ray_dirs.shape[0]
    n_boxes = box_center.shape[0]
    n_arcs = arc_center.shape[0]
    inv_max = F1 / max_dist
    max_d2 = max_dist * max_dist

    box_is_aa = np.empty(n_boxes, dtype=np.uint8)
    for b in range(n_boxes):
        if (
            box_rot[b, 0] > F_AA_THRESH
            and box_rot[b, 4] > F_AA_THRESH
            and box_rot[b, 8] > F_AA_THRESH
        ):
            box_is_aa[b] = np.uint8(1)
        else:
            box_is_aa[b] = np.uint8(0)

    # Preallocate scratch buffers once outside prange (zero mallocs inside parallel loop)
    aa_bounds = np.empty((n, max(1, n_boxes), 6), dtype=np.float32)
    obb_idx = np.empty((n, max(1, n_boxes)), dtype=np.int32)
    arc_idx = np.empty((n, max(1, n_arcs)), dtype=np.int32)

    for i in prange(n):
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_mat(
            quat[i, 0], quat[i, 1], quat[i, 2], quat[i, 3]
        )

        # 1. Per-car box culling + relative AABB bounds precomputation (once per car)
        n_aa = np.int32(0)
        n_obb = np.int32(0)
        for b in range(n_boxes):
            cx = box_center[b, 0]
            cy = box_center[b, 1]
            cz = box_center[b, 2]
            hx = box_half[b, 0]
            hy = box_half[b, 1]
            hz = box_half[b, 2]
            if box_is_aa[b] == np.uint8(1):
                dx = np.abs(px - cx) - hx
                dy = np.abs(py - cy) - hy
                dz = np.abs(pz - cz) - hz
                if dx < F0:
                    dx = F0
                if dy < F0:
                    dy = F0
                if dz < F0:
                    dz = F0
                if dx * dx + dy * dy + dz * dz < max_d2:
                    aa_bounds[i, n_aa, 0] = (cx - hx) - px
                    aa_bounds[i, n_aa, 1] = (cx + hx) - px
                    aa_bounds[i, n_aa, 2] = (cy - hy) - py
                    aa_bounds[i, n_aa, 3] = (cy + hy) - py
                    aa_bounds[i, n_aa, 4] = (cz - hz) - pz
                    aa_bounds[i, n_aa, 5] = (cz + hz) - pz
                    n_aa += np.int32(1)
            else:
                rx = px - cx
                ry = py - cy
                rz = pz - cz
                r_lim = max_dist + np.sqrt(hx * hx + hy * hy + hz * hz)
                if rx * rx + ry * ry + rz * rz < r_lim * r_lim:
                    obb_idx[i, n_obb] = np.int32(b)
                    n_obb += np.int32(1)

        # 2. Per-car arc bounding-sphere cull
        n_act_arcs = np.int32(0)
        for a in range(n_arcs):
            rx = arc_bsphere[a, 0] - px
            ry = arc_bsphere[a, 1] - py
            rz = arc_bsphere[a, 2] - pz
            r_lim = max_dist + arc_bsphere[a, 3]
            if rx * rx + ry * ry + rz * rz < r_lim * r_lim:
                arc_idx[i, n_act_arcs] = np.int32(a)
                n_act_arcs += np.int32(1)

        # 3. Cast all rays for this car using precomputed inverse directions + AABB slabs
        for r_idx in range(n_rays):
            bdx = ray_dirs[r_idx, 0]
            bdy = ray_dirs[r_idx, 1]
            bdz = ray_dirs[r_idx, 2]
            wdx = r00 * bdx + r01 * bdy + r02 * bdz
            wdy = r10 * bdx + r11 * bdy + r12 * bdz
            wdz = r20 * bdx + r21 * bdy + r22 * bdz

            inv_dx = F1 / wdx if np.abs(wdx) >= EPS else F_INV_BIG
            inv_dy = F1 / wdy if np.abs(wdy) >= EPS else F_INV_BIG
            inv_dz = F1 / wdz if np.abs(wdz) >= EPS else F_INV_BIG

            best_t = max_dist

            # Fast axis-aligned boxes (zero divisions, zero matrix multiplies!)
            for k in range(n_aa):
                tx1 = aa_bounds[i, k, 0] * inv_dx
                tx2 = aa_bounds[i, k, 1] * inv_dx
                if tx1 < tx2:
                    tmin = tx1
                    tmax = tx2
                else:
                    tmin = tx2
                    tmax = tx1

                ty1 = aa_bounds[i, k, 2] * inv_dy
                ty2 = aa_bounds[i, k, 3] * inv_dy
                if ty1 < ty2:
                    if ty1 > tmin:
                        tmin = ty1
                    if ty2 < tmax:
                        tmax = ty2
                else:
                    if ty2 > tmin:
                        tmin = ty2
                    if ty1 < tmax:
                        tmax = ty1

                if tmax < tmin or tmin >= best_t:
                    continue

                tz1 = aa_bounds[i, k, 4] * inv_dz
                tz2 = aa_bounds[i, k, 5] * inv_dz
                if tz1 < tz2:
                    if tz1 > tmin:
                        tmin = tz1
                    if tz2 < tmax:
                        tmax = tz2
                else:
                    if tz2 > tmin:
                        tmin = tz2
                    if tz1 < tmax:
                        tmax = tz1

                if tmax >= tmin and tmin >= F0 and tmin < best_t:
                    best_t = tmin

            # Rotated OBBs (fallback to exact _ray_box)
            for k in range(n_obb):
                b = obb_idx[i, k]
                t, _, _, _ = _ray_box(
                    px, py, pz, wdx, wdy, wdz, best_t,
                    box_center[b, 0], box_center[b, 1], box_center[b, 2],
                    box_half[b, 0], box_half[b, 1], box_half[b, 2],
                    box_rot[b],
                )
                if t < best_t:
                    best_t = t

            # Active cylindrical arcs (with ray-sphere quick reject)
            for k in range(n_act_arcs):
                a = arc_idx[i, k]
                if _ray_hits_sphere(
                    px, py, pz, wdx, wdy, wdz, best_t,
                    arc_bsphere[a, 0], arc_bsphere[a, 1], arc_bsphere[a, 2], arc_bsphere[a, 3],
                ):
                    t, _, _, _ = _ray_arc(
                        px, py, pz, wdx, wdy, wdz, best_t,
                        arc_center[a, 0], arc_center[a, 1], arc_center[a, 2],
                        arc_rot[a], arc_params[a],
                    )
                    if t < best_t:
                        best_t = t

            if best_t < max_dist:
                out[i, r_idx] = best_t * inv_max
            else:
                out[i, r_idx] = F1


def lidar_kernel(
    pos, quat,
    lidar_ray_dirs, lidar_max_dist,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
    lidar_out,
):
    """Cast 16x16=256 long-range forward laser rays per car into float32[N, 256] in [0, 1]."""
    _lidar_batch_kernel(
        pos, quat,
        lidar_ray_dirs, lidar_max_dist,
        box_center, box_half, box_rot,
        arc_center, arc_rot, arc_params, arc_bsphere,
        lidar_out,
    )


def peri_lidar_kernel(
    pos, quat,
    peri_ray_dirs, peri_max_dist,
    box_center, box_half, box_rot,
    arc_center, arc_rot, arc_params, arc_bsphere,
    peri_out,
):
    """Cast 360-degree peripheral laser grid (48x12=576 rays, ~1/3 fovea res) into float32[N, 576]."""
    _lidar_batch_kernel(
        pos, quat,
        peri_ray_dirs, peri_max_dist,
        box_center, box_half, box_rot,
        arc_center, arc_rot, arc_params, arc_bsphere,
        peri_out,
    )
