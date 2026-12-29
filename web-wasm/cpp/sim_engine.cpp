// Pure-float32 C++17 port of rocket_car/kernels.py + rocket_car/config.py + sim.py sync_pole_obs.
// Compiled to WebAssembly with SIMD128, no exceptions, no RTTI, zero heap allocations inside sim_step.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WASM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WASM_EXPORT
#endif

extern "C" {
void sim_reset(int seed);
int nn_is_loaded();
void nn_act_batch(float* out_actions);
void nn_reset_hidden_car(int car_idx);
void nn_ensure_capacity(int num_cars);
}

namespace {

// ---- Exact constants from rocket_car/config.py ----
constexpr int OBS_DIM = 53;
constexpr int ACT_DIM = 9;
constexpr int NUM_WHEELS = 4;
constexpr int NUM_THRUSTERS = 6;
constexpr int NUM_HULL_POINTS = 10;
constexpr int NUM_OBS_RAYS = 16;
constexpr int LIDAR_GRID = 16;
constexpr int LIDAR_DIM = LIDAR_GRID * LIDAR_GRID;  // 256
constexpr int PERI_AZ = 48;
constexpr int PERI_EL = 12;
constexpr int PERI_DIM = PERI_AZ * PERI_EL;         // 576
constexpr int NUM_COLLISION_SENSORS = 7;

constexpr float F0 = 0.0f;
constexpr float F1 = 1.0f;
constexpr float F2 = 2.0f;
constexpr float F3 = 3.0f;
constexpr float F05 = 0.5f;
constexpr float F4 = 4.0f;
constexpr float F15 = 15.0f;
constexpr float F180 = 180.0f;
constexpr float PI = 3.14159265358979323846f;
constexpr float TWO_PI = 6.28318530717958647692f;
constexpr float EPS = 1e-6f;
constexpr float EPS_SQ = 1e-12f;
constexpr float BIG = 1e30f;
constexpr float NEG_BIG = -1e30f;
constexpr float INV_24 = 1.0f / 16777216.0f;
constexpr float INV_VEL = 1.0f / 50.0f;
constexpr float INV_ANGVEL = 1.0f / 10.0f;
constexpr float INV_GOAL = 1.0f / 50.0f;
constexpr float INV_HEIGHT = 1.0f / 20.0f;
constexpr float INV_POLE_XZ = 1.0f / 30.0f;
constexpr float INV_POLE_Y = 1.0f / 20.0f;
constexpr float F_MIN_PEN = 0.005f;
constexpr float F_SWEEP_PAD = 0.002f;
constexpr float F_SWEEP_THRESH_SQ = 0.0004f;
constexpr float F_REST_VN = -1.0f;
constexpr float F_VT_EPS = 1e-4f;
constexpr float F_VEL_BRAKE = 0.5f;
constexpr float F_CAR_R = 2.65f;
constexpr float F_COL_THRESH = 0.35f;
constexpr float F_OBB_HX = 0.96f;
constexpr float F_OBB_HY = 0.535f;
constexpr float F_OBB_HZ = 2.15f;
constexpr float F_OBB_CY = 0.185f;
constexpr float F_SAT_EPS = 1e-5f;
constexpr float F_SAT_PAD = 0.002f;
constexpr float F_AA_THRESH = 0.9999f;
constexpr float F_INV_BIG = 1e12f;

// ---- Default SimConfig parameters from rocket_car/config.py ----
constexpr int SUBSTEPS = 4;               // 120 Hz / 30 Hz
constexpr int MAX_EPISODE_STEPS = 300;    // 10 s at 30 Hz
constexpr bool AUTO_RESET = true;

constexpr float DT = 1.0f / (30.0f * 4.0f);  // 1/120 s
constexpr float MASS = 1200.0f;
constexpr float INV_MASS = 1.0f / MASS;
constexpr float IX = 1800.0f;
constexpr float IY = 2400.0f;
constexpr float IZ = 650.0f;
constexpr float INV_IX = 1.0f / IX;
constexpr float INV_IY = 1.0f / IY;
constexpr float INV_IZ = 1.0f / IZ;
constexpr float GRAVITY = 9.81f;
constexpr float LIN_DRAG = 0.08f;
constexpr float ANG_DRAG = 0.35f;

constexpr float WHEEL_RADIUS = 0.34f;
constexpr float REST_LEN = 0.36f;
constexpr float WHEEL_RAY_LEN = REST_LEN + WHEEL_RADIUS;
constexpr float INV_WHEEL_R = 1.0f / WHEEL_RADIUS;
constexpr float K_SUSP = 42000.0f;
constexpr float C_SUSP = 5200.0f;
constexpr float DRIVE_F_WHEEL = 14000.0f * 0.25f;
constexpr float BRAKE_F_WHEEL = 18000.0f * 0.25f;
constexpr float MAX_STEER = 0.52f;
constexpr float C_LAT = 28000.0f;
constexpr float MU_TIRE = 1.35f;

constexpr float HULL_REST = 0.15f;
constexpr float HULL_MU = 0.55f;
constexpr float HULL_SLOP = 0.002f;
constexpr float HULL_POS_CORR = 0.45f;

constexpr float SUC_MAX_F = 32000.0f;
constexpr float SUC_MAX_D = 1.10f;
constexpr float SUC_MIN_COS = 0.50f;
constexpr float SUC_RAY_Y = -0.35f;
constexpr float INV_SUC_D = 1.0f / SUC_MAX_D;
constexpr float INV_SUC_COS_SPAN = 1.0f / (1.0f - SUC_MIN_COS);

constexpr float OBS_RAY_MAX = 40.0f;
constexpr float LIDAR_MAX_DIST = 120.0f;
constexpr float PERI_MAX_DIST = 40.0f;
constexpr float LIDAR_FOV_DEG = 40.0f;
constexpr float LIDAR_PITCH_DEG = 10.0f;
constexpr float PERI_EL_MIN_DEG = -40.0f;
constexpr float PERI_EL_MAX_DEG = 48.0f;
constexpr float FALL_Y = -15.0f;

// ---- Geometry tables (body frame: +X left, +Y up, +Z forward) ----
constexpr float WHEEL_MOUNTS[NUM_WHEELS][3] = {
    {+0.88f, -0.10f, +1.35f},  // FL
    {-0.88f, -0.10f, +1.35f},  // FR
    {+0.88f, -0.10f, -1.35f},  // RL
    {-0.88f, -0.10f, -1.35f},  // RR
};

constexpr float HULL_HX = 0.96f;
constexpr float HULL_HY_LO = -0.35f;
constexpr float HULL_HY_HI = 0.72f;
constexpr float HULL_HZ = 2.15f;

constexpr float HULL_POINTS[NUM_HULL_POINTS][3] = {
    {+HULL_HX, HULL_HY_LO, +HULL_HZ},
    {-HULL_HX, HULL_HY_LO, +HULL_HZ},
    {+HULL_HX, HULL_HY_LO, -HULL_HZ},
    {-HULL_HX, HULL_HY_LO, -HULL_HZ},
    {+HULL_HX, HULL_HY_HI, +HULL_HZ},
    {-HULL_HX, HULL_HY_HI, +HULL_HZ},
    {+HULL_HX, HULL_HY_HI, -HULL_HZ},
    {-HULL_HX, HULL_HY_HI, -HULL_HZ},
    {0.0f, HULL_HY_HI, 0.0f},  // mid-roof
    {0.0f, HULL_HY_LO, 0.0f},  // mid-belly
};

constexpr float THRUSTER_POS[NUM_THRUSTERS][3] = {
    {0.0f, 0.0f, -2.15f},     // 0: rear
    {0.0f, 0.0f, +2.15f},     // 1: front
    {+0.96f, +0.22f, 0.0f},   // 2: left
    {-0.96f, +0.22f, 0.0f},   // 3: right
    {0.0f, -0.35f, +1.40f},   // 4: underbody front
    {0.0f, -0.35f, -1.40f},   // 5: underbody rear
};

constexpr float THRUSTER_DIR[NUM_THRUSTERS][3] = {
    {0.0f, 0.0f, +1.0f},   // rear
    {0.0f, 0.0f, -1.0f},   // front
    {-1.0f, 0.0f, 0.0f},   // left
    {+1.0f, 0.0f, 0.0f},   // right
    {0.0f, +1.0f, 0.0f},   // underbody front
    {0.0f, +1.0f, 0.0f},   // underbody rear
};

constexpr float THRUSTER_FORCE[NUM_THRUSTERS] = {
    28000.0f,  // rear
    16000.0f,  // front
    14000.0f,  // left
    14000.0f,  // right
    24000.0f,  // underbody front
    24000.0f,  // underbody rear
};

// ---- Helpers ----
inline float clamp_f32(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float smoothstep_f32(float x) {
    float t = clamp_f32(x, F0, F1);
    return t * t * (F3 - F2 * t);
}

inline float wrap_angle_f32(float a) {
    if (a > PI) a -= TWO_PI;
    else if (a < -PI) a += TWO_PI;
    if (a > PI) a -= TWO_PI;
    else if (a < -PI) a += TWO_PI;
    return a;
}

inline uint32_t rotl32(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

inline uint32_t xoshiro128plus_next(uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    uint32_t res = s0 + s3;
    uint32_t t = s1 << 9;
    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= t;
    s3 = rotl32(s3, 11);
    return res;
}

inline float rng_uniform(uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    uint32_t r = xoshiro128plus_next(s0, s1, s2, s3);
    return static_cast<float>(r >> 8) * INV_24;
}

inline void quat_to_mat(
    float qw, float qx, float qy, float qz,
    float& r00, float& r01, float& r02,
    float& r10, float& r11, float& r12,
    float& r20, float& r21, float& r22
) {
    float xx = qx * qx;
    float yy = qy * qy;
    float zz = qz * qz;
    float xy = qx * qy;
    float xz = qx * qz;
    float yz = qy * qz;
    float wx = qw * qx;
    float wy = qw * qy;
    float wz = qw * qz;
    r00 = F1 - F2 * (yy + zz);
    r01 = F2 * (xy - wz);
    r02 = F2 * (xz + wy);
    r10 = F2 * (xy + wz);
    r11 = F1 - F2 * (xx + zz);
    r12 = F2 * (yz - wx);
    r20 = F2 * (xz - wy);
    r21 = F2 * (yz + wx);
    r22 = F1 - F2 * (xx + yy);
}

// ---- Global simulation state ----
struct SimState {
    bool tables_init = false;
    int num_cars = 0;
    int seed = 42;

    // Spawn & default goal
    float spawn_x = 0.0f, spawn_y = 0.72f, spawn_z = 0.0f;
    float spawn_pos_noise = 0.0f;
    float spawn_yaw_noise = 0.0f;
    float goal_x = 0.0f, goal_y = 0.72f, goal_z = 30.0f;
    float goal_radius = 2.5f;
    float goal_r2 = 2.5f * 2.5f;

    // Precomputed ray direction tables
    float obs_ray_dirs[NUM_OBS_RAYS * 3];
    float lidar_ray_dirs[LIDAR_DIM * 3];
    float peri_ray_dirs[PERI_DIM * 3];

    // World geometry
    int n_boxes = 0;
    std::vector<float> box_center;      // [n_boxes * 3]
    std::vector<float> box_half;        // [n_boxes * 3]
    std::vector<float> box_rot;         // [n_boxes * 9]
    std::vector<float> box_bsphere_r2;  // [n_boxes]
    std::vector<float> box_obb_rad;     // [n_boxes] sqrt(hx^2+hy^2+hz^2)
    std::vector<uint8_t> box_is_aa;     // [n_boxes]
    std::vector<int32_t> box_flags;     // [n_boxes]

    int n_arcs = 0;
    std::vector<float> arc_center;      // [n_arcs * 3]
    std::vector<float> arc_rot;         // [n_arcs * 9]
    std::vector<float> arc_params;      // [n_arcs * 5] rad, half_w, half_t, th_c, th_h
    std::vector<float> arc_bsphere;     // [n_arcs * 4] cx, cy, cz, r_sq
    std::vector<float> arc_bsphere_r;   // [n_arcs] sqrt(r_sq)
    std::vector<int32_t> arc_flags;     // [n_arcs]

    // Lidar scratch buffers (sized in sim_set_world -> zero malloc in sim_step)
    std::vector<float> aa_bounds;       // [max(1, n_boxes) * 6]
    std::vector<int32_t> obb_idx;       // [max(1, n_boxes)]
    std::vector<int32_t> arc_idx;       // [max(1, n_arcs)]

    // Per-car state buffers
    std::vector<float> pos;               // [N * 3]
    std::vector<float> quat;              // [N * 4] (w, x, y, z)
    std::vector<float> vel;               // [N * 3]
    std::vector<float> angvel;            // [N * 3]
    std::vector<float> wheel_comp;        // [N * 4]
    std::vector<float> wheel_contact;     // [N * 4]
    std::vector<float> wheel_spin;        // [N * 4]
    std::vector<float> wheel_steer;       // [N * 2]
    std::vector<float> suction_strength;  // [N]
    std::vector<float> suction_normal;    // [N * 3]
    std::vector<float> thruster_level;    // [N * 6]
    std::vector<float> hull_collision;    // [N * 7]
    std::vector<float> prev_action;       // [N * 9]
    std::vector<float> actions;           // [N * 9]
    std::vector<int32_t> step_count;      // [N]
    std::vector<uint32_t> rng_state;      // [N * 4]
    std::vector<float> car_goals;         // [N * 3]

    // Outputs
    std::vector<float> obs;               // [N * 53]
    std::vector<float> lidar;             // [N * 256]
    std::vector<float> peri_lidar;        // [N * 576]
};

SimState g_sim;

void init_ray_tables() {
    if (g_sim.tables_init) return;
    g_sim.tables_init = true;

    // 16 obs ray directions (matches _default_obs_ray_dirs)
    static constexpr float raw_obs[NUM_OBS_RAYS][3] = {
        {0.0f, 0.0f, 1.0f},
        {0.7071f, 0.0f, 0.7071f},
        {1.0f, 0.0f, 0.0f},
        {0.7071f, 0.0f, -0.7071f},
        {0.0f, 0.0f, -1.0f},
        {-0.7071f, 0.0f, -0.7071f},
        {-1.0f, 0.0f, 0.0f},
        {-0.7071f, 0.0f, 0.7071f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
        {0.0f, 0.5f, 0.8660f},
        {0.0f, 0.5f, -0.8660f},
        {0.8660f, 0.5f, 0.0f},
        {-0.8660f, 0.5f, 0.0f},
        {0.0f, -0.5f, 0.8660f},
        {0.0f, -0.5f, -0.8660f},
    };
    for (int i = 0; i < NUM_OBS_RAYS; ++i) {
        float x = raw_obs[i][0];
        float y = raw_obs[i][1];
        float z = raw_obs[i][2];
        float inv_n = 1.0f / std::sqrt(x * x + y * y + z * z);
        g_sim.obs_ray_dirs[i * 3 + 0] = x * inv_n;
        g_sim.obs_ray_dirs[i * 3 + 1] = y * inv_n;
        g_sim.obs_ray_dirs[i * 3 + 2] = z * inv_n;
    }

    // 16x16 forward fovea lidar ray dirs
    const float half = 0.5f * (LIDAR_FOV_DEG * PI / 180.0f);
    const float pitch0 = LIDAR_PITCH_DEG * PI / 180.0f;
    int idx = 0;
    for (int r = 0; r < LIDAR_GRID; ++r) {
        float p = (pitch0 + half) + (static_cast<float>(r) / static_cast<float>(LIDAR_GRID - 1)) * (-2.0f * half);
        float cp = std::cos(p);
        float sp = std::sin(p);
        for (int c = 0; c < LIDAR_GRID; ++c) {
            float y = half + (static_cast<float>(c) / static_cast<float>(LIDAR_GRID - 1)) * (-2.0f * half);
            g_sim.lidar_ray_dirs[idx * 3 + 0] = cp * std::sin(y);
            g_sim.lidar_ray_dirs[idx * 3 + 1] = sp;
            g_sim.lidar_ray_dirs[idx * 3 + 2] = cp * std::cos(y);
            ++idx;
        }
    }

    // 48x12 360-deg peripheral lidar ray dirs
    const float el_max = PERI_EL_MAX_DEG * PI / 180.0f;
    const float el_min = PERI_EL_MIN_DEG * PI / 180.0f;
    idx = 0;
    for (int r = 0; r < PERI_EL; ++r) {
        float el = el_max + (static_cast<float>(r) / static_cast<float>(PERI_EL - 1)) * (el_min - el_max);
        float ce = std::cos(el);
        float se = std::sin(el);
        for (int c = 0; c < PERI_AZ; ++c) {
            float az = PI - (static_cast<float>(c) / static_cast<float>(PERI_AZ)) * TWO_PI;
            g_sim.peri_ray_dirs[idx * 3 + 0] = ce * std::sin(az);
            g_sim.peri_ray_dirs[idx * 3 + 1] = se;
            g_sim.peri_ray_dirs[idx * 3 + 2] = ce * std::cos(az);
            ++idx;
        }
    }
}

void seed_rng(int base_seed) {
    const int n = g_sim.num_cars;
    for (int i = 0; i < n; ++i) {
        uint64_t z = static_cast<uint64_t>(static_cast<int64_t>(base_seed)) +
                     static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL;
        for (int j = 0; j < 2; ++j) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31);
            g_sim.rng_state[i * 4 + 2 * j] = static_cast<uint32_t>(x & 0xFFFFFFFFULL);
            g_sim.rng_state[i * 4 + 2 * j + 1] = static_cast<uint32_t>(x >> 32);
        }
        if (g_sim.rng_state[i * 4 + 0] == 0 && g_sim.rng_state[i * 4 + 1] == 0 &&
            g_sim.rng_state[i * 4 + 2] == 0 && g_sim.rng_state[i * 4 + 3] == 0) {
            g_sim.rng_state[i * 4 + 0] = 1;
        }
    }
}

inline bool ray_box(
    float ox, float oy, float oz, float dx, float dy, float dz, float max_t,
    float cx, float cy, float cz, float hx, float hy, float hz, const float* rot,
    float& out_t, float& out_nx, float& out_ny, float& out_nz
) {
    float rx = ox - cx;
    float ry = oy - cy;
    float rz = oz - cz;
    float b00 = rot[0], b01 = rot[1], b02 = rot[2];
    float b10 = rot[3], b11 = rot[4], b12 = rot[5];
    float b20 = rot[6], b21 = rot[7], b22 = rot[8];

    float lox = b00 * rx + b10 * ry + b20 * rz;
    float loy = b01 * rx + b11 * ry + b21 * rz;
    float loz = b02 * rx + b12 * ry + b22 * rz;

    float ldx = b00 * dx + b10 * dy + b20 * dz;
    float ldy = b01 * dx + b11 * dy + b21 * dz;
    float ldz = b02 * dx + b12 * dy + b22 * dz;

    float tmin = NEG_BIG;
    float tmax = max_t;
    int hit_axis = -1;
    float hit_sign = F1;

    if (std::fabs(ldx) < EPS) {
        if (lox < -hx || lox > hx) return false;
    } else {
        float inv_d = F1 / ldx;
        float t1 = (-hx - lox) * inv_d;
        float t2 = (hx - lox) * inv_d;
        float s = -F1;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; s = F1; }
        if (t1 > tmin) { tmin = t1; hit_axis = 0; hit_sign = s; }
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return false;
    }

    if (std::fabs(ldy) < EPS) {
        if (loy < -hy || loy > hy) return false;
    } else {
        float inv_d = F1 / ldy;
        float t1 = (-hy - loy) * inv_d;
        float t2 = (hy - loy) * inv_d;
        float s = -F1;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; s = F1; }
        if (t1 > tmin) { tmin = t1; hit_axis = 1; hit_sign = s; }
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return false;
    }

    if (std::fabs(ldz) < EPS) {
        if (loz < -hz || loz > hz) return false;
    } else {
        float inv_d = F1 / ldz;
        float t1 = (-hz - loz) * inv_d;
        float t2 = (hz - loz) * inv_d;
        float s = -F1;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; s = F1; }
        if (t1 > tmin) { tmin = t1; hit_axis = 2; hit_sign = s; }
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return false;
    }

    if (tmin < F0 || tmin > max_t || hit_axis < 0) return false;
    out_t = tmin;
    if (hit_axis == 0) {
        out_nx = b00 * hit_sign; out_ny = b10 * hit_sign; out_nz = b20 * hit_sign;
    } else if (hit_axis == 1) {
        out_nx = b01 * hit_sign; out_ny = b11 * hit_sign; out_nz = b21 * hit_sign;
    } else {
        out_nx = b02 * hit_sign; out_ny = b12 * hit_sign; out_nz = b22 * hit_sign;
    }
    return true;
}

inline bool ray_arc(
    float ox, float oy, float oz, float dx, float dy, float dz, float max_t,
    float cx, float cy, float cz, const float* rot, const float* p,
    float& out_t, float& out_nx, float& out_ny, float& out_nz
) {
    float rx = ox - cx;
    float ry = oy - cy;
    float rz = oz - cz;
    float b00 = rot[0], b01 = rot[1], b02 = rot[2];
    float b10 = rot[3], b11 = rot[4], b12 = rot[5];
    float b20 = rot[6], b21 = rot[7], b22 = rot[8];

    float lox = b00 * rx + b10 * ry + b20 * rz;
    float loy = b01 * rx + b11 * ry + b21 * rz;
    float loz = b02 * rx + b12 * ry + b22 * rz;

    float ldx = b00 * dx + b10 * dy + b20 * dz;
    float ldy = b01 * dx + b11 * dy + b21 * dz;
    float ldz = b02 * dx + b12 * dy + b22 * dz;

    float rad = p[0], half_w = p[1], half_t = p[2], th_c = p[3], th_h = p[4];
    float r_out = rad + half_t;
    float r_in = rad - half_t;
    if (r_in < EPS) r_in = EPS;

    float best_t = max_t;
    bool hit = false;
    float lnx = F0, lny = F0, lnz = F0;

    float a = ldy * ldy + ldz * ldz;
    if (a > EPS_SQ) {
        float b = F2 * (loy * ldy + loz * ldz);
        float o_r2 = loy * loy + loz * loz;
        float inv_2a = F05 / a;

        for (int shell = 0; shell < 2; ++shell) {
            float rc = (shell == 0) ? r_out : r_in;
            float nsign = (shell == 0) ? F1 : -F1;
            float c = o_r2 - rc * rc;
            float disc = b * b - F4 * a * c;
            if (disc >= F0) {
                float sd = std::sqrt(disc);
                for (int ri = 0; ri < 2; ++ri) {
                    float t = (ri == 0) ? (-b - sd) * inv_2a : (-b + sd) * inv_2a;
                    if (t >= F0 && t < best_t) {
                        float hx = lox + t * ldx;
                        if (std::fabs(hx) <= half_w) {
                            float hy = loy + t * ldy;
                            float hz = loz + t * ldz;
                            float dth = wrap_angle_f32(std::atan2(hz, hy) - th_c);
                            if (std::fabs(dth) <= th_h) {
                                float inv_rc = nsign / rc;
                                best_t = t;
                                lnx = F0;
                                lny = hy * inv_rc;
                                lnz = hz * inv_rc;
                                hit = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if (std::fabs(ldx) > EPS) {
        float inv_ldx = F1 / ldx;
        float r_in2 = r_in * r_in;
        float r_out2 = r_out * r_out;
        for (int side = 0; side < 2; ++side) {
            float sx = (side == 0) ? half_w : -half_w;
            float t = (sx - lox) * inv_ldx;
            if (t >= F0 && t < best_t) {
                float hy = loy + t * ldy;
                float hz = loz + t * ldz;
                float r2 = hy * hy + hz * hz;
                if (r2 >= r_in2 && r2 <= r_out2) {
                    float dth = wrap_angle_f32(std::atan2(hz, hy) - th_c);
                    if (std::fabs(dth) <= th_h) {
                        best_t = t;
                        lnx = (side == 0) ? F1 : -F1;
                        lny = F0;
                        lnz = F0;
                        hit = true;
                    }
                }
            }
        }
    }

    if (!hit) return false;
    out_t = best_t;
    out_nx = b00 * lnx + b01 * lny + b02 * lnz;
    out_ny = b10 * lnx + b11 * lny + b12 * lnz;
    out_nz = b20 * lnx + b21 * lny + b22 * lnz;
    return true;
}

inline bool ray_hits_sphere(
    float ox, float oy, float oz, float dx, float dy, float dz, float max_t,
    float cx, float cy, float cz, float r_sq
) {
    float rx = cx - ox;
    float ry = cy - oy;
    float rz = cz - oz;
    float proj = rx * dx + ry * dy + rz * dz;
    if (proj < F0) return (rx * rx + ry * ry + rz * rz) <= r_sq;
    if (proj > max_t) {
        float ex = rx - max_t * dx;
        float ey = ry - max_t * dy;
        float ez = rz - max_t * dz;
        return (ex * ex + ey * ey + ez * ez) <= r_sq;
    }
    return ((rx * rx + ry * ry + rz * rz) - proj * proj) <= r_sq;
}

inline bool raycast_world(
    float ox, float oy, float oz, float dx, float dy, float dz, float max_t,
    float& out_t, float& out_nx, float& out_ny, float& out_nz
) {
    float best_t = max_t;
    float bnx = F0, bny = F0, bnz = F0;
    bool hit = false;

    const int nb = g_sim.n_boxes;
    const float* bc = g_sim.box_center.data();
    const float* bh = g_sim.box_half.data();
    const float* br = g_sim.box_rot.data();
    for (int m = 0; m < nb; ++m) {
        float t, nx, ny, nz;
        if (ray_box(ox, oy, oz, dx, dy, dz, best_t,
                    bc[m * 3], bc[m * 3 + 1], bc[m * 3 + 2],
                    bh[m * 3], bh[m * 3 + 1], bh[m * 3 + 2],
                    br + m * 9, t, nx, ny, nz)) {
            if (t < best_t) {
                best_t = t; bnx = nx; bny = ny; bnz = nz; hit = true;
            }
        }
    }

    const int na = g_sim.n_arcs;
    const float* ac = g_sim.arc_center.data();
    const float* ar = g_sim.arc_rot.data();
    const float* ap = g_sim.arc_params.data();
    const float* ab = g_sim.arc_bsphere.data();
    for (int k = 0; k < na; ++k) {
        if (!ray_hits_sphere(ox, oy, oz, dx, dy, dz, best_t,
                             ab[k * 4], ab[k * 4 + 1], ab[k * 4 + 2], ab[k * 4 + 3])) {
            continue;
        }
        float t, nx, ny, nz;
        if (ray_arc(ox, oy, oz, dx, dy, dz, best_t,
                    ac[k * 3], ac[k * 3 + 1], ac[k * 3 + 2],
                    ar + k * 9, ap + k * 5, t, nx, ny, nz)) {
            if (t < best_t) {
                best_t = t; bnx = nx; bny = ny; bnz = nz; hit = true;
            }
        }
    }

    if (!hit) {
        out_t = BIG; out_nx = F0; out_ny = F0; out_nz = F0;
        return false;
    }
    out_t = best_t; out_nx = bnx; out_ny = bny; out_nz = bnz;
    return true;
}

inline float point_world_penetration(
    float px, float py, float pz, float& out_nx, float& out_ny, float& out_nz
) {
    float best_pen = F0;
    float bnx = F0, bny = F0, bnz = F0;

    const int nb = g_sim.n_boxes;
    const float* bc = g_sim.box_center.data();
    const float* bh = g_sim.box_half.data();
    const float* br = g_sim.box_rot.data();
    const float* br2 = g_sim.box_bsphere_r2.data();
    for (int m = 0; m < nb; ++m) {
        float rx = px - bc[m * 3];
        float ry = py - bc[m * 3 + 1];
        float rz = pz - bc[m * 3 + 2];
        if (rx * rx + ry * ry + rz * rz > br2[m]) continue;

        const float* rot = br + m * 9;
        float b00 = rot[0], b01 = rot[1], b02 = rot[2];
        float b10 = rot[3], b11 = rot[4], b12 = rot[5];
        float b20 = rot[6], b21 = rot[7], b22 = rot[8];

        float lx = b00 * rx + b10 * ry + b20 * rz;
        float ly = b01 * rx + b11 * ry + b21 * rz;
        float lz = b02 * rx + b12 * ry + b22 * rz;

        float dx = bh[m * 3] - std::fabs(lx);
        if (dx <= F0) continue;
        float dy = bh[m * 3 + 1] - std::fabs(ly);
        if (dy <= F0) continue;
        float dz = bh[m * 3 + 2] - std::fabs(lz);
        if (dz <= F0) continue;

        float pen, nx, ny, nz;
        if (dx <= dy && dx <= dz) {
            pen = dx;
            float s = (lx >= F0) ? F1 : -F1;
            nx = b00 * s; ny = b10 * s; nz = b20 * s;
        } else if (dy <= dz) {
            pen = dy;
            float s = (ly >= F0) ? F1 : -F1;
            nx = b01 * s; ny = b11 * s; nz = b21 * s;
        } else {
            pen = dz;
            float s = (lz >= F0) ? F1 : -F1;
            nx = b02 * s; ny = b12 * s; nz = b22 * s;
        }

        if (pen > best_pen) {
            best_pen = pen; bnx = nx; bny = ny; bnz = nz;
        }
    }

    const int na = g_sim.n_arcs;
    const float* ac = g_sim.arc_center.data();
    const float* ar = g_sim.arc_rot.data();
    const float* ap = g_sim.arc_params.data();
    const float* ab = g_sim.arc_bsphere.data();
    for (int k = 0; k < na; ++k) {
        float rx = px - ac[k * 3];
        float ry = py - ac[k * 3 + 1];
        float rz = pz - ac[k * 3 + 2];
        if (rx * rx + ry * ry + rz * rz > ab[k * 4 + 3]) continue;

        const float* rot = ar + k * 9;
        float b00 = rot[0], b01 = rot[1], b02 = rot[2];
        float b10 = rot[3], b11 = rot[4], b12 = rot[5];
        float b20 = rot[6], b21 = rot[7], b22 = rot[8];

        float lx = b00 * rx + b10 * ry + b20 * rz;
        float half_w = ap[k * 5 + 1];
        float d_side = half_w - std::fabs(lx);
        if (d_side <= F0) continue;

        float ly = b01 * rx + b11 * ry + b21 * rz;
        float lz = b02 * rx + b12 * ry + b22 * rz;
        float r = std::sqrt(ly * ly + lz * lz);
        float rad = ap[k * 5 + 0];
        float half_t = ap[k * 5 + 2];
        float r_out = rad + half_t;
        float r_in = rad - half_t;
        if (r < r_in || r > r_out) continue;

        float dth = wrap_angle_f32(std::atan2(lz, ly) - ap[k * 5 + 3]);
        if (std::fabs(dth) > ap[k * 5 + 4]) continue;

        float d_out = r_out - r;
        float d_in = r - r_in;
        float inv_r = F1 / (r + EPS);
        float pen, lnx, lny, lnz;
        if (d_out <= d_in && d_out <= d_side) {
            pen = d_out; lnx = F0; lny = ly * inv_r; lnz = lz * inv_r;
        } else if (d_in <= d_side) {
            pen = d_in; lnx = F0; lny = -ly * inv_r; lnz = -lz * inv_r;
        } else {
            pen = d_side; lnx = (lx >= F0) ? F1 : -F1; lny = F0; lnz = F0;
        }

        if (pen > best_pen) {
            best_pen = pen;
            bnx = b00 * lnx + b01 * lny + b02 * lnz;
            bny = b10 * lnx + b11 * lny + b12 * lnz;
            bnz = b20 * lnx + b21 * lny + b22 * lnz;
        }
    }

    out_nx = bnx; out_ny = bny; out_nz = bnz;
    return best_pen;
}

float car_obb_vs_box_sat(
    float cx, float cy, float cz,
    float a00, float a01, float a02,
    float a10, float a11, float a12,
    float a20, float a21, float a22,
    float bx, float by, float bz,
    float bhx, float bhy, float bhz,
    const float* brot,
    float& out_nx, float& out_ny, float& out_nz
) {
    float b00 = brot[0], b01 = brot[1], b02 = brot[2];
    float b10 = brot[3], b11 = brot[4], b12 = brot[5];
    float b20 = brot[6], b21 = brot[7], b22 = brot[8];

    float tx = cx - bx;
    float ty = cy - by;
    float tz = cz - bz;

    float ta0 = a00 * tx + a10 * ty + a20 * tz;
    float ta1 = a01 * tx + a11 * ty + a21 * tz;
    float ta2 = a02 * tx + a12 * ty + a22 * tz;

    float r00 = a00 * b00 + a10 * b10 + a20 * b20;
    float r01 = a00 * b01 + a10 * b11 + a20 * b21;
    float r02 = a00 * b02 + a10 * b12 + a20 * b22;
    float r10 = a01 * b00 + a11 * b10 + a21 * b20;
    float r11 = a01 * b01 + a11 * b11 + a21 * b21;
    float r12 = a01 * b02 + a11 * b12 + a21 * b22;
    float r20 = a02 * b00 + a12 * b10 + a22 * b20;
    float r21 = a02 * b01 + a12 * b11 + a22 * b21;
    float r22 = a02 * b02 + a12 * b12 + a22 * b22;

    float ar00 = std::fabs(r00) + F_SAT_EPS;
    float ar01 = std::fabs(r01) + F_SAT_EPS;
    float ar02 = std::fabs(r02) + F_SAT_EPS;
    float ar10 = std::fabs(r10) + F_SAT_EPS;
    float ar11 = std::fabs(r11) + F_SAT_EPS;
    float ar12 = std::fabs(r12) + F_SAT_EPS;
    float ar20 = std::fabs(r20) + F_SAT_EPS;
    float ar21 = std::fabs(r21) + F_SAT_EPS;
    float ar22 = std::fabs(r22) + F_SAT_EPS;

    constexpr float ahx = F_OBB_HX;
    constexpr float ahy = F_OBB_HY;
    constexpr float ahz = F_OBB_HZ;

    float min_pen = BIG;
    float nx = F0, ny = F0, nz = F0;

    // 3 axes of A
    {
        float ov = ahx + (bhx * ar00 + bhy * ar01 + bhz * ar02) - std::fabs(ta0);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = ta0 >= F0 ? F1 : -F1; nx = a00 * s; ny = a10 * s; nz = a20 * s; }
    }
    {
        float ov = ahy + (bhx * ar10 + bhy * ar11 + bhz * ar12) - std::fabs(ta1);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = ta1 >= F0 ? F1 : -F1; nx = a01 * s; ny = a11 * s; nz = a21 * s; }
    }
    {
        float ov = ahz + (bhx * ar20 + bhy * ar21 + bhz * ar22) - std::fabs(ta2);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = ta2 >= F0 ? F1 : -F1; nx = a02 * s; ny = a12 * s; nz = a22 * s; }
    }

    // 3 axes of B
    {
        float tb0 = b00 * tx + b10 * ty + b20 * tz;
        float ov = (ahx * ar00 + ahy * ar10 + ahz * ar20) + bhx - std::fabs(tb0);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = tb0 >= F0 ? F1 : -F1; nx = b00 * s; ny = b10 * s; nz = b20 * s; }
    }
    {
        float tb1 = b01 * tx + b11 * ty + b21 * tz;
        float ov = (ahx * ar01 + ahy * ar11 + ahz * ar21) + bhy - std::fabs(tb1);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = tb1 >= F0 ? F1 : -F1; nx = b01 * s; ny = b11 * s; nz = b21 * s; }
    }
    {
        float tb2 = b02 * tx + b12 * ty + b22 * tz;
        float ov = (ahx * ar02 + ahy * ar12 + ahz * ar22) + bhz - std::fabs(tb2);
        if (ov <= F0) return F0;
        if (ov < min_pen) { min_pen = ov; float s = tb2 >= F0 ? F1 : -F1; nx = b02 * s; ny = b12 * s; nz = b22 * s; }
    }

    // Helper macro for 9 cross-product axes A_i x B_j
    auto test_cross = [&](float ra, float rb, float dist,
                          float aix, float aiy, float aiz,
                          float bjx, float bjy, float bjz) -> bool {
        float ov = ra + rb - std::fabs(dist);
        if (ov <= F0) return false;
        float lx = aiy * bjz - aiz * bjy;
        float ly = aiz * bjx - aix * bjz;
        float lz = aix * bjy - aiy * bjx;
        float l2 = lx * lx + ly * ly + lz * lz;
        if (l2 > F_SAT_EPS) {
            float inv_l = F1 / std::sqrt(l2);
            float pen_n = ov * inv_l;
            if (pen_n < min_pen) {
                min_pen = pen_n;
                float s = (tx * lx + ty * ly + tz * lz) >= F0 ? F1 : -F1;
                nx = lx * inv_l * s;
                ny = ly * inv_l * s;
                nz = lz * inv_l * s;
            }
        }
        return true;
    };

    // A0 x B0..B2
    if (!test_cross(ahy * ar20 + ahz * ar10, bhy * ar02 + bhz * ar01, ta2 * r10 - ta1 * r20, a00, a10, a20, b00, b10, b20)) return F0;
    if (!test_cross(ahy * ar21 + ahz * ar11, bhx * ar02 + bhz * ar00, ta2 * r11 - ta1 * r21, a00, a10, a20, b01, b11, b21)) return F0;
    if (!test_cross(ahy * ar22 + ahz * ar12, bhx * ar01 + bhy * ar00, ta2 * r12 - ta1 * r22, a00, a10, a20, b02, b12, b22)) return F0;

    // A1 x B0..B2
    if (!test_cross(ahx * ar20 + ahz * ar00, bhy * ar12 + bhz * ar11, ta0 * r20 - ta2 * r00, a01, a11, a21, b00, b10, b20)) return F0;
    if (!test_cross(ahx * ar21 + ahz * ar01, bhx * ar12 + bhz * ar10, ta0 * r21 - ta2 * r01, a01, a11, a21, b01, b11, b21)) return F0;
    if (!test_cross(ahx * ar22 + ahz * ar02, bhx * ar11 + bhy * ar10, ta0 * r22 - ta2 * r02, a01, a11, a21, b02, b12, b22)) return F0;

    // A2 x B0..B2
    if (!test_cross(ahx * ar10 + ahy * ar00, bhy * ar22 + bhz * ar21, ta1 * r00 - ta0 * r10, a02, a12, a22, b00, b10, b20)) return F0;
    if (!test_cross(ahx * ar11 + ahy * ar01, bhx * ar22 + bhz * ar20, ta1 * r01 - ta0 * r11, a02, a12, a22, b01, b11, b21)) return F0;
    if (!test_cross(ahx * ar12 + ahy * ar02, bhx * ar21 + bhy * ar20, ta1 * r02 - ta0 * r12, a02, a12, a22, b02, b12, b22)) return F0;

    out_nx = nx; out_ny = ny; out_nz = nz;
    return min_pen;
}

inline void sync_goal_obs_for_car(int i) {
    float px = g_sim.pos[i * 3 + 0];
    float py = g_sim.pos[i * 3 + 1];
    float pz = g_sim.pos[i * 3 + 2];
    float qw = g_sim.quat[i * 4 + 0];
    float qx = g_sim.quat[i * 4 + 1];
    float qy = g_sim.quat[i * 4 + 2];
    float qz = g_sim.quat[i * 4 + 3];
    float r00, r01, r02, r10, r11, r12, r20, r21, r22;
    quat_to_mat(qw, qx, qy, qz, r00, r01, r02, r10, r11, r12, r20, r21, r22);

    float gx = g_sim.car_goals[i * 3 + 0];
    float gy = g_sim.car_goals[i * 3 + 1];
    float gz = g_sim.car_goals[i * 3 + 2];
    float dx = gx - px;
    float dy = gy - py;
    float dz = gz - pz;

    float* o = g_sim.obs.data() + i * OBS_DIM;
    o[9] = clamp_f32((r00 * dx + r10 * dy + r20 * dz) * INV_GOAL, -F2, F2);
    o[10] = clamp_f32((r01 * dx + r11 * dy + r21 * dz) * INV_GOAL, -F2, F2);
    o[11] = clamp_f32((r02 * dx + r12 * dy + r22 * dz) * INV_GOAL, -F2, F2);
    o[50] = clamp_f32(gx * INV_POLE_XZ, -F2, F2);
    o[51] = clamp_f32(gy * INV_POLE_Y, -F2, F2);
    o[52] = clamp_f32(gz * INV_POLE_XZ, -F2, F2);
}

void write_obs_for_car(
    int i,
    float px, float py, float pz,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    float vx, float vy, float vz,
    float wbx, float wby, float wbz,
    float wc0, float wc1, float wc2, float wc3,
    float suc_s,
    float c_front, float c_back, float c_left, float c_right, float c_top, float c_bot, float c_any
) {
    float* o = g_sim.obs.data() + i * OBS_DIM;
    const float* pa = g_sim.prev_action.data() + i * ACT_DIM;
    const float gx_w = g_sim.car_goals[i * 3 + 0];
    const float gy_w = g_sim.car_goals[i * 3 + 1];
    const float gz_w = g_sim.car_goals[i * 3 + 2];

    // 0..2: body-frame linear velocity
    o[0] = clamp_f32((r00 * vx + r10 * vy + r20 * vz) * INV_VEL, -F2, F2);
    o[1] = clamp_f32((r01 * vx + r11 * vy + r21 * vz) * INV_VEL, -F2, F2);
    o[2] = clamp_f32((r02 * vx + r12 * vy + r22 * vz) * INV_VEL, -F2, F2);

    // 3..5: body-frame angular velocity
    o[3] = clamp_f32(wbx * INV_ANGVEL, -F2, F2);
    o[4] = clamp_f32(wby * INV_ANGVEL, -F2, F2);
    o[5] = clamp_f32(wbz * INV_ANGVEL, -F2, F2);

    // 6..8: gravity direction (0, -1, 0) in body frame = -row 1 of R
    o[6] = -r10;
    o[7] = -r11;
    o[8] = -r12;

    // 9..11: relative goal position in body frame
    float gx = gx_w - px;
    float gy = gy_w - py;
    float gz = gz_w - pz;
    o[9] = clamp_f32((r00 * gx + r10 * gy + r20 * gz) * INV_GOAL, -F2, F2);
    o[10] = clamp_f32((r01 * gx + r11 * gy + r21 * gz) * INV_GOAL, -F2, F2);
    o[11] = clamp_f32((r02 * gx + r12 * gy + r22 * gz) * INV_GOAL, -F2, F2);

    // 12: normalized height
    o[12] = clamp_f32(py * INV_HEIGHT, -F2, F2);

    // 13..16: wheel contacts
    o[13] = wc0;
    o[14] = wc1;
    o[15] = wc2;
    o[16] = wc3;

    // 17: suction state
    o[17] = suc_s;

    // 18..26: previous action
    for (int a = 0; a < ACT_DIM; ++a) {
        o[18 + a] = pa[a];
    }

    // 27..42: 16 distance rays in body frame
    constexpr float inv_max = F1 / OBS_RAY_MAX;
    for (int r = 0; r < NUM_OBS_RAYS; ++r) {
        float bdx = g_sim.obs_ray_dirs[r * 3 + 0];
        float bdy = g_sim.obs_ray_dirs[r * 3 + 1];
        float bdz = g_sim.obs_ray_dirs[r * 3 + 2];
        float wdx = r00 * bdx + r01 * bdy + r02 * bdz;
        float wdy = r10 * bdx + r11 * bdy + r12 * bdz;
        float wdz = r20 * bdx + r21 * bdy + r22 * bdz;
        float t, nx, ny, nz;
        if (raycast_world(px, py, pz, wdx, wdy, wdz, OBS_RAY_MAX, t, nx, ny, nz) && t < OBS_RAY_MAX) {
            o[27 + r] = t * inv_max;
        } else {
            o[27 + r] = F1;
        }
    }

    // 43..49: hull collision sensors
    o[43] = c_front;
    o[44] = c_back;
    o[45] = c_left;
    o[46] = c_right;
    o[47] = c_top;
    o[48] = c_bot;
    o[49] = c_any;

    // 50..52: normalized world pole xyz (sync_pole_obs)
    o[50] = clamp_f32(gx_w * INV_POLE_XZ, -F2, F2);
    o[51] = clamp_f32(gy_w * INV_POLE_Y, -F2, F2);
    o[52] = clamp_f32(gz_w * INV_POLE_XZ, -F2, F2);
}

void compute_lidar_batch(const float* ray_dirs, int n_rays, float max_dist, float* out) {
    const int n = g_sim.num_cars;
    const int nb = g_sim.n_boxes;
    const int na = g_sim.n_arcs;
    const float inv_max = F1 / max_dist;
    const float max_d2 = max_dist * max_dist;

    const float* bc = g_sim.box_center.data();
    const float* bh = g_sim.box_half.data();
    const float* br = g_sim.box_rot.data();
    const float* br_rad = g_sim.box_obb_rad.data();
    const uint8_t* is_aa = g_sim.box_is_aa.data();

    const float* ac = g_sim.arc_center.data();
    const float* ar = g_sim.arc_rot.data();
    const float* ap = g_sim.arc_params.data();
    const float* ab = g_sim.arc_bsphere.data();
    const float* ab_r = g_sim.arc_bsphere_r.data();

    float* aa_bounds = g_sim.aa_bounds.data();
    int32_t* obb_idx = g_sim.obb_idx.data();
    int32_t* arc_idx = g_sim.arc_idx.data();

    for (int i = 0; i < n; ++i) {
        const float px = g_sim.pos[i * 3 + 0];
        const float py = g_sim.pos[i * 3 + 1];
        const float pz = g_sim.pos[i * 3 + 2];
        float r00, r01, r02, r10, r11, r12, r20, r21, r22;
        quat_to_mat(g_sim.quat[i * 4 + 0], g_sim.quat[i * 4 + 1],
                    g_sim.quat[i * 4 + 2], g_sim.quat[i * 4 + 3],
                    r00, r01, r02, r10, r11, r12, r20, r21, r22);

        // 1. Per-car box culling + relative AABB bounds precomputation (once per car)
        int n_aa = 0;
        int n_obb = 0;
        for (int b = 0; b < nb; ++b) {
            float cx = bc[b * 3 + 0], cy = bc[b * 3 + 1], cz = bc[b * 3 + 2];
            float hx = bh[b * 3 + 0], hy = bh[b * 3 + 1], hz = bh[b * 3 + 2];
            if (is_aa[b]) {
                float dx = std::fabs(px - cx) - hx; if (dx < F0) dx = F0;
                float dy = std::fabs(py - cy) - hy; if (dy < F0) dy = F0;
                float dz = std::fabs(pz - cz) - hz; if (dz < F0) dz = F0;
                if (dx * dx + dy * dy + dz * dz < max_d2) {
                    float* dst = aa_bounds + n_aa * 6;
                    dst[0] = (cx - hx) - px;
                    dst[1] = (cx + hx) - px;
                    dst[2] = (cy - hy) - py;
                    dst[3] = (cy + hy) - py;
                    dst[4] = (cz - hz) - pz;
                    dst[5] = (cz + hz) - pz;
                    ++n_aa;
                }
            } else {
                float rx = px - cx, ry = py - cy, rz = pz - cz;
                float r_lim = max_dist + br_rad[b];
                if (rx * rx + ry * ry + rz * rz < r_lim * r_lim) {
                    obb_idx[n_obb++] = b;
                }
            }
        }

        // 2. Per-car arc bounding-sphere cull
        int n_act_arcs = 0;
        for (int a = 0; a < na; ++a) {
            float rx = ab[a * 4 + 0] - px;
            float ry = ab[a * 4 + 1] - py;
            float rz = ab[a * 4 + 2] - pz;
            float r_lim = max_dist + ab_r[a];
            if (rx * rx + ry * ry + rz * rz < r_lim * r_lim) {
                arc_idx[n_act_arcs++] = a;
            }
        }

        // 3. Cast all rays for this car with branchless AABB slabs
        float* row = out + i * n_rays;
        for (int r = 0; r < n_rays; ++r) {
            float bdx = ray_dirs[r * 3 + 0];
            float bdy = ray_dirs[r * 3 + 1];
            float bdz = ray_dirs[r * 3 + 2];
            float wdx = r00 * bdx + r01 * bdy + r02 * bdz;
            float wdy = r10 * bdx + r11 * bdy + r12 * bdz;
            float wdz = r20 * bdx + r21 * bdy + r22 * bdz;

            float inv_dx = (std::fabs(wdx) >= EPS) ? (F1 / wdx) : F_INV_BIG;
            float inv_dy = (std::fabs(wdy) >= EPS) ? (F1 / wdy) : F_INV_BIG;
            float inv_dz = (std::fabs(wdz) >= EPS) ? (F1 / wdz) : F_INV_BIG;

            float best_t = max_dist;

            for (int k = 0; k < n_aa; ++k) {
                const float* ab6 = aa_bounds + k * 6;
                float tx1 = ab6[0] * inv_dx;
                float tx2 = ab6[1] * inv_dx;
                float tmin = tx1 < tx2 ? tx1 : tx2;
                float tmax = tx1 < tx2 ? tx2 : tx1;

                float ty1 = ab6[2] * inv_dy;
                float ty2 = ab6[3] * inv_dy;
                float tymin = ty1 < ty2 ? ty1 : ty2;
                float tymax = ty1 < ty2 ? ty2 : ty1;
                if (tymin > tmin) tmin = tymin;
                if (tymax < tmax) tmax = tymax;

                if (tmax < tmin || tmax < F0 || tmin >= best_t) continue;

                float tz1 = ab6[4] * inv_dz;
                float tz2 = ab6[5] * inv_dz;
                float tzmin = tz1 < tz2 ? tz1 : tz2;
                float tzmax = tz1 < tz2 ? tz2 : tz1;
                if (tzmin > tmin) tmin = tzmin;
                if (tzmax < tmax) tmax = tzmax;

                if (tmax >= tmin && tmin >= F0 && tmin < best_t) {
                    best_t = tmin;
                }
            }

            for (int k = 0; k < n_obb; ++k) {
                int b = obb_idx[k];
                float t, nx, ny, nz;
                if (ray_box(px, py, pz, wdx, wdy, wdz, best_t,
                            bc[b * 3], bc[b * 3 + 1], bc[b * 3 + 2],
                            bh[b * 3], bh[b * 3 + 1], bh[b * 3 + 2],
                            br + b * 9, t, nx, ny, nz) && t < best_t) {
                    best_t = t;
                }
            }

            for (int k = 0; k < n_act_arcs; ++k) {
                int a = arc_idx[k];
                if (ray_hits_sphere(px, py, pz, wdx, wdy, wdz, best_t,
                                    ab[a * 4], ab[a * 4 + 1], ab[a * 4 + 2], ab[a * 4 + 3])) {
                    float t, nx, ny, nz;
                    if (ray_arc(px, py, pz, wdx, wdy, wdz, best_t,
                                ac[a * 3], ac[a * 3 + 1], ac[a * 3 + 2],
                                ar + a * 9, ap + a * 5, t, nx, ny, nz) && t < best_t) {
                        best_t = t;
                    }
                }
            }

            row[r] = (best_t < max_dist) ? (best_t * inv_max) : F1;
        }
    }
}

void compute_all_lidars() {
    if (g_sim.num_cars <= 0) return;
    compute_lidar_batch(g_sim.lidar_ray_dirs, LIDAR_DIM, LIDAR_MAX_DIST, g_sim.lidar.data());
    compute_lidar_batch(g_sim.peri_ray_dirs, PERI_DIM, PERI_MAX_DIST, g_sim.peri_lidar.data());
}

}  // namespace

extern "C" {

WASM_EXPORT void sim_init(int num_cars, int seed) {
    init_ray_tables();
    int n = num_cars < 1 ? 1 : num_cars;
    g_sim.num_cars = n;
    g_sim.seed = seed;

    g_sim.pos.assign(n * 3, 0.0f);
    g_sim.quat.assign(n * 4, 0.0f);
    g_sim.vel.assign(n * 3, 0.0f);
    g_sim.angvel.assign(n * 3, 0.0f);
    g_sim.wheel_comp.assign(n * NUM_WHEELS, 0.0f);
    g_sim.wheel_contact.assign(n * NUM_WHEELS, 0.0f);
    g_sim.wheel_spin.assign(n * NUM_WHEELS, 0.0f);
    g_sim.wheel_steer.assign(n * 2, 0.0f);
    g_sim.suction_strength.assign(n, 0.0f);
    g_sim.suction_normal.assign(n * 3, 0.0f);
    g_sim.thruster_level.assign(n * NUM_THRUSTERS, 0.0f);
    g_sim.hull_collision.assign(n * NUM_COLLISION_SENSORS, 0.0f);
    g_sim.prev_action.assign(n * ACT_DIM, 0.0f);
    g_sim.actions.assign(n * ACT_DIM, 0.0f);
    g_sim.step_count.assign(n, 0);
    g_sim.rng_state.assign(n * 4, 0);
    g_sim.car_goals.assign(n * 3, 0.0f);
    for (int i = 0; i < n; ++i) {
        g_sim.car_goals[i * 3 + 0] = g_sim.goal_x;
        g_sim.car_goals[i * 3 + 1] = g_sim.goal_y;
        g_sim.car_goals[i * 3 + 2] = g_sim.goal_z;
    }

    g_sim.obs.assign(n * OBS_DIM, 0.0f);
    g_sim.lidar.assign(n * LIDAR_DIM, 1.0f);
    g_sim.peri_lidar.assign(n * PERI_DIM, 1.0f);

    if (g_sim.aa_bounds.empty()) g_sim.aa_bounds.assign(6, 0.0f);
    if (g_sim.obb_idx.empty()) g_sim.obb_idx.assign(1, 0);
    if (g_sim.arc_idx.empty()) g_sim.arc_idx.assign(1, 0);

    nn_ensure_capacity(n);
    sim_reset(seed);
}

WASM_EXPORT void sim_set_world(const float* boxes_data, int n_boxes, const float* arcs_data, int n_arcs) {
    int nb = (boxes_data && n_boxes > 0) ? n_boxes : 0;
    g_sim.n_boxes = nb;
    g_sim.box_center.resize(nb * 3);
    g_sim.box_half.resize(nb * 3);
    g_sim.box_rot.resize(nb * 9);
    g_sim.box_bsphere_r2.resize(nb);
    g_sim.box_obb_rad.resize(nb);
    g_sim.box_is_aa.resize(nb);
    g_sim.box_flags.resize(nb);

    for (int b = 0; b < nb; ++b) {
        const float* src = boxes_data + b * 16;
        g_sim.box_center[b * 3 + 0] = src[0];
        g_sim.box_center[b * 3 + 1] = src[1];
        g_sim.box_center[b * 3 + 2] = src[2];
        float hx = src[3], hy = src[4], hz = src[5];
        g_sim.box_half[b * 3 + 0] = hx;
        g_sim.box_half[b * 3 + 1] = hy;
        g_sim.box_half[b * 3 + 2] = hz;
        float r2 = hx * hx + hy * hy + hz * hz;
        g_sim.box_bsphere_r2[b] = r2;
        g_sim.box_obb_rad[b] = std::sqrt(r2);
        for (int k = 0; k < 9; ++k) {
            g_sim.box_rot[b * 9 + k] = src[6 + k];
        }
        g_sim.box_is_aa[b] = (src[6] > F_AA_THRESH && src[10] > F_AA_THRESH && src[14] > F_AA_THRESH) ? 1 : 0;
        g_sim.box_flags[b] = static_cast<int32_t>(src[15]);
    }

    int na = (arcs_data && n_arcs > 0) ? n_arcs : 0;
    g_sim.n_arcs = na;
    g_sim.arc_center.resize(na * 3);
    g_sim.arc_rot.resize(na * 9);
    g_sim.arc_params.resize(na * 5);
    g_sim.arc_bsphere.resize(na * 4);
    g_sim.arc_bsphere_r.resize(na);
    g_sim.arc_flags.resize(na);

    for (int a = 0; a < na; ++a) {
        const float* src = arcs_data + a * 18;
        float cx = src[0], cy = src[1], cz = src[2];
        g_sim.arc_center[a * 3 + 0] = cx;
        g_sim.arc_center[a * 3 + 1] = cy;
        g_sim.arc_center[a * 3 + 2] = cz;
        for (int k = 0; k < 9; ++k) {
            g_sim.arc_rot[a * 9 + k] = src[3 + k];
        }
        float rad = src[12], half_w = src[13], half_t = src[14], th_c = src[15], th_h = src[16];
        g_sim.arc_params[a * 5 + 0] = rad;
        g_sim.arc_params[a * 5 + 1] = half_w;
        g_sim.arc_params[a * 5 + 2] = half_t;
        g_sim.arc_params[a * 5 + 3] = th_c;
        g_sim.arc_params[a * 5 + 4] = th_h;
        float r_out = rad + half_t;
        float r_sq = r_out * r_out + half_w * half_w;
        g_sim.arc_bsphere[a * 4 + 0] = cx;
        g_sim.arc_bsphere[a * 4 + 1] = cy;
        g_sim.arc_bsphere[a * 4 + 2] = cz;
        g_sim.arc_bsphere[a * 4 + 3] = r_sq;
        g_sim.arc_bsphere_r[a] = std::sqrt(r_sq);
        g_sim.arc_flags[a] = static_cast<int32_t>(src[17]);
    }

    g_sim.aa_bounds.resize(static_cast<size_t>(std::max(1, nb)) * 6);
    g_sim.obb_idx.resize(static_cast<size_t>(std::max(1, nb)));
    g_sim.arc_idx.resize(static_cast<size_t>(std::max(1, na)));
}

WASM_EXPORT void sim_set_spawn(float x, float y, float z, float pos_noise, float yaw_noise) {
    g_sim.spawn_x = x;
    g_sim.spawn_y = y;
    g_sim.spawn_z = z;
    g_sim.spawn_pos_noise = pos_noise;
    g_sim.spawn_yaw_noise = yaw_noise;
}

WASM_EXPORT void sim_set_goal(float x, float y, float z, float radius) {
    g_sim.goal_x = x;
    g_sim.goal_y = y;
    g_sim.goal_z = z;
    g_sim.goal_radius = radius;
    g_sim.goal_r2 = radius * radius;
    for (int i = 0; i < g_sim.num_cars; ++i) {
        g_sim.car_goals[i * 3 + 0] = x;
        g_sim.car_goals[i * 3 + 1] = y;
        g_sim.car_goals[i * 3 + 2] = z;
        sync_goal_obs_for_car(i);
    }
}

WASM_EXPORT void sim_set_car_goal(int car_idx, float x, float y, float z) {
    if (car_idx < 0 || car_idx >= g_sim.num_cars) return;
    g_sim.car_goals[car_idx * 3 + 0] = x;
    g_sim.car_goals[car_idx * 3 + 1] = y;
    g_sim.car_goals[car_idx * 3 + 2] = z;
    sync_goal_obs_for_car(car_idx);
}

WASM_EXPORT void sim_reset(int seed) {
    if (g_sim.num_cars <= 0) return;
    init_ray_tables();
    g_sim.seed = seed;
    seed_rng(seed);

    const int n = g_sim.num_cars;
    for (int i = 0; i < n; ++i) {
        uint32_t s0 = g_sim.rng_state[i * 4 + 0];
        uint32_t s1 = g_sim.rng_state[i * 4 + 1];
        uint32_t s2 = g_sim.rng_state[i * 4 + 2];
        uint32_t s3 = g_sim.rng_state[i * 4 + 3];
        float u0 = rng_uniform(s0, s1, s2, s3);
        float u1 = rng_uniform(s0, s1, s2, s3);
        float u2 = rng_uniform(s0, s1, s2, s3);
        g_sim.rng_state[i * 4 + 0] = s0;
        g_sim.rng_state[i * 4 + 1] = s1;
        g_sim.rng_state[i * 4 + 2] = s2;
        g_sim.rng_state[i * 4 + 3] = s3;

        float px = g_sim.spawn_x + (u0 * F2 - F1) * g_sim.spawn_pos_noise;
        float py = g_sim.spawn_y;
        float pz = g_sim.spawn_z + (u1 * F2 - F1) * g_sim.spawn_pos_noise;
        float yaw = (u2 * F2 - F1) * g_sim.spawn_yaw_noise;
        float half_yaw = F05 * yaw;
        float qw = std::cos(half_yaw);
        float qx = F0;
        float qy = std::sin(half_yaw);
        float qz = F0;

        g_sim.pos[i * 3 + 0] = px;
        g_sim.pos[i * 3 + 1] = py;
        g_sim.pos[i * 3 + 2] = pz;
        g_sim.quat[i * 4 + 0] = qw;
        g_sim.quat[i * 4 + 1] = qx;
        g_sim.quat[i * 4 + 2] = qy;
        g_sim.quat[i * 4 + 3] = qz;
        g_sim.vel[i * 3 + 0] = F0;
        g_sim.vel[i * 3 + 1] = F0;
        g_sim.vel[i * 3 + 2] = F0;
        g_sim.angvel[i * 3 + 0] = F0;
        g_sim.angvel[i * 3 + 1] = F0;
        g_sim.angvel[i * 3 + 2] = F0;

        for (int w = 0; w < NUM_WHEELS; ++w) {
            g_sim.wheel_comp[i * NUM_WHEELS + w] = F0;
            g_sim.wheel_contact[i * NUM_WHEELS + w] = F0;
            g_sim.wheel_spin[i * NUM_WHEELS + w] = F0;
        }
        g_sim.wheel_steer[i * 2 + 0] = F0;
        g_sim.wheel_steer[i * 2 + 1] = F0;

        g_sim.suction_strength[i] = F0;
        g_sim.suction_normal[i * 3 + 0] = F0;
        g_sim.suction_normal[i * 3 + 1] = F1;
        g_sim.suction_normal[i * 3 + 2] = F0;

        for (int th = 0; th < NUM_THRUSTERS; ++th) {
            g_sim.thruster_level[i * NUM_THRUSTERS + th] = F0;
        }
        for (int cs = 0; cs < NUM_COLLISION_SENSORS; ++cs) {
            g_sim.hull_collision[i * NUM_COLLISION_SENSORS + cs] = F0;
        }
        for (int a = 0; a < ACT_DIM; ++a) {
            g_sim.prev_action[i * ACT_DIM + a] = F0;
            g_sim.actions[i * ACT_DIM + a] = F0;
        }
        g_sim.step_count[i] = 0;

        float r00, r01, r02, r10, r11, r12, r20, r21, r22;
        quat_to_mat(qw, qx, qy, qz, r00, r01, r02, r10, r11, r12, r20, r21, r22);
        write_obs_for_car(i, px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                          F0, F0, F0, F0, F0, F0, F0, F0, F0, F0, F0,
                          F0, F0, F0, F0, F0, F0, F0);
        nn_reset_hidden_car(i);
    }

    compute_all_lidars();
}

WASM_EXPORT void sim_step(const float* actions) {
    const int n = g_sim.num_cars;
    if (n <= 0) return;

    const float* act_src = (actions != nullptr) ? actions : g_sim.actions.data();
    const float lin_damp_fac = clamp_f32(F1 - LIN_DRAG * DT, F0, F1);
    const float ang_damp_fac = clamp_f32(F1 - ANG_DRAG * DT, F0, F1);
    const int nb = g_sim.n_boxes;
    const int na = g_sim.n_arcs;
    const float* bc = g_sim.box_center.data();
    const float* bh = g_sim.box_half.data();
    const float* br = g_sim.box_rot.data();
    const float* ab = g_sim.arc_bsphere.data();

    for (int i = 0; i < n; ++i) {
        float px = g_sim.pos[i * 3 + 0];
        float py = g_sim.pos[i * 3 + 1];
        float pz = g_sim.pos[i * 3 + 2];
        float qw = g_sim.quat[i * 4 + 0];
        float qx = g_sim.quat[i * 4 + 1];
        float qy = g_sim.quat[i * 4 + 2];
        float qz = g_sim.quat[i * 4 + 3];
        float vx = g_sim.vel[i * 3 + 0];
        float vy = g_sim.vel[i * 3 + 1];
        float vz = g_sim.vel[i * 3 + 2];
        float wbx = g_sim.angvel[i * 3 + 0];
        float wby = g_sim.angvel[i * 3 + 1];
        float wbz = g_sim.angvel[i * 3 + 2];

        float ws[4] = {
            g_sim.wheel_spin[i * 4 + 0],
            g_sim.wheel_spin[i * 4 + 1],
            g_sim.wheel_spin[i * 4 + 2],
            g_sim.wheel_spin[i * 4 + 3],
        };
        float wc[4] = {F0, F0, F0, F0};
        float wcomp[4] = {F0, F0, F0, F0};

        const float* ai = act_src + i * ACT_DIM;
        float a_thr = clamp_f32(ai[0], -F1, F1);
        float a_str = clamp_f32(ai[1], -F1, F1);
        float tlv[6] = {
            clamp_f32(ai[2], F0, F1),
            clamp_f32(ai[3], F0, F1),
            clamp_f32(ai[4], F0, F1),
            clamp_f32(ai[5], F0, F1),
            clamp_f32(ai[6], F0, F1),
            clamp_f32(ai[7], F0, F1),
        };
        float a_suc = clamp_f32(ai[8], F0, F1);

        float* pa = g_sim.prev_action.data() + i * ACT_DIM;
        pa[0] = a_thr;
        pa[1] = a_str;
        for (int k = 0; k < 6; ++k) {
            pa[2 + k] = tlv[k];
            g_sim.thruster_level[i * NUM_THRUSTERS + k] = tlv[k];
        }
        pa[8] = a_suc;
        if (actions != nullptr && actions != g_sim.actions.data()) {
            std::memcpy(g_sim.actions.data() + i * ACT_DIM, pa, ACT_DIM * sizeof(float));
        }

        float steer_ang = a_str * MAX_STEER;
        float cos_str = std::cos(steer_ang);
        float sin_str = std::sin(steer_ang);
        g_sim.wheel_steer[i * 2 + 0] = steer_ang;
        g_sim.wheel_steer[i * 2 + 1] = steer_ang;

        // Precompute body-frame thruster force & torque once per policy step
        float tb_fx = F0, tb_fy = F0, tb_fz = F0;
        float tb_tx = F0, tb_ty = F0, tb_tz = F0;
        for (int th = 0; th < NUM_THRUSTERS; ++th) {
            if (tlv[th] > F0) {
                float fmag = tlv[th] * THRUSTER_FORCE[th];
                float fx_b = THRUSTER_DIR[th][0] * fmag;
                float fy_b = THRUSTER_DIR[th][1] * fmag;
                float fz_b = THRUSTER_DIR[th][2] * fmag;
                tb_fx += fx_b; tb_fy += fy_b; tb_fz += fz_b;
                float rx_b = THRUSTER_POS[th][0];
                float ry_b = THRUSTER_POS[th][1];
                float rz_b = THRUSTER_POS[th][2];
                tb_tx += ry_b * fz_b - rz_b * fy_b;
                tb_ty += rz_b * fx_b - rx_b * fz_b;
                tb_tz += rx_b * fy_b - ry_b * fx_b;
            }
        }

        float suc_s = F0;
        float suc_nx = F0, suc_ny = F1, suc_nz = F0;
        float c_front = F0, c_back = F0, c_left = F0, c_right = F0, c_top = F0, c_bot = F0, c_any = F0;

        float r00, r01, r02, r10, r11, r12, r20, r21, r22;
        quat_to_mat(qw, qx, qy, qz, r00, r01, r02, r10, r11, r12, r20, r21, r22);

        for (int step = 0; step < SUBSTEPS; ++step) {
            float p_px = px, p_py = py, p_pz = pz;
            float pr00 = r00, pr01 = r01, pr02 = r02;
            float pr10 = r10, pr11 = r11, pr12 = r12;
            float pr20 = r20, pr21 = r21, pr22 = r22;

            float wwx = r00 * wbx + r01 * wby + r02 * wbz;
            float wwy = r10 * wbx + r11 * wby + r12 * wbz;
            float wwz = r20 * wbx + r21 * wby + r22 * wbz;

            float fx_w = r00 * tb_fx + r01 * tb_fy + r02 * tb_fz;
            float fy_w = r10 * tb_fx + r11 * tb_fy + r12 * tb_fz - GRAVITY * MASS;
            float fz_w = r20 * tb_fx + r21 * tb_fy + r22 * tb_fz;

            float tx_b = tb_tx, ty_b = tb_ty, tz_b = tb_tz;

            // --- Underbody suction ---
            suc_s = F0;
            if (a_suc > F0) {
                float sox = px + r01 * SUC_RAY_Y;
                float soy = py + r11 * SUC_RAY_Y;
                float soz = pz + r21 * SUC_RAY_Y;
                float st, snx, sny, snz;
                if (raycast_world(sox, soy, soz, -r01, -r11, -r21, SUC_MAX_D, st, snx, sny, snz) && st < SUC_MAX_D) {
                    float cos_a = r01 * snx + r11 * sny + r21 * snz;
                    if (cos_a > SUC_MIN_COS) {
                        float fd = smoothstep_f32(F1 - st * INV_SUC_D);
                        float fa = smoothstep_f32((cos_a - SUC_MIN_COS) * INV_SUC_COS_SPAN);
                        suc_s = a_suc * fd * fa;
                        float f_suc = suc_s * SUC_MAX_F;
                        fx_w -= f_suc * snx;
                        fy_w -= f_suc * sny;
                        fz_w -= f_suc * snz;
                        suc_nx = snx; suc_ny = sny; suc_nz = snz;
                    }
                }
            }

            // --- Four raycast wheels ---
            for (int w = 0; w < 4; ++w) { wc[w] = F0; wcomp[w] = F0; }
            float wdx = -r01, wdy = -r11, wdz = -r21;

            for (int w = 0; w < 4; ++w) {
                float mx = WHEEL_MOUNTS[w][0];
                float my = WHEEL_MOUNTS[w][1];
                float mz = WHEEL_MOUNTS[w][2];
                float rmx = r00 * mx + r01 * my + r02 * mz;
                float rmy = r10 * mx + r11 * my + r12 * mz;
                float rmz = r20 * mx + r21 * my + r22 * mz;
                float wt, wnx, wny, wnz;
                if (raycast_world(px + rmx, py + rmy, pz + rmz, wdx, wdy, wdz, WHEEL_RAY_LEN,
                                  wt, wnx, wny, wnz) && wt < WHEEL_RAY_LEN) {
                    float comp = WHEEL_RAY_LEN - wt;
                    if (comp > REST_LEN) comp = REST_LEN;
                    float rcx = rmx + wdx * wt;
                    float rcy = rmy + wdy * wt;
                    float rcz = rmz + wdz * wt;

                    float vpx = vx + (wwy * rcz - wwz * rcy);
                    float vpy = vy + (wwz * rcx - wwx * rcz);
                    float vpz = vz + (wwx * rcy - wwy * rcx);

                    float vn = vpx * wnx + vpy * wny + vpz * wnz;
                    float fn = K_SUSP * comp - C_SUSP * vn;
                    if (fn > F0) {
                        float bfx = (w < 2) ? sin_str : F0;
                        float bfz = (w < 2) ? cos_str : F1;
                        float wfx = r00 * bfx + r02 * bfz;
                        float wfy = r10 * bfx + r12 * bfz;
                        float wfz = r20 * bfx + r22 * bfz;

                        float dot_fn = wfx * wnx + wfy * wny + wfz * wnz;
                        float pfx = wfx - dot_fn * wnx;
                        float pfy = wfy - dot_fn * wny;
                        float pfz = wfz - dot_fn * wnz;
                        float inv_pf = F1 / (std::sqrt(pfx * pfx + pfy * pfy + pfz * pfz) + EPS);
                        pfx *= inv_pf; pfy *= inv_pf; pfz *= inv_pf;

                        float plx = wny * pfz - wnz * pfy;
                        float ply = wnz * pfx - wnx * pfz;
                        float plz = wnx * pfy - wny * pfx;

                        float v_long = vpx * pfx + vpy * pfy + vpz * pfz;
                        float v_lat = vpx * plx + vpy * ply + vpz * plz;

                        float f_long;
                        if (a_thr >= F0) {
                            f_long = a_thr * DRIVE_F_WHEEL;
                        } else if (v_long > F_VEL_BRAKE) {
                            f_long = a_thr * BRAKE_F_WHEEL;
                        } else {
                            f_long = a_thr * DRIVE_F_WHEEL * F05;
                        }
                        f_long -= F180 * v_long;
                        float f_lat = -C_LAT * v_lat;

                        float max_ft = MU_TIRE * fn;
                        float ft_sq = f_long * f_long + f_lat * f_lat;
                        if (ft_sq > max_ft * max_ft) {
                            float scale = max_ft / (std::sqrt(ft_sq) + EPS);
                            f_long *= scale;
                            f_lat *= scale;
                        }

                        float twx = fn * wnx + f_long * pfx + f_lat * plx;
                        float twy = fn * wny + f_long * pfy + f_lat * ply;
                        float twz = fn * wnz + f_long * pfz + f_lat * plz;
                        fx_w += twx; fy_w += twy; fz_w += twz;

                        float qtx = rcy * twz - rcz * twy;
                        float qty = rcz * twx - rcx * twz;
                        float qtz = rcx * twy - rcy * twx;
                        tx_b += r00 * qtx + r10 * qty + r20 * qtz;
                        ty_b += r01 * qtx + r11 * qty + r21 * qtz;
                        tz_b += r02 * qtx + r12 * qty + r22 * qtz;

                        ws[w] += v_long * INV_WHEEL_R * DT;
                        wc[w] = F1;
                        wcomp[w] = comp;
                    }
                } else {
                    ws[w] += a_thr * F15 * DT;
                }
            }

            // --- Semi-implicit Euler integration ---
            vx = (vx + fx_w * INV_MASS * DT) * lin_damp_fac;
            vy = (vy + fy_w * INV_MASS * DT) * lin_damp_fac;
            vz = (vz + fz_w * INV_MASS * DT) * lin_damp_fac;

            float iwx = IX * wbx, iwy = IY * wby, iwz = IZ * wbz;
            float gx_b = wby * iwz - wbz * iwy;
            float gy_b = wbz * iwx - wbx * iwz;
            float gz_b = wbx * iwy - wby * iwx;
            wbx = (wbx + (tx_b - gx_b) * INV_IX * DT) * ang_damp_fac;
            wby = (wby + (ty_b - gy_b) * INV_IY * DT) * ang_damp_fac;
            wbz = (wbz + (tz_b - gz_b) * INV_IZ * DT) * ang_damp_fac;

            px += vx * DT;
            py += vy * DT;
            pz += vz * DT;

            float dqw = F05 * (-qx * wbx - qy * wby - qz * wbz);
            float dqx = F05 * (qw * wbx + qy * wbz - qz * wby);
            float dqy = F05 * (qw * wby - qx * wbz + qz * wbx);
            float dqz = F05 * (qw * wbz + qx * wby - qy * wbx);
            qw += dqw * DT; qx += dqx * DT; qy += dqy * DT; qz += dqz * DT;
            float inv_qn = F1 / (std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + EPS);
            qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

            quat_to_mat(qw, qx, qy, qz, r00, r01, r02, r10, r11, r12, r20, r21, r22);

            // --- Broadphase for hull contacts ---
            bool has_hull_cand = false;
            if (nb > 0 || na > 0) {
                float cmx = F05 * (p_px + px);
                float cmy = F05 * (p_py + py);
                float cmz = F05 * (p_pz + pz);
                float cdx = px - p_px, cdy = py - p_py, cdz = pz - p_pz;
                float car_r = F_CAR_R + F05 * std::sqrt(cdx * cdx + cdy * cdy + cdz * cdz);
                for (int m = 0; m < nb; ++m) {
                    float bx = cmx - bc[m * 3 + 0];
                    float by = cmy - bc[m * 3 + 1];
                    float bz = cmz - bc[m * 3 + 2];
                    const float* rot = br + m * 9;
                    float lx = rot[0] * bx + rot[3] * by + rot[6] * bz;
                    if (std::fabs(lx) <= bh[m * 3 + 0] + car_r) {
                        float ly = rot[1] * bx + rot[4] * by + rot[7] * bz;
                        if (std::fabs(ly) <= bh[m * 3 + 1] + car_r) {
                            float lz = rot[2] * bx + rot[5] * by + rot[8] * bz;
                            if (std::fabs(lz) <= bh[m * 3 + 2] + car_r) {
                                has_hull_cand = true;
                                break;
                            }
                        }
                    }
                }
                if (!has_hull_cand) {
                    for (int k = 0; k < na; ++k) {
                        float ax = cmx - ab[k * 4 + 0];
                        float ay = cmy - ab[k * 4 + 1];
                        float az = cmz - ab[k * 4 + 2];
                        float r_sum = car_r + g_sim.arc_bsphere_r[k];
                        if (ax * ax + ay * ay + az * az <= r_sum * r_sum) {
                            has_hull_cand = true;
                            break;
                        }
                    }
                }
            }

            if (has_hull_cand) {
                float corr_x = F0, corr_y = F0, corr_z = F0;
                int n_static_hits = 0;
                float sweep_x = F0, sweep_y = F0, sweep_z = F0;

                for (int hp = 0; hp < NUM_HULL_POINTS; ++hp) {
                    float hbx = HULL_POINTS[hp][0];
                    float hby = HULL_POINTS[hp][1];
                    float hbz = HULL_POINTS[hp][2];

                    float rhx = r00 * hbx + r01 * hby + r02 * hbz;
                    float rhy = r10 * hbx + r11 * hby + r12 * hbz;
                    float rhz = r20 * hbx + r21 * hby + r22 * hbz;
                    float hcx = px + rhx, hcy = py + rhy, hcz = pz + rhz;

                    float hpx = p_px + (pr00 * hbx + pr01 * hby + pr02 * hbz);
                    float hpy = p_py + (pr10 * hbx + pr11 * hby + pr12 * hbz);
                    float hpz = p_pz + (pr20 * hbx + pr21 * hby + pr22 * hbz);

                    float sdx = hcx - hpx, sdy = hcy - hpy, sdz = hcz - hpz;
                    float sdist_sq = sdx * sdx + sdy * sdy + sdz * sdz;

                    float pen = F0;
                    float cnx = F0, cny = F0, cnz = F0;
                    bool is_swept = false;

                    if (sdist_sq > F_SWEEP_THRESH_SQ) {
                        float sdist = std::sqrt(sdist_sq);
                        float inv_sd = F1 / sdist;
                        float st, snx, sny, snz;
                        if (raycast_world(hpx, hpy, hpz, sdx * inv_sd, sdy * inv_sd, sdz * inv_sd,
                                          sdist, st, snx, sny, snz) && st < sdist) {
                            float hit_x = hpx + sdx * inv_sd * st;
                            float hit_y = hpy + sdy * inv_sd * st;
                            float hit_z = hpz + sdz * inv_sd * st;
                            pen = -((hcx - hit_x) * snx + (hcy - hit_y) * sny + (hcz - hit_z) * snz);
                            if (pen < F_MIN_PEN) pen = F_MIN_PEN;
                            cnx = snx; cny = sny; cnz = snz;
                            is_swept = true;
                        }
                    }

                    if (pen <= F0) {
                        pen = point_world_penetration(hcx, hcy, hcz, cnx, cny, cnz);
                    }

                    if (pen > F0) {
                        float nbx = r00 * cnx + r10 * cny + r20 * cnz;
                        float nby = r01 * cnx + r11 * cny + r21 * cnz;
                        float nbz = r02 * cnx + r12 * cny + r22 * cnz;
                        c_any = F1;
                        if (nbz < -F_COL_THRESH) c_front = F1;
                        if (nbz > F_COL_THRESH) c_back = F1;
                        if (nbx < -F_COL_THRESH) c_left = F1;
                        if (nbx > F_COL_THRESH) c_right = F1;
                        if (nby < -F_COL_THRESH) c_top = F1;
                        if (nby > F_COL_THRESH) c_bot = F1;

                        wwx = r00 * wbx + r01 * wby + r02 * wbz;
                        wwy = r10 * wbx + r11 * wby + r12 * wbz;
                        wwz = r20 * wbx + r21 * wby + r22 * wbz;
                        float vpx = vx + (wwy * rhz - wwz * rhy);
                        float vpy = vy + (wwz * rhx - wwx * rhz);
                        float vpz = vz + (wwx * rhy - wwy * rhx);
                        float vn = vpx * cnx + vpy * cny + vpz * cnz;

                        if (vn < F0) {
                            float rn_x = hby * nbz - hbz * nby;
                            float rn_y = hbz * nbx - hbx * nbz;
                            float rn_z = hbx * nby - hby * nbx;
                            float denom = INV_MASS + rn_x * rn_x * INV_IX + rn_y * rn_y * INV_IY + rn_z * rn_z * INV_IZ;
                            float e = (vn < F_REST_VN) ? HULL_REST : F0;
                            float jn = -(F1 + e) * vn / (denom + EPS);
                            if (jn < F0) jn = F0;

                            vx += jn * cnx * INV_MASS;
                            vy += jn * cny * INV_MASS;
                            vz += jn * cnz * INV_MASS;
                            wbx += jn * rn_x * INV_IX;
                            wby += jn * rn_y * INV_IY;
                            wbz += jn * rn_z * INV_IZ;

                            float vtx = vpx - vn * cnx;
                            float vty = vpy - vn * cny;
                            float vtz = vpz - vn * cnz;
                            float vt_len = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                            if (vt_len > F_VT_EPS) {
                                float inv_vt = F1 / vt_len;
                                float tx_w = vtx * inv_vt, ty_w = vty * inv_vt, tz_w = vtz * inv_vt;
                                float tbx = r00 * tx_w + r10 * ty_w + r20 * tz_w;
                                float tby = r01 * tx_w + r11 * ty_w + r21 * tz_w;
                                float tbz = r02 * tx_w + r12 * ty_w + r22 * tz_w;
                                float rt_x = hby * tbz - hbz * tby;
                                float rt_y = hbz * tbx - hbx * tbz;
                                float rt_z = hbx * tby - hby * tbx;
                                float denom_t = INV_MASS + rt_x * rt_x * INV_IX + rt_y * rt_y * INV_IY + rt_z * rt_z * INV_IZ;
                                float jt = clamp_f32(-vt_len / (denom_t + EPS), -HULL_MU * jn, HULL_MU * jn);
                                vx += jt * tx_w * INV_MASS;
                                vy += jt * ty_w * INV_MASS;
                                vz += jt * tz_w * INV_MASS;
                                wbx += jt * rt_x * INV_IX;
                                wby += jt * rt_y * INV_IY;
                                wbz += jt * rt_z * INV_IZ;
                            }
                        }

                        if (is_swept) {
                            float need = pen + F_SWEEP_PAD;
                            float already = sweep_x * cnx + sweep_y * cny + sweep_z * cnz;
                            if (need > already) {
                                float diff = need - already;
                                sweep_x += diff * cnx;
                                sweep_y += diff * cny;
                                sweep_z += diff * cnz;
                            }
                        } else if (pen > HULL_SLOP) {
                            ++n_static_hits;
                            float pc = (pen - HULL_SLOP) * HULL_POS_CORR;
                            corr_x += cnx * pc;
                            corr_y += cny * pc;
                            corr_z += cnz * pc;
                        }
                    }
                }

                px += sweep_x; py += sweep_y; pz += sweep_z;
                if (n_static_hits > 0) {
                    float inv_hits = F1 / static_cast<float>(n_static_hits);
                    px += corr_x * inv_hits;
                    py += corr_y * inv_hits;
                    pz += corr_z * inv_hits;
                }

                // Exact solid Car-OBB vs World-Box SAT
                for (int m = 0; m < nb; ++m) {
                    float ocx = px + r01 * F_OBB_CY;
                    float ocy = py + r11 * F_OBB_CY;
                    float ocz = pz + r21 * F_OBB_CY;
                    float dx_b = ocx - bc[m * 3 + 0];
                    float dy_b = ocy - bc[m * 3 + 1];
                    float dz_b = ocz - bc[m * 3 + 2];
                    float r_b = F_CAR_R + bh[m * 3 + 0] + bh[m * 3 + 1] + bh[m * 3 + 2];
                    if (dx_b * dx_b + dy_b * dy_b + dz_b * dz_b > r_b * r_b) continue;

                    float snx, sny, snz;
                    float spen = car_obb_vs_box_sat(
                        ocx, ocy, ocz,
                        r00, r01, r02, r10, r11, r12, r20, r21, r22,
                        bc[m * 3 + 0], bc[m * 3 + 1], bc[m * 3 + 2],
                        bh[m * 3 + 0], bh[m * 3 + 1], bh[m * 3 + 2],
                        br + m * 9, snx, sny, snz);
                    if (spen > HULL_SLOP) {
                        float push = spen - HULL_SLOP + F_SAT_PAD;
                        px += snx * push; py += sny * push; pz += snz * push;
                        float snbx = r00 * snx + r10 * sny + r20 * snz;
                        float snby = r01 * snx + r11 * sny + r21 * snz;
                        float snbz = r02 * snx + r12 * sny + r22 * snz;
                        c_any = F1;
                        if (snbz < -F_COL_THRESH) c_front = F1;
                        if (snbz > F_COL_THRESH) c_back = F1;
                        if (snbx < -F_COL_THRESH) c_left = F1;
                        if (snbx > F_COL_THRESH) c_right = F1;
                        if (snby < -F_COL_THRESH) c_top = F1;
                        if (snby > F_COL_THRESH) c_bot = F1;

                        float svn = vx * snx + vy * sny + vz * snz;
                        if (svn < F0) {
                            float e_s = (svn < F_REST_VN) ? HULL_REST : F0;
                            vx -= (F1 + e_s) * svn * snx;
                            vy -= (F1 + e_s) * svn * sny;
                            vz -= (F1 + e_s) * svn * snz;
                        }
                    }
                }
            }
        }  // substeps

        int32_t sc = g_sim.step_count[i] + 1;
        g_sim.step_count[i] = sc;

        float dgx = g_sim.car_goals[i * 3 + 0] - px;
        float dgy = g_sim.car_goals[i * 3 + 1] - py;
        float dgz = g_sim.car_goals[i * 3 + 2] - pz;
        float dist_sq = dgx * dgx + dgy * dgy + dgz * dgz;

        bool is_bad = !std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                      !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
                      !std::isfinite(qw) || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz);
        bool fell = py < FALL_Y;
        bool reached = dist_sq <= g_sim.goal_r2;
        bool term = is_bad || fell || reached;
        bool trunc = (!term) && (sc >= MAX_EPISODE_STEPS);
        bool is_done = term || trunc;

        if (is_done && AUTO_RESET) {
            uint32_t s0 = g_sim.rng_state[i * 4 + 0];
            uint32_t s1 = g_sim.rng_state[i * 4 + 1];
            uint32_t s2 = g_sim.rng_state[i * 4 + 2];
            uint32_t s3 = g_sim.rng_state[i * 4 + 3];
            float u0 = rng_uniform(s0, s1, s2, s3);
            float u1 = rng_uniform(s0, s1, s2, s3);
            float u2 = rng_uniform(s0, s1, s2, s3);
            g_sim.rng_state[i * 4 + 0] = s0;
            g_sim.rng_state[i * 4 + 1] = s1;
            g_sim.rng_state[i * 4 + 2] = s2;
            g_sim.rng_state[i * 4 + 3] = s3;

            px = g_sim.spawn_x + (u0 * F2 - F1) * g_sim.spawn_pos_noise;
            py = g_sim.spawn_y;
            pz = g_sim.spawn_z + (u1 * F2 - F1) * g_sim.spawn_pos_noise;
            float yaw = (u2 * F2 - F1) * g_sim.spawn_yaw_noise;
            qw = std::cos(F05 * yaw); qx = F0; qy = std::sin(F05 * yaw); qz = F0;
            vx = vy = vz = F0;
            wbx = wby = wbz = F0;
            for (int w = 0; w < 4; ++w) { ws[w] = F0; wc[w] = F0; wcomp[w] = F0; }
            suc_s = F0; suc_nx = F0; suc_ny = F1; suc_nz = F0;
            c_front = c_back = c_left = c_right = c_top = c_bot = c_any = F0;
            g_sim.step_count[i] = 0;
            for (int a = 0; a < ACT_DIM; ++a) pa[a] = F0;
            quat_to_mat(qw, qx, qy, qz, r00, r01, r02, r10, r11, r12, r20, r21, r22);
            nn_reset_hidden_car(i);
        }

        g_sim.pos[i * 3 + 0] = px; g_sim.pos[i * 3 + 1] = py; g_sim.pos[i * 3 + 2] = pz;
        g_sim.quat[i * 4 + 0] = qw; g_sim.quat[i * 4 + 1] = qx; g_sim.quat[i * 4 + 2] = qy; g_sim.quat[i * 4 + 3] = qz;
        g_sim.vel[i * 3 + 0] = vx; g_sim.vel[i * 3 + 1] = vy; g_sim.vel[i * 3 + 2] = vz;
        g_sim.angvel[i * 3 + 0] = wbx; g_sim.angvel[i * 3 + 1] = wby; g_sim.angvel[i * 3 + 2] = wbz;
        for (int w = 0; w < 4; ++w) {
            g_sim.wheel_comp[i * 4 + w] = wcomp[w];
            g_sim.wheel_contact[i * 4 + w] = wc[w];
            g_sim.wheel_spin[i * 4 + w] = ws[w];
        }
        g_sim.suction_strength[i] = suc_s;
        g_sim.suction_normal[i * 3 + 0] = suc_nx;
        g_sim.suction_normal[i * 3 + 1] = suc_ny;
        g_sim.suction_normal[i * 3 + 2] = suc_nz;
        g_sim.hull_collision[i * 7 + 0] = c_front;
        g_sim.hull_collision[i * 7 + 1] = c_back;
        g_sim.hull_collision[i * 7 + 2] = c_left;
        g_sim.hull_collision[i * 7 + 3] = c_right;
        g_sim.hull_collision[i * 7 + 4] = c_top;
        g_sim.hull_collision[i * 7 + 5] = c_bot;
        g_sim.hull_collision[i * 7 + 6] = c_any;

        write_obs_for_car(i, px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                          vx, vy, vz, wbx, wby, wbz, wc[0], wc[1], wc[2], wc[3], suc_s,
                          c_front, c_back, c_left, c_right, c_top, c_bot, c_any);
    }

    compute_all_lidars();
}

WASM_EXPORT void sim_step_ai() {
    if (g_sim.num_cars <= 0) return;
    if (nn_is_loaded()) {
        nn_act_batch(g_sim.actions.data());
    }
    sim_step(nullptr);
}

WASM_EXPORT int sim_get_num_cars() { return g_sim.num_cars; }
WASM_EXPORT const float* sim_get_pos() { return g_sim.pos.data(); }
WASM_EXPORT const float* sim_get_quat() { return g_sim.quat.data(); }
WASM_EXPORT const float* sim_get_vel() { return g_sim.vel.data(); }
WASM_EXPORT const float* sim_get_angvel() { return g_sim.angvel.data(); }
WASM_EXPORT const float* sim_get_wheel_spin() { return g_sim.wheel_spin.data(); }
WASM_EXPORT const float* sim_get_wheel_steer() { return g_sim.wheel_steer.data(); }
WASM_EXPORT const float* sim_get_wheel_contact() { return g_sim.wheel_contact.data(); }
WASM_EXPORT const float* sim_get_thruster_level() { return g_sim.thruster_level.data(); }
WASM_EXPORT const float* sim_get_suction_strength() { return g_sim.suction_strength.data(); }
WASM_EXPORT const float* sim_get_suction_normal() { return g_sim.suction_normal.data(); }
WASM_EXPORT const float* sim_get_hull_collision() { return g_sim.hull_collision.data(); }
WASM_EXPORT const float* sim_get_obs() { return g_sim.obs.data(); }
WASM_EXPORT const float* sim_get_lidar() { return g_sim.lidar.data(); }
WASM_EXPORT const float* sim_get_peri_lidar() { return g_sim.peri_lidar.data(); }
WASM_EXPORT float* sim_get_actions() { return g_sim.actions.data(); }
WASM_EXPORT const float* sim_get_goal() { return g_sim.car_goals.data(); }

}  // extern "C"
