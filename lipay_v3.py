# =============================================================================
# Block 1: Imports, Constants & Froude Scaling
# =============================================================================
"""
Vectorized 2D Cellular-Automata (CA) flood model - Lipay National High School
Local-inertial (Bates et al. 2010) flux engine on a 60 x 100 campus grid.

Pipeline
  Phase 1  Grid & hydrology : load_lipay_campus(), rational_peak()
  Phase 2  CA engine        : simulate()  (flux memory + 4-way minimum + CFL dt)
  Phase 3  Calibration      : load_bench_csv(), calibrate_manning() (NSE >= 0.75)
  Phase 4  Scenarios        : A baseline / B levees / C retention basins + maps

Needs: numpy, pandas, scipy, matplotlib (all preinstalled in Google Colab).
Values marked  >>> DEMO <<<  are placeholders to replace with surveyed data.
"""

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy import ndimage as ndi

# ----------------------------------------------------------------------------
# Physical constants and unit conversions
# ----------------------------------------------------------------------------
G = 9.81                          # gravity (m/s2)
BIG = 1e9                         # padding value -> closed (wall) grid edges
OUT_DIR = "flood_outputs"
FT2_TO_M2 = 0.09290304            # 1 ft2 in m2
IN2_TO_M2 = 0.0254 ** 2           # 1 in2 in m2
MM_HR_TO_M_S = 1.0 / 1000.0 / 3600.0

# ----------------------------------------------------------------------------
# Froude similarity for the 1:95 physical rig (Fr_model = Fr_prototype)
# Values are used exactly as specified for the research project.
# ----------------------------------------------------------------------------
LAMBDA_L = 95.0                   # length / depth ratio
LAMBDA_T = 9.747                  # time and velocity ratio   (~ sqrt(95))
LAMBDA_Q = 87970.16               # discharge ratio           (~ 95**2.5)
LAMBDA_V = LAMBDA_T               # velocity ratio
LAMBDA_VOL = LAMBDA_L ** 3        # volume ratio
LAMBDA_N = LAMBDA_L ** (1.0 / 6)  # Manning-n ratio (n_prototype / n_model)


def check_froude_constants(verbose=True, tol=1e-3):
    """Compare the hard-coded ratios with the exact Froude values (sqrt(95), 95**2.5)."""
    dev_t = LAMBDA_T / LAMBDA_L ** 0.5 - 1.0
    dev_q = LAMBDA_Q / LAMBDA_L ** 2.5 - 1.0
    if verbose:
        print(f"   Froude ratios: lambda_T={LAMBDA_T} ({dev_t*100:+.4f}% vs sqrt(95)), "
              f"lambda_Q={LAMBDA_Q} ({dev_q*100:+.4f}% vs 95^2.5)")
    assert abs(dev_t) < tol and abs(dev_q) < tol, "Froude constants drifted from 1:95 similarity"
    return dev_t, dev_q


def scale_bench_to_prototype(t_model, h_model, q_model=None):
    """Bench (1:95) -> prototype.  time x lambda_T, depth x lambda_L, discharge x lambda_Q."""
    t = np.asarray(t_model, float) * LAMBDA_T
    h = np.asarray(h_model, float) * LAMBDA_L
    if q_model is None:
        return t, h
    return t, h, np.asarray(q_model, float) * LAMBDA_Q


def scale_prototype_to_bench(t_proto, h_proto, q_proto=None):
    """Prototype -> bench (inverse of scale_bench_to_prototype)."""
    t = np.asarray(t_proto, float) / LAMBDA_T
    h = np.asarray(h_proto, float) / LAMBDA_L
    if q_proto is None:
        return t, h
    return t, h, np.asarray(q_proto, float) / LAMBDA_Q


# ----------------------------------------------------------------------------
# Table 1: surface areas (real site, ft2) and the rig's model-scale areas (in2)
# ----------------------------------------------------------------------------
LANDUSE_AREAS_FT2 = {"roof": 33500.0, "cemented": 13646.865, "soil": 27293.731}
LANDUSE_MODEL_IN2 = {"roof": 535.0, "cemented": 217.745, "soil": 435.490}
A_TOTAL_FT2 = sum(LANDUSE_AREAS_FT2.values())          # 74,440.596 ft2
A_TOTAL_M2 = A_TOTAL_FT2 * FT2_TO_M2                    # ~ 6,915.8 m2
LANDUSE_AREAS_M2 = {k: v * FT2_TO_M2 for k, v in LANDUSE_AREAS_FT2.items()}

# ----------------------------------------------------------------------------
# Campus grid, elevations and structural parameters
# ----------------------------------------------------------------------------
NY, NX = 60, 100                  # rows (north -> south), columns (west -> east)
Z_INTERIOR = 5.0                  # baseline interior elevation (m)
Z_ROAD = 4.2                      # exterior Barangay road (west), receiving datum (m)
INTERIOR_SLOPE_W = 0.0            # m/m drop toward the west; 0 = flat baseline
BUILDING_H = 3.0                  # solid-obstacle height of buildings (m)
OUTSIDE_H = 50.0                  # wall height for cells outside the campus polygon (m)

LEDGE_RAISE = 0.25                # Canteen (Building 2) barrier ledge, +0.25 m (specified)
APRON_RAISE = 0.05                # >>> DEMO <<< raised concrete apron around every building (m)
APRON_CELLS = 1                   # apron width in cells
PAD_RAISE = 0.15                  # >>> DEMO <<< elevated concrete pads (red squares) (m)
CANTEEN_DROP = 0.10               # >>> DEMO <<< canteen floor lower than the area beyond the ledge (m)
CANAL_DEPTH_GATE = 0.30           # >>> DEMO <<< canal depth below ground at the gate end (m)
CANAL_DEPTH_MIN = 0.05            # >>> DEMO <<< minimum canal depth at the upstream end (m)
CANAL_SLOPE = 0.002               # >>> DEMO <<< canal invert slope falling toward the gate (m/m)
PERIM_WALL_H = 0.50               # >>> DEMO <<< perimeter wall/fence crest above ground (m)
CW_WEIR = 1.70                    # broad-crested weir coefficient, Q = CW * b * H^1.5 (SI)

# ----------------------------------------------------------------------------
# Land-use class codes used in the 60 x 100 CSV
# ----------------------------------------------------------------------------
SOIL, BUILDING, CONCRETE, COURT, CANAL, PAD, LEDGE = 0, 1, 2, 3, 4, 5, 6
GATE1, GATE2, GATEN, OUTSIDE, CANTEEN, APRON = 7, 8, 9, 10, 11, 12

LU_NAMES = {SOIL: "soil", BUILDING: "building", CONCRETE: "concrete", COURT: "covered court",
            CANAL: "canal", PAD: "raised pad", LEDGE: "canteen ledge", GATE1: "gate 1 (west)",
            GATE2: "gate 2 (west)", GATEN: "gate N (north)", OUTSIDE: "outside",
            CANTEEN: "canteen floor", APRON: "apron"}

# Table-1 group of every class (outside the campus has none)
LU_GROUP = {SOIL: "soil", BUILDING: "roof", CONCRETE: "cemented", COURT: "cemented",
            CANAL: "cemented", PAD: "cemented", LEDGE: "cemented", GATE1: "cemented",
            GATE2: "cemented", GATEN: "cemented", CANTEEN: "cemented", APRON: "cemented"}

# Manning's n per land use  >>> DEMO <<< (calibration rescales these)
MANNING_N = {SOIL: 0.035, BUILDING: 0.015, CONCRETE: 0.014, COURT: 0.013, CANAL: 0.015,
             PAD: 0.014, LEDGE: 0.014, GATE1: 0.014, GATE2: 0.014, GATEN: 0.014,
             OUTSIDE: 0.015, CANTEEN: 0.014, APRON: 0.014}

# Runoff coefficients.  Rational Method (design) vs rain-on-grid (CA):
# roofs/concrete lose a fixed fraction before reaching the grid; soil receives full rain
# because Horton infiltration inside simulate() produces its losses.   >>> DEMO <<<
C_RATIONAL = {"roof": 0.95, "cemented": 0.90, "soil": 0.35}
C_CA = {"roof": 0.95, "cemented": 0.90, "soil": 1.00}

# Horton infiltration for soil cells  f(t) = fc + (f0 - fc) * exp(-k t)   >>> DEMO <<<
HORTON_SOIL = {"f0_mm_hr": 75.0, "fc_mm_hr": 12.0, "k_per_hr": 4.0}


# ----------------------------------------------------------------------------
# Numerical parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    dx: float = 1.0735           # cell size x (m)  - overwritten by load_lipay_campus()
    dy: float = 1.0735           # cell size y (m)
    n_manning: float = 0.03      # fallback scalar n (used only if no 2D n-map is passed)
    alpha: float = 0.4           # CFL safety factor (must be <= 0.5)
    theta: float = 0.9           # flux-smoothing weight of the local-inertial update
    dt_max: float = 2.0          # upper cap on dt (s)
    dt_min: float = 1e-3         # lower cap on dt (s)
    t_end: float = 3600.0        # simulated duration (s)
    h_wet: float = 0.002         # depth below which a cell/face is "dry" (m)
    h_vel_min: float = 0.02      # velocities only computed where depth > this (m)
    record_dt: float = 10.0      # gauge / outlet sampling interval (s)
    max_steps: int = 500_000     # hard termination limit (Colab safety)
    cw_weir: float = CW_WEIR     # broad-crested weir coefficient


# ----------------------------------------------------------------------------
# Grid helpers shared by all blocks
# ----------------------------------------------------------------------------
# direction -> (di, dj); row index grows southward, column index grows eastward
DIRS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def shift(A, di, dj, fill):
    """B[i, j] = A[i+di, j+dj]; positions outside the grid take `fill`."""
    ny, nx = A.shape
    P = np.pad(A, 1, constant_values=fill)
    return P[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]


def dilate(mask, k=1):
    """Vectorized 8-neighbour binary dilation by k cells."""
    out = mask.copy()
    for _ in range(k):
        out = out | np.logical_or.reduce([shift(out, di, dj, False)
                                          for di in (-1, 0, 1) for dj in (-1, 0, 1)
                                          if (di, dj) != (0, 0)])
    return out
# =============================================================================
# Block 2: Phase 1 (Hydrology & Lipay Campus CSV Loader)
# =============================================================================

# ----------------------------------------------------------------------------
# Hydrology: Rational Method with the exact Table 1 areas, design storm
# ----------------------------------------------------------------------------
def rational_peak(I_mm_per_hr, C=None, areas_ft2=None, detail=False):
    """
    Composite Rational Method  Qpeak = sum_i( C_i * I * A_i )  over roofs, cemented, soil.
    Default areas = Table 1 real-site areas (ft2): 33,500 / 13,646.865 / 27,293.731
    (total 74,440.596 ft2).  Returns Qpeak in m3/s  (or (Qpeak, info) if detail=True).
    """
    C = C_RATIONAL if C is None else C
    areas_ft2 = LANDUSE_AREAS_FT2 if areas_ft2 is None else areas_ft2
    I = I_mm_per_hr * MM_HR_TO_M_S                                    # m/s
    A = {k: v * FT2_TO_M2 for k, v in areas_ft2.items()}              # m2
    q_by = {k: C[k] * I * A[k] for k in A}
    q = float(sum(q_by.values()))
    if not detail:
        return q
    a_tot = float(sum(A.values()))
    return q, {"area_m2": a_tot, "area_ft2": float(sum(areas_ft2.values())),
               "C_composite": q / (I * a_tot) if I > 0 else np.nan, "q_by_class": q_by}


@dataclass
class Storm:
    """Triangular design storm: intensity rises to I_peak at tp, falls to 0 at tr.  >>> DEMO <<<"""
    I_peak_mm_hr: float = 120.0
    tp: float = 600.0            # time to peak (s)
    tr: float = 2400.0           # end of rainfall / recession (s)


def triangular_hydrograph(q_peak, tp, tr):
    """Return Q(t): rises linearly to q_peak at tp, recedes linearly to 0 at tr."""
    def q(t):
        return float(np.interp(t, [0.0, tp, tr], [0.0, q_peak, 0.0], left=0.0, right=0.0))
    return q


def triangular_hyetograph(storm):
    """Return i(t) in m/s for rain-on-grid (same triangular shape as the design hydrograph)."""
    i_pk = storm.I_peak_mm_hr * MM_HR_TO_M_S

    def i(t):
        return float(np.interp(t, [0.0, storm.tp, storm.tr], [0.0, i_pk, 0.0], left=0.0, right=0.0))
    return i


# ----------------------------------------------------------------------------
# Site-plan digitization (ONE-TIME helper that writes a starter CSV)
# Coordinates are pixels of the campus site plan; x -> east, y -> south.
# Check the result against the plan (plot_campus) and edit the CSV by hand.
# ----------------------------------------------------------------------------
PLAN_BBOX = (30.0, 5.0, 2095.0, 1110.0)                  # plan pixels mapped to 100 x 60 cells
PLAN_POLY = [(75, 5), (1985, 5), (2095, 500), (2095, 1110), (30, 1110)]   # campus boundary

PLAN_FEATURES = [      # (class, x0, y0, x1, y1) - painted in order, later entries override
    (COURT, 320, 195, 975, 625), (COURT, 320, 625, 620, 728), (COURT, 130, 672, 320, 728),
    (CONCRETE, 62, 740, 420, 865),                        # covered walk (roofed, passable)
    (CANTEEN, 695, 168, 1132, 190),                       # canteen floor (naturally lower)
    (LEDGE, 695, 190, 1132, 207),                         # canteen barrier ledge (red line)
    (PAD, 813, 978, 871, 1090),                           # red square east of Bldg 12
    (PAD, 1132, 168, 1198, 234),                          # red square at canteen SE corner
    (PAD, 1381, 876, 1458, 936),                          # red square near Storage / Bldg 9
    (CANAL, 30, 872, 1103, 890),                          # canal A: south face of Bldg 11 -> Gate 1
    (CANAL, 30, 724, 564, 741),                           # canal B: north of covered walk -> Gate 2
    (CANAL, 630, 940, 793, 957),                          # canal D: north face of Bldg 12
    (CANAL, 632, 880, 652, 957),                          # canal E: vertical link D -> A
]
PLAN_BUILDINGS = [
    (95, 20, 685, 193), (695, 42, 743, 182), (773, 27, 1132, 168), (1150, 30, 1300, 92),
    (1160, 98, 1303, 140), (1417, 63, 1570, 690), (1677, 62, 1777, 117), (1675, 135, 1815, 212),
    (1673, 235, 1827, 862), (1890, 392, 2045, 862), (1208, 265, 1362, 953), (985, 315, 1137, 532),
    (983, 265, 1137, 307), (105, 258, 313, 672), (645, 635, 877, 738), (420, 738, 1103, 865),
    (1430, 752, 1570, 865), (907, 903, 1120, 1035), (1430, 948, 1847, 1068), (603, 978, 813, 1090),
    (471, 922, 569, 957), (160, 922, 290, 1008), (290, 922, 450, 1052), (478, 1040, 517, 1074),
]
GATE1_ROWS, GATE2_ROWS, GATEN_COLS = range(41, 48), range(37, 40), range(64, 68)


def build_starter_landuse():
    """Rasterize the plan features onto the 60 x 100 grid -> integer class array."""
    x0, y0, x1, y1 = PLAN_BBOX
    xc = x0 + (np.arange(NX) + 0.5) * (x1 - x0) / NX
    yc = y0 + (np.arange(NY) + 0.5) * (y1 - y0) / NY
    X, Y = np.meshgrid(xc, yc)
    L = np.full((NY, NX), SOIL, int)
    for code, a, b, c, d in PLAN_FEATURES + [(BUILDING,) + r for r in PLAN_BUILDINGS]:
        L[(X >= a) & (X < c) & (Y >= b) & (Y < d)] = code
    inside = Path(PLAN_POLY).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(NY, NX)
    for rows, code in ((GATE1_ROWS, GATE1), (GATE2_ROWS, GATE2)):      # west gates: boundary cells
        for r in rows:
            L[r, int(np.argmax(inside[r]))] = code
    for c in GATEN_COLS:                                                # north gate: top row
        L[0, c] = GATEN
    L[~inside] = OUTSIDE
    return L


def export_starter_csv(path="lipay_landuse_60x100.csv"):
    """Write the starter class map; open it in Excel/Sheets, correct cells, save as CSV."""
    L = build_starter_landuse()
    np.savetxt(path, L, fmt="%d", delimiter=",")
    print(f"   starter land-use CSV written: {path}  ({L.shape[0]} x {L.shape[1]} cells)")
    return path


def load_landuse_csv(path):
    """Read and validate the 60 x 100 land-use class array (integer codes 0-12)."""
    df = pd.read_csv(path, header=None).dropna(axis=1, how="all").dropna(axis=0, how="all")
    L = df.to_numpy(float)
    if L.shape != (NY, NX):
        raise ValueError(f"{path}: expected a {NY} x {NX} array, got {L.shape}")
    Li = np.rint(L).astype(int)
    if not np.allclose(L, Li):
        raise ValueError(f"{path}: land-use codes must be integers")
    bad = ~np.isin(Li, list(LU_NAMES))
    if bad.any():
        raise ValueError(f"{path}: unknown class codes {np.unique(Li[bad]).tolist()}")
    return Li


# ----------------------------------------------------------------------------
# Phase 1: the campus loader
# ----------------------------------------------------------------------------
@dataclass
class Campus:
    landuse: np.ndarray          # class codes (ny, nx)
    z: np.ndarray                # bed elevation (m)
    n_map: np.ndarray            # 2D Manning's n
    domain: np.ndarray           # True inside the campus polygon
    masks: dict                  # boolean masks by feature name
    rain_w: np.ndarray           # per-cell rain multiplier (class C x Table-1 area scaling)
    f0: np.ndarray               # Horton initial capacity (m/s)
    fc: np.ndarray               # Horton final capacity (m/s)
    kh: np.ndarray               # Horton decay constant (1/s)
    crest: dict                  # perimeter weir crest per face 'N','S','E','W' (inf = no weir)
    gate_dir: dict               # gate name -> outward face
    gauge: tuple                 # default calibration gauge (row, col)
    dx: float
    dy: float
    z_road: float
    info: dict = field(default_factory=dict)


def path_distance(network, sources):
    """Vectorized BFS: 4-neighbour steps from `sources` travelling only through `network` cells."""
    dist = np.full(network.shape, np.inf)
    dist[sources & network] = 0.0
    for _ in range(network.size):
        nb = np.minimum.reduce([shift(dist, di, dj, np.inf) for di, dj in DIRS.values()]) + 1.0
        new = np.where(network & (nb < dist), nb, dist)
        if np.array_equal(new, dist):
            break
        dist = new
    return dist


def load_lipay_campus(csv_path, slope_w=INTERIOR_SLOPE_W, gauge=(22, 30)):
    """
    Build every spatial layer of the campus from the 60 x 100 land-use CSV.
      - baseline interior 5.0 m, optional westward slope; exterior road 4.2 m (receiving datum)
      - canals carved with an invert that falls toward the gates (BFS path distance)
      - raised apron lip (+APRON_RAISE) around every building, pads, canteen ledge (+0.25 m)
        and lower canteen floor, covered court (smooth concrete)
      - 2D Manning n, Horton arrays, Table-1-consistent rain weights, roof-to-apron routing
      - broad-crested weir crest on every perimeter face; Gates 1, 2 (west) and N fully open
    """
    L = load_landuse_csv(csv_path)
    ny, nx = L.shape
    domain = L != OUTSIDE
    dx = dy = float(np.sqrt(A_TOTAL_M2 / domain.sum()))        # cell size honours Table 1 total area
    cell_area = dx * dy
    is_ = lambda code: L == code

    bldg, canal, pad, ledge = is_(BUILDING), is_(CANAL), is_(PAD), is_(LEDGE)
    canteen, court, concrete, soil = is_(CANTEEN), is_(COURT), is_(CONCRETE), is_(SOIL)
    gate1, gate2, gateN = is_(GATE1), is_(GATE2), is_(GATEN)
    gate_any = gate1 | gate2 | gateN

    # --- raised concrete aprons: 1-cell ring around every building ---------------------------
    # An apron is a narrow curb (sub-cell), so it only raises the bed: each cell keeps its land
    # use (infiltration, n, Table-1 area budget) and the 1-cell ring is a hydraulic lip.
    ring = dilate(bldg, APRON_CELLS) & domain & ~bldg
    apron = (ring & ~(canal | gate_any | pad | ledge | canteen)) | is_(APRON)
    lu = np.where(is_(APRON), CONCRETE, L)                     # manual APRON code = plain concrete

    # --- bed elevation ----------------------------------------------------------------------
    col = np.arange(nx)[None, :] * np.ones((ny, 1))
    ground = Z_INTERIOR + slope_w * col * dx                   # baseline interior (flat if slope_w=0)
    z = ground.copy()
    z[canteen] -= CANTEEN_DROP                                 # canteen naturally lower
    z[ledge] += LEDGE_RAISE                                    # canteen barrier +0.25 m
    z[pad] += PAD_RAISE                                        # elevated concrete pads
    z[apron] += APRON_RAISE                                    # raised aprons

    # canals: invert falls toward the gates; gate cells touching a canal become the throat
    dist = path_distance(canal | gate_any, gate_any)
    depth = np.clip(CANAL_DEPTH_GATE - CANAL_SLOPE * dist * dx, CANAL_DEPTH_MIN, CANAL_DEPTH_GATE)
    z[canal] = (ground - depth)[canal]
    touches_canal = np.logical_or.reduce([shift(canal, di, dj, False) for di, dj in DIRS.values()])
    throat = gate_any & touches_canal
    z[throat] = ground[throat] - CANAL_DEPTH_GATE
    stranded = int((canal & ~np.isfinite(dist)).sum())

    z[bldg] = ground[bldg] + BUILDING_H                        # solid obstacles
    z[~domain] = Z_INTERIOR + OUTSIDE_H                        # closed walls outside the campus

    # --- Manning n (2D) ---------------------------------------------------------------------
    n_map = np.full((ny, nx), MANNING_N[SOIL])
    for code, nval in MANNING_N.items():
        n_map[lu == code] = nval

    # --- Table-1-consistent rain weights (rain-on-grid) --------------------------------------
    group = np.full((ny, nx), "", dtype=object)
    for code, g in LU_GROUP.items():
        group[lu == code] = g
    rain_w = np.zeros((ny, nx))
    n_grp = {g: int((group == g).sum()) for g in ("soil", "cemented")}
    f_scale = {g: LANDUSE_AREAS_M2[g] / (n_grp[g] * cell_area) for g in n_grp}
    for g in ("soil", "cemented"):
        rain_w[group == g] = C_CA[g] * f_scale[g]
    # roofs: runoff is routed to the ring of cells around each building (gutters/downspouts)
    lab, nlab = ndi.label(bldg)
    rings = {}
    for k in range(1, nlab + 1):
        r = dilate(lab == k, 1) & domain & ~bldg
        if r.any():
            rings[k] = r
    n_roof_routed = sum(int((lab == k).sum()) for k in rings)
    f_roof = LANDUSE_AREAS_M2["roof"] / (n_roof_routed * cell_area)
    for k, r in rings.items():
        rain_w[r] += C_CA["roof"] * f_roof * (lab == k).sum() / r.sum()
    rain_w[~domain] = 0.0
    rain_w[bldg] = 0.0

    # --- Horton infiltration (soil only) ----------------------------------------------------
    f0 = np.where(lu == SOIL, HORTON_SOIL["f0_mm_hr"] * MM_HR_TO_M_S, 0.0)
    fc = np.where(lu == SOIL, HORTON_SOIL["fc_mm_hr"] * MM_HR_TO_M_S, 0.0)
    kh = np.where(lu == SOIL, HORTON_SOIL["k_per_hr"] / 3600.0, 0.0)

    # --- perimeter = broad-crested weir; gates fully open at bed level ----------------------
    crest = {}
    for d, (di, dj) in DIRS.items():
        face_out = domain & shift(~domain, di, dj, True)
        crest[d] = np.where(face_out, z + PERIM_WALL_H, np.inf)
    gate_dir = {"gate1": "W", "gate2": "W", "gateN": "N"}
    gmask = {"gate1": gate1, "gate2": gate2, "gateN": gateN}
    warn = []
    for name, d in gate_dir.items():
        m = gmask[name]
        on_edge = m & np.isfinite(crest[d])
        if m.sum() != on_edge.sum():
            warn.append(f"{name}: {int(m.sum() - on_edge.sum())} gate cell(s) not on the {d} perimeter")
        crest[d] = np.where(on_edge, z, crest[d])               # gate crest = bed level

    masks = {"building": bldg, "soil": lu == SOIL, "concrete": concrete, "court": court,
             "canal": canal, "pad": pad, "ledge": ledge, "canteen": canteen, "apron": apron,
             "gate1": gate1, "gate2": gate2, "gateN": gateN, "gates": gate_any,
             "outside": ~domain, "domain": domain}

    # --- report data ------------------------------------------------------------------------
    grid_area = {"roof": int(bldg.sum()) * cell_area, "cemented": n_grp["cemented"] * cell_area,
                 "soil": n_grp["soil"] * cell_area}
    w_area = float(rain_w.sum() * cell_area)                   # sum(w * A) = sum(C_CA * A_table)
    target = sum(C_CA[g] * LANDUSE_AREAS_M2[g] for g in LANDUSE_AREAS_M2)
    info = {"dx": dx, "n_domain": int(domain.sum()), "grid_area_m2": grid_area,
            "area_scale": {"roof": f_roof, **f_scale}, "stranded_canal_cells": stranded,
            "rain_weight_area_m2": w_area, "rain_weight_target_m2": target,
            "roofs_without_ring": nlab - len(rings), "warnings": warn,
            "gate_width_cells": {k: int(v.sum()) for k, v in gmask.items()}}
    assert abs(w_area - target) < 1e-6 * target, "rain weights do not reproduce Table 1 volumes"
    return Campus(lu, z, n_map, domain, masks, rain_w, f0, fc, kh, crest, gate_dir,
                  tuple(gauge), dx, dy, Z_ROAD, info)


def describe_campus(c):
    """Print the digitization check: class areas vs Table 1, canal routing, gates, warnings."""
    i = c.info
    print(f"   grid {c.landuse.shape[0]} x {c.landuse.shape[1]}, dx = {c.dx:.4f} m, "
          f"{i['n_domain']} campus cells ({i['n_domain'] * c.dx * c.dy:.1f} m2)")
    print("   group      grid m2   Table-1 m2   grid/Table   rain-scale")
    for g, a in i["grid_area_m2"].items():
        t = LANDUSE_AREAS_M2[g]
        print(f"   {g:9s} {a:8.1f}   {t:10.1f}   {a / t:9.2f}   {i['area_scale'][g]:9.2f}")
    print(f"   canal cells {int(c.masks['canal'].sum())} (stranded from gates: {i['stranded_canal_cells']}), "
          f"gate widths (cells): {i['gate_width_cells']}")
    print(f"   rain weights reproduce Table 1: {i['rain_weight_area_m2']:.1f} m2 "
          f"(target {i['rain_weight_target_m2']:.1f} m2)")
    for w in i["warnings"]:
        print("   WARNING:", w)
    if i["roofs_without_ring"]:
        print(f"   WARNING: {i['roofs_without_ring']} building(s) have no free neighbour cell")


def hydrology_summary(c, storm):
    """Rational-Method design values and the CA rain input they correspond to."""
    q, d = rational_peak(storm.I_peak_mm_hr, detail=True)
    q_ca = float((c.rain_w * c.dx * c.dy).sum() * storm.I_peak_mm_hr * MM_HR_TO_M_S)
    print(f"   Rational: A = {d['area_m2']:.1f} m2 ({d['area_ft2']:.3f} ft2), C = {d['C_composite']:.3f}, "
          f"I = {storm.I_peak_mm_hr:.0f} mm/h -> Qpeak = {q:.4f} m3/s")
    print(f"   Rain-on-grid input at peak (before Horton losses): {q_ca:.4f} m3/s; "
          f"bench pour rate = {q / LAMBDA_Q * 1e6:.2f} mL/s, Tp = {storm.tp / LAMBDA_T:.1f} s on the rig")
    return q


def plot_campus(c, path=None):
    """Two-panel check: land-use classes and bed elevation (with canals, gates, perimeter)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    ext = [0, c.landuse.shape[1] * c.dx, c.landuse.shape[0] * c.dy, 0]
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.2), constrained_layout=True)
    cmap = plt.get_cmap("tab20", 13)
    im = ax[0].imshow(c.landuse, cmap=cmap, vmin=-0.5, vmax=12.5, extent=ext)
    cb = fig.colorbar(im, ax=ax[0], ticks=range(13), shrink=0.85)
    cb.ax.set_yticklabels([LU_NAMES[k] for k in range(13)], fontsize=7)
    ax[0].set_title("Land-use classes (check against the site plan)")
    zz = np.where(c.domain & ~c.masks["building"], c.z, np.nan)
    im2 = ax[1].imshow(zz, cmap="terrain", extent=ext)
    fig.colorbar(im2, ax=ax[1], label="z (m)", shrink=0.85)
    ax[1].set_title("Bed elevation (buildings masked)")
    for a in ax:
        a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
    fig.savefig(path or f"{OUT_DIR}/campus_setup.png", dpi=150)
    return fig
# =============================================================================
# Block 3: Phase 2 (Vectorized CA Engine - simulate())
# =============================================================================
"""
Local-inertial (Bates et al. 2010, LISFLOOD-FP) CA flood engine.  Every array operation is
vectorized over the whole grid; the only Python loops are the time loop and the 4-direction
loops (N, S, E, W).

Per time step
  1. adaptive dt from the CFL condition            dt = alpha * dx / sqrt(g * h_max)
  2. sources: rain-on-grid (class-weighted) and/or a point inflow
  3. Horton infiltration (vertical operator split, per-cell soil clock tau)
  4. heads H = z + h; per direction the head drop to the neighbour, or over the weir crest
     on the campus perimeter (broad-crested weir, Gates 1, 2 and N are open at bed level)
     (optional east-side storm surge z_surge(t): the sea-side perimeter faces become TWO-WAY weirs, the sea water
      that overtops them enters step 7 as a source and is booked as 'surge_in')
  5. FLUX MEMORY: face discharge q (m2/s) with implicit Manning friction
        q' = [theta*q + (1-theta)*(q_up + q_dn)/2 - g*h_f*dt*dH/dx] / (1 + g*dt*n^2*|q|/h_f^(7/3))
  6. FOUR-WAY MINIMUM per direction (np.minimum.reduce)
        I_d = min( w_d * I_tot , I_flux , I_crit , I_eq )
        w_d * I_tot : weight share (face share of the inertial flux) of the movable water,
                      I_tot = min(h*A, V_level + V_in)  (net-drawdown throttle)
        I_flux      : implicit-friction (Manning) inertial flux, or the weir law Cw*b*H^1.5
        I_crit      : critical-flow (Froude <= 1) limit
        I_eq        : pair-equalization volume pos*A/2 plus the volume the donor receives
  7. mass balance h += (V_in - V_out + V_surge)/A; the limited fluxes become the next flux memory
  8. face-flux velocities, peak vectors, max depth and hazard h*|v|
"""
from dataclasses import replace as _replace

HORTON_RECOVERY = 0.25            # soil-clock recovery rate while dry (fraction of real time)


@dataclass
class Result:
    t: np.ndarray                 # sample times (s), starts at 0
    h_gauge: np.ndarray           # depth series at the primary gauge (m)
    h_gauges: np.ndarray          # depth series at every gauge, shape (n_rec, n_gauges)
    q_gates: dict                 # gate name -> discharge series (m3/s, mean over each interval)
    q_out: np.ndarray             # total perimeter discharge (m3/s)
    storage: np.ndarray           # water stored on the grid (m3)
    h_final: np.ndarray
    h_max: np.ndarray             # max depth field (m)
    v_max: np.ndarray             # max speed field (m/s)
    hazard_max: np.ndarray        # max h*|v| field (m2/s)
    ux_peak: np.ndarray           # velocity components at each cell's moment of peak speed
    uy_peak: np.ndarray           #   x = east, y = south (row index grows southward)
    ux_end: np.ndarray            # velocity components at the end of the run
    uy_end: np.ndarray
    t_peak: float                 # time of max depth at the primary gauge (s)
    volumes: dict                 # rain, inflow, initial, infiltrated, out (incl. pumped), stored, drained, pumped, surge_in (m3)
    mass_error_pct: float
    steps: int
    runtime_s: float
    q_pump: np.ndarray = None     # pumping-station discharge (m3/s, mean over each interval; already INCLUDED in q_out)
    q_surge: np.ndarray = None    # surge inflow over the sea-side perimeter (m3/s, mean over each interval; NOT in q_out)
    surge_level: np.ndarray = None  # sea level z_surge(t) at the sample times (m, DEM datum); nan when no surge is imposed
    cfl_max: float = 0.0          # largest Courant number sqrt(g h_max) dt / min(dx, dy) used by any step (<= alpha)
    h_min_raw: float = 0.0        # most negative depth BEFORE the clip to zero (round-off check, ~ -1e-17)


def fshift(A, di, dj, fill):
    """Same result as shift() without np.pad (~4x faster): B[i, j] = A[i+di, j+dj], edges = fill."""
    ny, nx = A.shape
    i0, i1 = max(0, -di), ny - max(0, di)
    j0, j1 = max(0, -dj), nx - max(0, dj)
    B = np.full_like(A, fill)
    B[i0:i1, j0:j1] = A[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return B


def nbr4(A, fill):
    """Four neighbour views (N, S, E, W) of A from ONE padded copy; edges take `fill`."""
    P = np.full((A.shape[0] + 2, A.shape[1] + 2), fill, dtype=float)
    P[1:-1, 1:-1] = A
    return {"N": P[:-2, 1:-1], "S": P[2:, 1:-1], "E": P[1:-1, 2:], "W": P[1:-1, :-2]}


def inertial_flux(q, q_up, q_dn, dH, hf, nf, dd, dt, theta, h_wet):
    """Bates et al. (2010) face discharge (m2/s) with semi-implicit Manning friction."""
    wet = hf > h_wet
    hs = np.where(wet, hf, 1.0)
    q_mem = theta * q + 0.5 * (1.0 - theta) * (q_up + q_dn)
    den = 1.0 + G * dt * nf ** 2 * np.abs(q) / hs ** (7.0 / 3.0)
    return np.where(wet, (q_mem - G * hs * dt * dH / dd) / den, 0.0)


def simulate(z, p, n_map=None, crest=None, rain_fn=None, rain_w=None, inflow_fn=None,
             inlet_mask=None, infil=None, gauge=(0, 0), gates=None, h0=None, z_tail=None,
             horton_recovery=HORTON_RECOVERY, drain_k=None, pump_q=None, pump_h_off=0.01,
             surge_fn=None, surge_cells=None):
    """
    One CA run.
      z         bed elevation (ny, nx);  n_map  2D Manning n (default p.n_manning)
      crest     {'N','S','E','W': array}  weir crest elevation per perimeter face, inf = wall
      rain_fn   t -> rain intensity (m/s);  rain_w  per-cell rain weight (default 1)
      inflow_fn t -> point inflow (m3/s) spread over inlet_mask cells
      infil     (f0, fc, kh) Horton arrays (m/s, m/s, 1/s);  None = no infiltration
      gauge     (row, col) or a list of them;  gates  {name: (mask, direction)}
      z_tail    water-surface elevation outside the perimeter (weir submergence), None = free
      drain_k   OPTIONAL linear outlet, array of k (1/s): dh/dt = -k h in the flagged cells (None = off)
      pump_q    OPTIONAL pumping station, array (ny, nx) of pump rates (m3/s, 0 = no pump): each step the flagged
                cells lose min(Q*dt, water above pump_h_off); that water leaves the site (booked in 'out' and 'pumped')
      surge_fn  OPTIONAL sea level outside the sea-side perimeter, t -> z_surge (m, same datum as z); None = off.
                On the perimeter faces of `surge_cells` (boolean array) the weir is two-way: water leaves when the cell
                surface is higher than z_surge and overtops INTO the cell when z_surge is higher (Villemonte-submerged by
                the lower side, critical-flow and level-equalization caps); inflow is booked as 'surge_in'.
    """
    assert p.alpha <= 0.5, "CFL safety factor alpha must be <= 0.5"
    assert 0.0 <= p.theta <= 1.0, "theta must be in [0, 1]"
    assert rain_fn is not None or inflow_fn is not None, "no water source: give rain_fn and/or inflow_fn"
    ny, nx = z.shape
    dx, dy = p.dx, p.dy
    area = dx * dy
    width = {"N": dx, "S": dx, "E": dy, "W": dy}          # flow face width
    n_map = np.full_like(z, p.n_manning) if n_map is None else n_map
    rain_w = np.ones_like(z) if rain_w is None else rain_w
    gates = {} if gates is None else gates
    if inflow_fn is not None:
        assert inlet_mask is not None and inlet_mask.any(), "point inflow needs inlet cells"
        n_inlet = int(inlet_mask.sum())
    crest = {d: np.full(z.shape, np.inf) for d in DIRS} if crest is None else crest
    weir = {d: np.isfinite(crest[d]) for d in DIRS}
    crest_f = {d: np.where(weir[d], crest[d], 0.0) for d in DIRS}
    f0, fc, kh = (None, None, None) if infil is None else infil
    soil = np.zeros_like(z, bool) if infil is None else (f0 > 0)
    tau = np.zeros_like(z)                                 # Horton clock (s)
    gauges = [gauge] if isinstance(gauge[0], (int, np.integer)) else list(gauge)

    zn = nbr4(z, BIG)
    npad = np.pad(n_map, 1, mode="edge")
    nfE = 0.5 * (n_map + npad[1:-1, 2:])                   # n on the east face of each cell
    nfS = 0.5 * (n_map + npad[2:, 1:-1])                   # n on the south face of each cell

    h = np.zeros_like(z) if h0 is None else h0.copy()
    qE = np.zeros_like(z)                                  # flux memory, east faces  (+ = east)
    qS = np.zeros_like(z)                                  # flux memory, south faces (+ = south)
    h_max, v_max, haz_max = np.zeros_like(z), np.zeros_like(z), np.zeros_like(z)
    ux_pk, uy_pk = np.zeros_like(z), np.zeros_like(z)
    vol_init = float(h.sum() * area)
    vol_rain = vol_inflow = vol_inf = vol_out = vol_drain = vol_pump = 0.0
    if pump_q is not None:
        pr, pc = np.nonzero(pump_q > 0)                    # pump cells (tiny index arrays: the step cost is negligible)
        pq = pump_q[pr, pc]
    surge_on = surge_fn is not None
    if surge_on:
        assert surge_cells is not None and surge_cells.any(), "surge_fn needs surge_cells (the perimeter cells facing the sea)"
        sface = {d: weir[d] & surge_cells for d in DIRS}   # perimeter faces attacked by the surge
        assert any(f.any() for f in sface.values()), "no perimeter weir face among the surge cells"
        n_sf = sum(f.astype(float) for f in sface.values())
    vol_sg = sg_acc = 0.0
    cfl_max, h_min_raw = 0.0, 0.0
    gate_acc = {k: 0.0 for k in gates}
    out_acc = pump_acc = 0.0
    ts, hg = [0.0], [[float(h[g]) for g in gauges]]
    qg = {k: [0.0] for k in gates}
    qo, sto, qp = [0.0], [vol_init], [0.0]
    qsg, lvl = [0.0], [float(surge_fn(0.0)) if surge_on else np.nan]
    next_rec, t_last = p.record_dt, 0.0
    t, step = 0.0, 0
    t0 = time.time()

    while t < p.t_end:
        if step >= p.max_steps:
            raise RuntimeError("max_steps reached - check parameters (termination guard)")

        # --- 1. adaptive dt from the CFL condition: dt <= alpha*dx / sqrt(g*h_max) ---
        hm = max(float(h.max()), p.h_wet)
        dt = float(np.clip(p.alpha * min(dx, dy) / np.sqrt(G * hm), p.dt_min, p.dt_max))
        dt = min(dt, p.t_end - t)
        cfl_max = max(cfl_max, dt * float(np.sqrt(G * hm)) / min(dx, dy))

        # --- 2. sources ---
        if rain_fn is not None:
            dh = rain_fn(t + 0.5 * dt) * rain_w * dt
            h += dh
            vol_rain += float(dh.sum() * area)
        if inflow_fn is not None:
            q_in = inflow_fn(t + 0.5 * dt)
            h[inlet_mask] += q_in * dt / (n_inlet * area)
            vol_inflow += q_in * dt

        # --- 3. Horton infiltration f = fc + (f0-fc)*exp(-k*tau); tau advances by the
        #        fraction of capacity actually satisfied (= exact Horton when ponded) ---
        if infil is not None:
            cap = (fc + (f0 - fc) * np.exp(-kh * tau)) * dt
            inf = np.minimum(cap, h)
            frac = np.divide(inf, cap, out=np.zeros_like(inf), where=cap > 0)
            tau = np.maximum(tau + soil * np.where(inf > 0, dt * frac, -horton_recovery * dt), 0.0)
            h = h - inf
            vol_inf += float(inf.sum() * area)
        if drain_k is not None:                            # optional outlet: exact exponential, mass booked as 'drained'
            gone = h * (1.0 - np.exp(-drain_k * dt))
            h = h - gone
            vol_drain += float(gone.sum() * area)
        w_pump = 0.0
        if pump_q is not None:                             # optional pumping station: point sinks, water leaves the site
            take = np.minimum(pq * dt, np.maximum(h[pr, pc] - pump_h_off, 0.0) * area)
            h[pr, pc] -= take / area
            w_pump = float(take.sum())
            vol_pump += w_pump
            pump_acc += w_pump

        # --- 4. heads and head drop per direction (to the neighbour, or over the weir crest) ---
        #        (weir outflow is stored in the flux memory too, so the theta filter sees the
        #         same flux on both sides of the last interior face and does not bias it)
        H = z + h
        Hn = nbr4(H, BIG)
        zs = float(surge_fn(t + 0.5 * dt)) if surge_on else None
        head_w = {d: np.where(weir[d], np.maximum(H - crest_f[d], 0.0), 0.0) for d in DIRS}
        pos = {d: np.maximum(np.maximum(H - Hn[d], 0.0), head_w[d]) for d in DIRS}
        tot = sum(pos.values())
        n_low = sum((pos[d] > 0).astype(float) for d in DIRS)       # lower neighbours / weirs
        V_level = tot * area / (1.0 + n_low)      # levels this cell with ALL lower neighbours

        # --- 5. flux memory with implicit Manning friction (east and south faces) ---
        hfE = np.maximum(np.maximum(H, Hn["E"]) - np.maximum(z, zn["E"]), 0.0)
        hfS = np.maximum(np.maximum(H, Hn["S"]) - np.maximum(z, zn["S"]), 0.0)
        qEn = inertial_flux(qE, fshift(qE, 0, -1, 0.0), fshift(qE, 0, 1, 0.0),
                            Hn["E"] - H, hfE, nfE, dx, dt, p.theta, p.h_wet)
        qSn = inertial_flux(qS, fshift(qS, -1, 0, 0.0), fshift(qS, 1, 0, 0.0),
                            Hn["S"] - H, hfS, nfS, dy, dt, p.theta, p.h_wet)
        out = {"E": np.maximum(qEn, 0.0) * dy * dt,                 # donor-side volumes (m3)
               "W": np.maximum(-fshift(qEn, 0, -1, 0.0), 0.0) * dy * dt,
               "S": np.maximum(qSn, 0.0) * dx * dt,
               "N": np.maximum(-fshift(qSn, -1, 0, 0.0), 0.0) * dx * dt}
        hf_d = {"E": hfE, "W": fshift(hfE, 0, -1, 0.0), "S": hfS, "N": fshift(hfS, -1, 0, 0.0)}

        I_flux, I_crit = {}, {}
        for d in DIRS:
            hh = head_w[d]
            sub = 1.0
            tail = z_tail
            if surge_on:                            # sea-side faces: the sea is the tailwater, the road elsewhere
                tail = np.where(sface[d], zs, -BIG if z_tail is None else z_tail)
            if tail is not None:                    # Villemonte submergence by the tailwater (road or sea)
                ratio = np.minimum(np.maximum(tail - crest_f[d], 0.0) / np.where(hh > 0, hh, 1.0), 1.0)
                sub = (1.0 - ratio ** 1.5) ** 0.385
            I_flux[d] = np.where(weir[d], p.cw_weir * width[d] * hh ** 1.5 * sub * dt, out[d])
            h_eff = np.where(weir[d], hh, hf_d[d])
            I_crit[d] = np.sqrt(G * h_eff) * h_eff * width[d] * dt  # critical-flow limit

        # sea-side overtopping INTO the cell (two-way weir): flows only where z_surge > H; Villemonte-submerged by the
        # cell surface, capped by critical flow at the crest and by levelling the cell with the sea
        if surge_on:
            V_sg = {}
            cap_eq = np.maximum(zs - H, 0.0) * area / np.maximum(n_sf, 1.0)
            for d in DIRS:
                hs_s = np.where(sface[d], np.maximum(zs - crest_f[d], 0.0), 0.0)
                r_in = np.minimum(np.maximum(H - crest_f[d], 0.0) / np.where(hs_s > 0, hs_s, 1.0), 1.0)
                q_w = p.cw_weir * width[d] * hs_s ** 1.5 * (1.0 - r_in ** 1.5) ** 0.385 * dt
                q_c = np.sqrt(G * hs_s) * hs_s * width[d] * dt
                V_sg[d] = np.minimum.reduce([q_w, q_c, cap_eq])
            V_sg_tot = sum(V_sg.values())

        # provisional transfers -> inflow credit for the net-drawdown throttle and flux-share weights
        I_prov = {d: np.minimum(I_flux[d], I_crit[d]) for d in DIRS}
        S_prov = sum(I_prov.values())
        inv_p = np.divide(1.0, S_prov, out=np.zeros_like(S_prov), where=S_prov > 1e-30)   # < 1e-30 m3/step is meaningless; 1/S overflows for denormals
        V_in = sum(fshift(np.where(weir[d], 0.0, I_prov[d]), -DIRS[d][0], -DIRS[d][1], 0.0) for d in DIRS)
        I_tot = np.where(h > p.h_wet, np.minimum(h * area, V_level + V_in), 0.0)  # movable water

        # --- 6. four-way minimum constraint per direction ---
        #        weights = each face's share of the inertial flux (head-drop weights would give
        #        zero flux on a face whose surface is momentarily flat, and stall the flow)
        I = {}
        for d in DIRS:
            w = I_prov[d] * inv_p                                        # weight share
            I_eq = np.where(weir[d], 1.0, 0.5) * pos[d] * area + V_in    # equalization + inflow credit
            I[d] = np.minimum.reduce([w * I_tot, I_flux[d], I_crit[d], I_eq])

        # --- 7. mass balance; limited fluxes become the next step's flux memory ---
        V_wr = {d: np.where(weir[d], I[d], 0.0) for d in DIRS}           # leaves over the perimeter
        I_nb = {d: np.where(weir[d], 0.0, I[d]) for d in DIRS}           # moves to a neighbour
        V_out = sum(I.values())
        V_in_fin = sum(fshift(I_nb[d], -DIRS[d][0], -DIRS[d][1], 0.0) for d in DIRS)
        if surge_on:
            V_in_fin = V_in_fin + V_sg_tot
        h = h + (V_in_fin - V_out) / area
        h_mn = float(h.min())
        h_min_raw = min(h_min_raw, h_mn)
        assert h_mn > -1e-8, f"Negative depth {h_mn:.2e} at t={t:.1f}s"        # safety check
        assert np.isfinite(h).all(), "NaN/inf in depth field"
        h = np.maximum(h, 0.0)
        fE = I["E"] - fshift(I["W"], 0, 1, 0.0)
        fS = I["S"] - fshift(I["N"], 1, 0, 0.0)
        if surge_on:                                               # sea inflow enters the signed face fluxes too
            fE = fE - V_sg["E"] + fshift(V_sg["W"], 0, 1, 0.0)
            fS = fS - V_sg["S"] + fshift(V_sg["N"], 1, 0, 0.0)
        qE = fE / (dy * dt)                                        # signed face flux (+ = east)
        qS = fS / (dx * dt)                                        # signed face flux (+ = south)

        w_out = sum(float(V_wr[d].sum()) for d in DIRS)
        vol_out += w_out + w_pump                          # pumped water is boundary discharge too
        out_acc += w_out + w_pump
        if surge_on:
            w_sg = float(V_sg_tot.sum())
            vol_sg += w_sg
            sg_acc += w_sg
        for name, (m, d) in gates.items():
            gate_acc[name] += float(V_wr[d][m].sum())

        # --- 8. velocity vectors from face fluxes (weir outflow is part of the face fluxes) ---
        wet = h > p.h_vel_min
        hs = np.where(wet, h, 1.0)
        ux = np.where(wet, 0.5 * (qE + fshift(qE, 0, -1, 0.0)) / hs, 0.0)
        uy = np.where(wet, 0.5 * (qS + fshift(qS, -1, 0, 0.0)) / hs, 0.0)
        speed = np.hypot(ux, uy)
        faster = speed > v_max
        ux_pk = np.where(faster, ux, ux_pk)
        uy_pk = np.where(faster, uy, uy_pk)
        np.maximum(h_max, h, out=h_max)
        np.maximum(v_max, speed, out=v_max)
        np.maximum(haz_max, h * speed, out=haz_max)

        t += dt
        step += 1
        if t >= next_rec or t >= p.t_end:
            span = t - t_last
            ts.append(t)
            hg.append([float(h[g]) for g in gauges])
            for name in gates:
                qg[name].append(gate_acc[name] / span)
                gate_acc[name] = 0.0
            qo.append(out_acc / span)
            qp.append(pump_acc / span)
            qsg.append(sg_acc / span)
            lvl.append(float(surge_fn(t)) if surge_on else np.nan)
            sto.append(float(h.sum() * area))
            out_acc = pump_acc = sg_acc = 0.0
            t_last = t
            next_rec += p.record_dt

    stored = float(h.sum() * area)
    vol_in = vol_rain + vol_inflow + vol_sg                # the sea inflow is a source like rain
    err = (vol_init + vol_in - vol_out - vol_inf - vol_drain - stored) / max(vol_init + vol_in, 1e-12) * 100.0
    hg = np.array(hg)
    return Result(np.array(ts), hg[:, 0], hg, {k: np.array(v) for k, v in qg.items()},
                  np.array(qo), np.array(sto), h, h_max, v_max, haz_max, ux_pk, uy_pk, ux, uy,
                  float(ts[int(hg[:, 0].argmax())]),
                  {"rain": vol_rain, "inflow": vol_inflow, "initial": vol_init,
                   "infiltrated": vol_inf, "out": vol_out, "stored": stored, "drained": vol_drain, "pumped": vol_pump,
                   "surge_in": vol_sg},
                  err, step, time.time() - t0, np.array(qp), np.array(qsg), np.array(lvl), cfl_max, h_min_raw)


def campus_gates(c):
    """{'gate1': (mask, 'W'), 'gate2': (mask, 'W'), 'gateN': (mask, 'N')} for outflow hydrographs."""
    return {k: (c.masks[k], c.gate_dir[k]) for k in ("gate1", "gate2", "gateN")}


def east_perimeter_cells(c):
    """The sea side: the easternmost domain cell of every row whose east face is the campus perimeter (not a gate)."""
    face = c.domain & np.isfinite(c.crest["E"]) & ~c.masks["gates"]
    last = np.where(face.any(axis=1), face.shape[1] - 1 - np.argmax(face[:, ::-1], axis=1), -1)
    m = np.zeros(c.z.shape, bool)
    rows = np.nonzero(last >= 0)[0]
    m[rows, last[rows]] = True
    return m


def run_campus(c, rain_fn, p, n_scale=1.0, z=None, infil=None, gauge=None, crest=None, rain_w=None, surge_fn=None, **kw):
    """simulate() on a Campus: 2D n-map x n_scale, class-weighted rain-on-grid, Horton soil,
    perimeter weirs with Gates 1, 2 (west) and N open.  Scenario builders pass a modified
    `z` (levees, basins), a raised perimeter `crest` (seawall), a re-weighted `rain_w` and/or `infil` = (f0, fc, kh);
    `pump_q` passes through **kw.  `surge_fn` (t -> sea level, m) switches on the east-side storm surge: the perimeter
    faces of east_perimeter_cells(c) become two-way weirs (see simulate)."""
    p = _replace(p, dx=c.dx, dy=c.dy)
    infil = (c.f0, c.fc, c.kh) if infil is None else infil
    if surge_fn is not None and "surge_cells" not in kw:
        kw["surge_cells"] = east_perimeter_cells(c)
    return simulate(c.z if z is None else z, p, n_map=c.n_map * n_scale, crest=c.crest if crest is None else crest,
                    rain_fn=rain_fn, rain_w=c.rain_w if rain_w is None else rain_w, infil=infil,
                    gauge=c.gauge if gauge is None else gauge, gates=campus_gates(c),
                    z_tail=c.z_road, surge_fn=surge_fn, **kw)
# =============================================================================
# Block 4 (part 1 of 2): Phase 3 - control panel, bench data, calibration
# =============================================================================
import re
from dataclasses import replace as _replace
from scipy.optimize import minimize, minimize_scalar
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# ----------------------------------------------------------------------------
# CONTROL PANEL - every engine placeholder lives here.  Edit a value and re-run.
# ----------------------------------------------------------------------------
ENGINE_OPTS = {
    "theta": 0.9,                  # flux-smoothing weight of the local-inertial update (1 = no filter)
    "alpha": 0.4,                  # CFL safety factor (<= 0.5)
    "h_wet": 0.002,                # wet/dry threshold = depression storage (m); 1e-4 lets films drain
    "h_vel_min": 0.02,             # velocity/hazard are recorded only where depth exceeds this (m)
    "cw_weir": CW_WEIR,            # broad-crested weir coefficient at the perimeter and gates
    "horton_recovery": HORTON_RECOVERY,   # soil-clock recovery rate while dry
    "horton_scale": 1.0,           # common multiplier of Horton f0 and fc of every soil cell
    "horton_f0_scale": 1.0,        # extra multiplier on f0 only (initial capacity)
    "horton_fc_scale": 1.0,        # extra multiplier on fc only (final capacity)
    "horton_k_scale": 1.0,         # multiplier on the Horton decay constant k
    "n_scale": 1.0,                # multiplies the 2D Manning map (this is what calibration fits)
    "canteen_drain_k_per_h": 0.0,  # OPTIONAL outlet of the canteen strip: dh/dt = -k h (1/h, prototype clock);
                                   #   0 = strip stays fully enclosed, exactly as modelled before
    "canteen_catch_mult": 1.0,     # OPTIONAL: multiplies the rain weight of the canteen-strip cells (gutter / downspout catchment of
                                   #   the roof water that reaches the strip); total rain volume is renormalised, 1 = off
    "pump_h_off_m": 0.01,          # pumping station stops drawing a cell below this depth (m); the rate is set in SCENARIO_OPTS
    "record_dt": 10.0,             # hydrograph sampling interval (s)
}

CALIBRATION = {
    "nse_min": 0.85,               # strict acceptance cutoff on NSE (every scored series, or their mean if require_each is False)
    "targets": None,               # None = every scored series in the rig CSV, or a list e.g. ["q_total", "depth_canteen"]
    "require_each": True,          # True: EVERY scored series must reach nse_min (the objective then also pushes the worst one up)
    "bounds": {"n_scale": (0.4, 3.0), "horton_scale": (0.05, 2.0), "cw_weir": (1.30, 1.90),
               "horton_f0_scale": (0.1, 3.0), "horton_fc_scale": (0.1, 3.0), "horton_k_scale": (0.25, 4.0),
               "h_wet": (1e-4, 0.006), "canteen_drain_k_per_h": (0.2, 30.0),
               "canteen_catch_mult": (0.5, 10.0)},
    # escalation ladder: fit Manning n alone first; free more parameters only if NSE < nse_min
    "ladder": [["n_scale"], ["n_scale", "horton_scale"], ["n_scale", "horton_scale", "cw_weir"]],
    "n_grid": 7,                   # coarse grid points for the first stage
    "refine_iter": 8,              # bounded 1-D refinement iterations
    "nm_maxfev": 30,               # Nelder-Mead evaluations per later stage
    "nm_step": 0.15,               # initial simplex edge in log space (0.15 = +-16 %; raise it if a parameter starts far from its optimum)
}

# ----------------------------------------------------------------------------
# Figure style (validated categorical slots 1-4; slot 4 yellow = Seawall + Pump, drawn dashed; one-hue sequential ramps, blue-red diverging)
# ----------------------------------------------------------------------------
VIZ = {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "bldg": "#d9d8d2", "neutral": "#f0efec",
       "scen": {"Baseline": "#2a78d6", "Eastern Seawall": "#eb6834", "Retention Basins": "#1baf7a", "Seawall + Pump": "#eda100"}}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_ORANGE = ["#fde6dc", "#f9c3a9", "#f29a72", "#eb6834", "#c24a1e", "#8f3213", "#5e200a"]
DIV_BLUE_RED = ["#184f95", "#6da7ec", VIZ["neutral"], "#f2a3a2", "#b82b2b"]
CMAP_DEPTH = LinearSegmentedColormap.from_list("depth", SEQ_BLUE)
CMAP_HEAT = LinearSegmentedColormap.from_list("heat", SEQ_ORANGE)
CMAP_DIFF = LinearSegmentedColormap.from_list("diff", DIV_BLUE_RED)
for _cm in (CMAP_DEPTH, CMAP_HEAT, CMAP_DIFF):
    _cm.set_bad(VIZ["surface"])


def apply_viz_style():
    plt.rcParams.update({
        "figure.facecolor": VIZ["surface"], "axes.facecolor": VIZ["surface"],
        "savefig.facecolor": VIZ["surface"], "text.color": VIZ["ink"],
        "axes.labelcolor": VIZ["ink2"], "xtick.color": VIZ["muted"], "ytick.color": VIZ["muted"],
        "axes.edgecolor": VIZ["axis"], "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": VIZ["grid"], "grid.linewidth": 0.8, "lines.linewidth": 2.0,
        "font.family": "sans-serif"})


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def rmse(obs, sim):
    return float(np.sqrt(np.mean((np.asarray(obs) - np.asarray(sim)) ** 2)))


def nse(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    den = np.sum((obs - obs.mean()) ** 2)
    return float(1.0 - np.sum((obs - sim) ** 2) / den) if den > 0 else float("nan")


# ----------------------------------------------------------------------------
# Bench (1:95 rig) data: CSV -> Froude-scaled prototype series
#   time_s | time_min | depth_mm | depth_<sensor>_mm | q_total_ul_s | q_gate1_ul_s | q_gate2_ul_s |
#   q_gateN_ul_s | q_inflow_ul_s | rain_mm_hr         (any subset; ALL values are model scale)
#   Units by suffix: _mm / _m for depth, _ul_s / _ml_s / _l_s / _m3s for discharge (default m, m3/s).
#   q_unit_factor multiplies every discharge column AFTER the suffix is read (1.0 = as written).
#   If the three gate columns are present and q_total is not, q_total = Gate 1 + Gate 2 + Gate N.
# ----------------------------------------------------------------------------
@dataclass
class BenchData:
    series: dict                 # name -> (t_prototype_s, y_prototype)   y in m or m3/s
    rain: object = None          # (t_prototype_s, intensity m/s) or None
    path: str = ""
    inflow: object = None        # (t_prototype_s, Q m3/s): rig supply; audit / optional forcing, never a target
    notes: list = field(default_factory=list)
    gauge_cells: dict = field(default_factory=dict)   # depth series -> (row, col); None = location unknown, not scored
    gauge_index: dict = field(default_factory=dict)   # depth series -> column of Result.h_gauges


_Q_RE = re.compile(r"^q_(total|gate1|gate2|gaten)(?:_(ul_s|ml_s|l_s|m3s))?$")
_IN_RE = re.compile(r"^q_(?:in|inflow)(?:_(ul_s|ml_s|l_s|m3s))?$")
_Q_NAME = {"total": "q_total", "gate1": "q_gate1", "gate2": "q_gate2", "gaten": "q_gateN"}
_Q_UNIT = {"ul_s": 1e-9, "ml_s": 1e-6, "l_s": 1e-3, "m3s": 1.0, None: 1.0}


def _parse_depth(col):
    """'depth' / 'depth_mm' / 'depth_canteen_mm' / 'h_node2_m' -> (series name, metres per unit) or None."""
    tok = col.split("_")
    if tok[0] not in ("depth", "h"):
        return None
    unit = 1.0
    if tok[-1] in ("mm", "m") and len(tok) > 1:
        unit = 1e-3 if tok[-1] == "mm" else 1.0
        tok = tok[:-1]
    return ("depth_" + "_".join(tok[1:]) if len(tok) > 1 else "depth"), unit


def load_bench_csv(path, q_unit_factor=1.0):
    """Read the rig CSV and Froude-scale it to prototype: t x lambda_T, depth x lambda_L, Q x lambda_Q."""
    df = pd.read_csv(path)
    df.columns = [str(k).strip().lower() for k in df.columns]
    tcol = df.columns[0]
    t_model = df[tcol].to_numpy(float) * (60.0 if tcol.endswith("min") else 1.0)
    if df.shape[1] == 2 and not (_Q_RE.match(df.columns[1]) or df.columns[1].startswith(("depth", "h", "rain"))):
        df.columns = [tcol, "depth_m"]                       # legacy format: time_s, depth_m
    series, rain, inflow, ignored, notes = {}, None, None, [], []
    for col in df.columns[1:]:
        y = df[col].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(t_model)
        if ok.sum() < 3:
            ignored.append(col)
            continue
        m, mi, dep = _Q_RE.match(col), _IN_RE.match(col), _parse_depth(col)
        if m:
            q_m3s = y[ok] * _Q_UNIT[m.group(2)] * q_unit_factor
            t_p, _, q_p = scale_bench_to_prototype(t_model[ok], np.zeros(ok.sum()), q_m3s)
            series[_Q_NAME[m.group(1)]] = (t_p, q_p)
        elif mi:
            t_p, _, q_p = scale_bench_to_prototype(t_model[ok], np.zeros(ok.sum()),
                                                   y[ok] * _Q_UNIT[mi.group(1)] * q_unit_factor)
            inflow = (t_p, q_p)
        elif dep:
            t_p, h_p = scale_bench_to_prototype(t_model[ok], y[ok] * dep[1])
            series[dep[0]] = (t_p, h_p)
        elif col.startswith("rain"):
            t_p, _ = scale_bench_to_prototype(t_model[ok], np.zeros(ok.sum()))
            rain = (t_p, y[ok] * MM_HR_TO_M_S * LAMBDA_L / LAMBDA_T)   # intensity ratio = lambda_L/lambda_T
        else:
            ignored.append(col)
    gates = [series.get(k) for k in ("q_gate1", "q_gate2", "q_gateN")]
    if "q_total" not in series and all(g is not None for g in gates) and \
            all(np.array_equal(g[0], gates[0][0]) for g in gates):
        series["q_total"] = (gates[0][0], sum(g[1] for g in gates))
        notes.append("q_total derived as Gate 1 + Gate 2 + Gate N")
    if not series:
        raise ValueError(f"{path}: no recognised data columns (found {list(df.columns)})")
    if ignored:
        print(f"   load_bench_csv: ignored columns {ignored}")
    for n in notes:
        print(f"   load_bench_csv: {n}")
    return BenchData(series, rain, path, inflow, notes)


def assign_gauges(c, bench, node_cells=None):
    """
    Tie every depth series to a grid cell.  'depth_canteen' -> centre of the canteen strip; plain 'depth' ->
    pick_gauge(c); any other sensor needs its (row, col) in node_cells, e.g. {"node2": (r, c)}; without one
    the series is kept for the record but NOT scored (its location in the model is unknown).
    """
    node_cells = {k.lower(): v for k, v in (node_cells or {}).items()}
    cs = np.argwhere(c.masks["canteen"])
    known = {"canteen": tuple(int(v) for v in cs[len(cs) // 2])}
    for name in [n for n in bench.series if n.startswith("depth")]:
        key = name[len("depth_"):] if name != "depth" else ""
        cell = pick_gauge(c) if name == "depth" else node_cells.get(key, known.get(key))
        bench.gauge_cells[name] = None if cell is None else tuple(int(v) for v in cell)
    cells = [v for v in bench.gauge_cells.values() if v is not None]
    bench.gauge_index = {n: cells.index(v) for n, v in bench.gauge_cells.items() if v is not None}
    return bench


def gauge_list(bench):
    """Cells to record, in the column order of Result.h_gauges (None -> the campus default gauge)."""
    cells = []
    for n, v in bench.gauge_cells.items():
        if v is not None and v not in cells:
            cells.append(v)
    bench.gauge_index = {n: cells.index(v) for n, v in bench.gauge_cells.items() if v is not None}
    return cells or None


def hyetograph_from_bench(bench, fallback):
    """Applied rain recorded on the rig (if the CSV has it); otherwise the design storm `fallback`."""
    if bench.rain is None:
        return fallback
    t, i = bench.rain
    return lambda tt: float(np.interp(tt, t, i, left=0.0, right=0.0))


def hyetograph_from_inflow(bench, area_m2=None, c=None):
    """
    Forcing from the rig's own supply: the inflow record spread uniformly over the site as rain, Q_in / area (m/s).
    Pass the Campus `c` and the effective area becomes domain area x mean rain weight, so the volume delivered to
    the grid equals the rig inflow volume exactly (without it the class weights remove about 4 %).
    """
    t, q = bench.inflow
    if area_m2 is None:
        area_m2 = A_TOTAL_M2 if c is None else float(c.domain.sum() * c.dx * c.dy * c.rain_w[c.domain].mean())
    return lambda tt: float(np.interp(tt, t, q, left=0.0, right=0.0)) / area_m2


def check_bench(bench, storm=None):
    """
    Sanity checks that catch unit and bookkeeping slips BEFORE calibration:
    (1) outflow volume vs inflow volume, (2) gate shares constant in time, (3) peak outflow vs the site's
    Rational-Method peak, (4) depth sensors proportional to each other.  Returns a list of warnings.
    """
    w, S = [], bench.series
    q = S.get("q_total")
    if q is not None and bench.inflow is not None:
        v_out, v_in = np.trapezoid(q[1], q[0]), np.trapezoid(bench.inflow[1], bench.inflow[0])
        if v_out > 1.05 * v_in:
            w.append(f"outflow volume is {v_out / v_in:.2f} x the inflow volume ({v_out:.0f} vs {v_in:.0f} m3): "
                     "water is created; an extra source, a unit slip or a bookkeeping error")
    g = [S.get(k) for k in ("q_gate1", "q_gate2", "q_gateN")]
    if q is not None and all(x is not None for x in g) and all(len(x[0]) == len(q[0]) for x in g):
        big = q[1] > 0.1 * q[1].max()
        sh = np.array([x[1][big] / q[1][big] for x in g])
        if np.all(sh.std(axis=1) < 0.01):
            w.append("gate shares are constant in time (" + " / ".join(f"{100 * v:.0f}" for v in sh.mean(axis=1)) +
                     " %): the three gate series carry one independent curve, not three")
    if q is not None and storm is not None:
        q_site = rational_peak(storm.I_peak_mm_hr)
        r = q[1].max() / q_site
        if not 0.2 < r < 5.0:
            w.append(f"peak outflow {q[1].max():.4g} m3/s is {r:.3g} x the Rational-Method peak of this site "
                     f"({q_site:.3f} m3/s at {storm.I_peak_mm_hr:.0f} mm/h): check the discharge unit and lambda")
    d = [(n, S[n]) for n in S if n.startswith("depth_")]
    if len(d) >= 2 and all(len(d[0][1][0]) == len(x[1][0]) for x in d):
        a, b = d[0][1][1], d[1][1][1]
        m = a > 0.1 * a.max()
        if m.sum() >= 4 and (b[m] / a[m]).std() / (b[m] / a[m]).mean() < 0.02:
            w.append(f"{d[1][0]} = {np.mean(b[m] / a[m]):.2f} x {d[0][0]} at every sample: one depth curve, not two")
    return w


# ----------------------------------------------------------------------------
# Runner: one callable that applies the control panel (+ overrides) to every simulation
# ----------------------------------------------------------------------------
def make_runner(c, rain_fn, p, base_opts=None):
    """Return run(z=None, infil=None, gauge=None, t_end=None, crest=None, pump_q=None, surge_fn=None, **overrides) -> Result.
    `surge_fn` (t -> sea level, m) switches on the east-side storm surge; `overrides` must be ENGINE_OPTS keys."""
    def run(z=None, infil=None, gauge=None, t_end=None, crest=None, pump_q=None, surge_fn=None, **ov):
        bad = set(ov) - set(ENGINE_OPTS)
        if bad:                                           # a misspelt or unknown override must never be dropped silently
            raise KeyError(f"unknown override(s) {sorted(bad)}; valid keys: {sorted(ENGINE_OPTS)}")
        o = {**ENGINE_OPTS, **(base_opts or {}), **ov}
        pp = _replace(p, theta=o["theta"], alpha=o["alpha"], h_wet=o["h_wet"], h_vel_min=o["h_vel_min"], cw_weir=o["cw_weir"],
                      record_dt=o["record_dt"], **({} if t_end is None else {"t_end": float(t_end)}))
        f0, fc, kh = (c.f0, c.fc, c.kh) if infil is None else infil
        hs = o["horton_scale"]
        f0, fc, kh = f0 * hs * o["horton_f0_scale"], fc * hs * o["horton_fc_scale"], kh * o["horton_k_scale"]
        kw = {}
        if o["canteen_drain_k_per_h"] > 0:                # optional outlet, head-proportional, water leaves the grid
            kw["drain_k"] = np.where(c.masks["canteen"], o["canteen_drain_k_per_h"] / 3600.0, 0.0)
        if o["canteen_catch_mult"] != 1.0:                # optional: more roof water to the canteen strip, same total rain
            rw = c.rain_w.copy()
            rw[c.masks["canteen"]] *= o["canteen_catch_mult"]
            kw["rain_w"] = rw * (c.rain_w.sum() / rw.sum())
        if pump_q is not None:                            # optional pumping station (scenario D)
            kw["pump_q"], kw["pump_h_off"] = pump_q, o["pump_h_off_m"]
        return run_campus(c, rain_fn, pp, n_scale=o["n_scale"], z=z, infil=(f0, fc, kh), crest=crest,
                          gauge=gauge, horton_recovery=o["horton_recovery"], surge_fn=surge_fn, **kw)
    return run


def pick_gauge(c, cells_upstream=12):
    """Calibration depth gauge: the canal cell `cells_upstream` steps up the canal from Gate 1."""
    d = path_distance(c.masks["canal"] | c.masks["gates"], c.masks["gate1"])
    cand = np.argwhere(c.masks["canal"] & np.isfinite(d))
    far = d[tuple(cand.T)]
    i, j = cand[int(np.argmin(np.abs(far - min(cells_upstream, far.max()))))]
    return int(i), int(j)


def sim_series(res, name, bench=None):
    if name.startswith("depth"):
        k = 0 if bench is None else bench.gauge_index.get(name, 0)
        return res.h_gauges[:, k] if getattr(res.h_gauges, "ndim", 1) == 2 else res.h_gauge
    if name == "q_total":
        return res.q_out
    return res.q_gates[{"q_gate1": "gate1", "q_gate2": "gate2", "q_gateN": "gateN"}[name]]


def scored_series(bench, targets=None):
    """Rig series that enter the objective: sensors with a known model cell, optionally filtered by name."""
    out = {}
    for n, v in bench.series.items():
        if n.startswith("depth") and n in bench.gauge_cells and bench.gauge_cells[n] is None:
            continue                                       # depth sensor with no location in the model
        if targets is None or n in targets:
            out[n] = v
    return out


def score_run(res, bench, targets=None):
    """Per-target NSE/RMSE of a run against the bench series; mean NSE is the calibration objective."""
    out = {}
    for name, (t, y) in scored_series(bench, targets).items():
        sim = np.interp(t, res.t, sim_series(res, name, bench))
        out[name] = {"nse": nse(y, sim), "rmse": rmse(y, sim)}
    vals = [v["nse"] for v in out.values() if np.isfinite(v["nse"])]
    return out, (float(np.mean(vals)) if vals else -np.inf)


def _peak_time(t, y):
    """Time of the maximum, refined with a parabola through the 3 samples around it (rig samples are coarse)."""
    k = int(np.argmax(y))
    if 0 < k < len(y) - 1:
        a, b, _ = np.polyfit(t[k - 1:k + 2], y[k - 1:k + 2], 2)
        if a < 0 and t[k - 1] <= -b / (2 * a) <= t[k + 1]:
            return float(-b / (2 * a))
    return float(t[k])


def hydrograph_diagnostics(res, bench, targets=None):
    """
    Per target, model vs rig (prototype scale):  NSE, RMSE,
      E_Qp_%  peak error  = 100 (peak_sim - peak_obs) / peak_obs, both read at the rig sample times,
      dTp_min time-to-peak lag = t_peak_sim - t_peak_obs (min; sim peak from its own fine series, obs peak
              parabola-refined; the rig samples every ~5 prototype minutes, so +-2.5 min is the resolution),
      E_V_%   volume error = 100 (area_sim - area_obs) / area_obs over the record (for depth series: area
              under the depth curve).   Positive = model too high / too late.
    """
    rows = []
    for name, (t, y) in scored_series(bench, targets).items():
        fine = sim_series(res, name, bench)
        sim = np.interp(t, res.t, fine)
        v_obs, v_sim = np.trapezoid(y, t), np.trapezoid(sim, t)
        rows.append({"target": name, "NSE": nse(y, sim), "RMSE": rmse(y, sim),
                     "E_Qp_%": 100.0 * (sim.max() - y.max()) / y.max() if y.max() > 0 else np.nan,
                     "dTp_min": (float(res.t[int(np.argmax(fine))]) - _peak_time(t, y)) / 60.0,
                     "E_V_%": 100.0 * (v_sim - v_obs) / v_obs if v_obs > 0 else np.nan})
    skipped = [n for n in bench.series if n not in scored_series(bench, targets) and
               (targets is None or n in targets)]
    if skipped:
        print(f"   hydrograph_diagnostics: not scored (no model location): {skipped}")
    return pd.DataFrame(rows).round(3)


# ----------------------------------------------------------------------------
# Calibration with a strict NSE cutoff
# ----------------------------------------------------------------------------
class CalibrationError(RuntimeError):
    """Raised when the best fit still has NSE < nse_min (strict mode)."""
    def __init__(self, msg, result):
        super().__init__(msg)
        self.result = result


@dataclass
class CalResult:
    params: dict                 # every ENGINE_OPTS key named in CALIBRATION['bounds'], calibrated or default
    nse: float                   # mean NSE over the bench targets
    per_target: dict
    table: pd.DataFrame          # every evaluated run
    stage: str
    passed: bool
    n_runs: int
    result: object               # Result of the best run
    t_end: float
    worst: float = float("nan")  # lowest NSE among the scored series


def calibrate_manning(run_fn, bench, gauge=None, nse_min=None, strict=True, spec=None, verbose=True):
    """
    Fit the 2D Manning n-map multiplier (and, only if the cutoff is not met, the later ladder stages: canteen outlet,
    Horton scales, h_wet, weir Cw) to the Froude-scaled rig hydrographs.  Stage 1: grid + bounded refinement on n alone.
    Later stages: Nelder-Mead in log space inside physical bounds.  Accept only if the cutoff is met - with
    require_each (default) EVERY scored series must reach nse_min, and the objective is 0.5 (mean + worst NSE);
    otherwise raise CalibrationError (strict) after the whole ladder is exhausted.
    """
    spec = {**CALIBRATION, **(spec or {})}
    nse_min = spec["nse_min"] if nse_min is None else nse_min
    targets = spec["targets"]
    gauge = gauge_list(bench) if gauge is None else gauge
    t_end = max(float(t.max()) for t, _ in bench.series.values()) + ENGINE_OPTS["record_dt"]
    defaults = {k: ENGINE_OPTS[k] for k in spec["bounds"]}
    cache, rows, stage = {}, [], ["n_scale"]

    def judge(per, mean_nse):
        """(objective, passed): objective is maximised; passed = the acceptance cutoff is met."""
        vals = [v["nse"] for v in per.values() if np.isfinite(v["nse"])]
        worst = min(vals) if vals else -np.inf
        if spec["require_each"]:
            return 0.5 * (mean_nse + worst), bool(vals) and worst >= nse_min and mean_nse >= nse_min, worst
        return mean_nse, mean_nse >= nse_min, worst

    def evaluate(params):
        key = tuple(round(float(params[k]), 5) for k in sorted(params))
        if key not in cache:
            res = run_fn(t_end=t_end, gauge=gauge, **params)
            per, mean_nse = score_run(res, bench, targets)
            obj, ok, worst = judge(per, mean_nse)
            cache[key] = (dict(params), obj, per, res, mean_nse, ok, worst)
            rows.append({"stage": "+".join(stage), **params, "NSE": mean_nse, "NSE_worst": worst,
                         **{f"NSE_{k}": v["nse"] for k, v in per.items()}})
            if verbose:
                print(f"   [{'+'.join(stage):32s}] " + " ".join(f"{k}={params[k]:.4g}" for k in params)
                      + f"  NSE={mean_nse:7.4f} worst={worst:7.4f} (" + ", ".join(f"{k} {v['nse']:.2f}" for k, v in per.items()) + ")")
        return cache[key][1]

    def best():
        return max(cache.values(), key=lambda v: (v[5], v[1]))                   # a passing run beats any failing one

    for free in spec["ladder"]:
        stage[:] = free
        start = {**defaults, **(best()[0] if cache else {})}
        lo = np.array([spec["bounds"][k][0] for k in free]); hi = np.array([spec["bounds"][k][1] for k in free])
        for k, lo_k, hi_k in zip(free, lo, hi):               # an 'off' parameter (<= 0) starts mid-range once it is freed
            if start[k] <= 0:
                start[k] = float(np.sqrt(lo_k * hi_k))
        if free == ["n_scale"]:
            grid = np.geomspace(lo[0], hi[0], spec["n_grid"])
            vals = [evaluate({**start, "n_scale": float(g)}) for g in grid]
            k = int(np.argmax(vals))
            a, b = np.log(grid[max(k - 1, 0)]), np.log(grid[min(k + 1, len(grid) - 1)])
            minimize_scalar(lambda lx: -evaluate({**start, "n_scale": float(np.exp(lx))}), bounds=(a, b),
                            method="bounded", options={"maxiter": spec["refine_iter"], "xatol": 0.02})
        else:
            x0 = np.log([start[k] for k in free])
            simplex = np.vstack([x0] + [x0 + spec["nm_step"] * np.eye(len(free))[i] for i in range(len(free))])

            def obj(x):
                xc = np.clip(x, np.log(lo), np.log(hi))
                return -evaluate({**start, **{k: float(np.exp(v)) for k, v in zip(free, xc)}})
            minimize(obj, x0, method="Nelder-Mead",
                     options={"initial_simplex": simplex, "maxfev": spec["nm_maxfev"], "xatol": 0.01, "fatol": 1e-3})
        if best()[5]:
            break

    params, _, per, res, mean_nse, passed, worst = best()
    cal = CalResult(params, mean_nse, per, pd.DataFrame(rows), "+".join(stage), passed,
                    len(rows), res, t_end, worst)
    if verbose:
        print(f"   BEST {params}  mean NSE={mean_nse:.3f}  worst={worst:.3f}  stage={cal.stage}  runs={cal.n_runs}  "
              f"-> {'PASS' if cal.passed else 'FAIL'} (cutoff NSE >= {nse_min}"
              f"{' on every series' if spec['require_each'] else ' on the mean'})")
    if strict and not cal.passed:
        raise CalibrationError(f"best mean NSE {mean_nse:.3f}, worst {worst:.3f} < {nse_min} after stages {cal.stage}; "
                               f"per target: { {k: round(v['nse'], 2) for k, v in per.items()} }", cal)
    return cal


def validate_calibration(run_fn, params, bench, gauge=None, nse_min=None):
    """Independent check on a second storm: no refitting.  Returns a CalResult (plot it with plot_calibration)."""
    nse_min = CALIBRATION["nse_min"] if nse_min is None else nse_min
    t_end = max(float(t.max()) for t, _ in bench.series.values()) + ENGINE_OPTS["record_dt"]
    gauge = gauge_list(bench) if gauge is None else gauge
    res = run_fn(t_end=t_end, gauge=gauge, **params)
    per, mean_nse = score_run(res, bench, CALIBRATION["targets"])
    vals = [v["nse"] for v in per.values() if np.isfinite(v["nse"])]
    worst = min(vals) if vals else float("nan")
    ok = mean_nse >= nse_min and (worst >= nse_min or not CALIBRATION["require_each"])
    return CalResult(dict(params), mean_nse, per, pd.DataFrame(), "validation", bool(ok), 1, res, t_end, worst)


# ----------------------------------------------------------------------------
# DEMO bench record (replace with the real rig CSV): generated from deliberately DIFFERENT
# parameters than the calibrator starts from, with noise, and written in rig (model-scale) units
# ----------------------------------------------------------------------------
def make_demo_bench_csv(path, c, p, storm, truth=None, seed=1, gauge=None, sample_s=3.0, noise=0.04):
    truth = {"n_scale": 1.35, "horton_scale": 0.80, "cw_weir": 1.60, **(truth or {})}
    gauge = pick_gauge(c) if gauge is None else gauge
    rain = triangular_hyetograph(storm)
    t_end = storm.tr + 1200.0
    res = make_runner(c, rain, p)(t_end=t_end, gauge=gauge, **truth)
    t_m = np.arange(sample_s, t_end / LAMBDA_T, sample_s)             # rig clock (s)
    t_p = t_m * LAMBDA_T
    rng = np.random.default_rng(seed)

    def noisy(y, sd):
        return np.clip(y * (1.0 + noise * rng.standard_normal(y.size)) + sd * rng.standard_normal(y.size), 0.0, None)
    cols = {"time_s": t_m,
            "rain_mm_hr": np.array([rain(x) for x in t_p]) / MM_HR_TO_M_S / (LAMBDA_L / LAMBDA_T),
            "depth_mm": noisy(np.interp(t_p, res.t, res.h_gauge) / LAMBDA_L * 1000.0, 0.05),
            "q_total_ml_s": noisy(np.interp(t_p, res.t, res.q_out) / LAMBDA_Q * 1e6, 0.02)}
    for k, name in (("gate1", "q_gate1_ml_s"), ("gate2", "q_gate2_ml_s"), ("gateN", "q_gateN_ml_s")):
        cols[name] = noisy(np.interp(t_p, res.t, res.q_gates[k]) / LAMBDA_Q * 1e6, 0.02)
    pd.DataFrame(cols).round(5).to_csv(path, index=False)
    print(f"   DEMO bench CSV written: {path}  ({len(t_m)} rows, model-scale units; truth {truth})")
    return path


def plot_calibration(bench, cal, path=None, title="Calibration against the 1:95 rig (Froude-scaled to prototype)"):
    apply_viz_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    names = list(cal.per_target)
    ncol = min(3, len(names)); nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.3 * nrow), squeeze=False, constrained_layout=True)
    label = {"depth": "depth at gauge (m)", "q_total": "total outflow (m3/s)", "q_gate1": "Gate 1 (m3/s)",
             "q_gate2": "Gate 2 (m3/s)", "q_gateN": "Gate N (m3/s)"}
    for a, name in zip(axs.ravel(), names):
        t, y = bench.series[name]
        a.plot(cal.result.t / 60, sim_series(cal.result, name, bench), color=VIZ["scen"]["Baseline"], label="model")
        a.plot(t / 60, y, "o", ms=4.5, color=VIZ["ink"], label="rig (scaled)")
        a.set_title(f"{label.get(name, name.replace('_', ' '))}   NSE {cal.per_target[name]['nse']:.2f}", loc="left")
        a.set_xlabel("time (min)"); a.yaxis.grid(True); a.set_axisbelow(True)
    for a in axs.ravel()[len(names):]:
        a.axis("off")
    axs[0, 0].legend(loc="upper right")
    fig.suptitle(f"{title}\nmean NSE {cal.nse:.3f}, worst {cal.worst:.3f} (cutoff {CALIBRATION['nse_min']}), parameters "
                 + ", ".join(f"{k} {v:.3g}" for k, v in cal.params.items()), fontsize=10, color=VIZ["ink2"])
    fig.savefig(path or f"{OUT_DIR}/calibration.png", dpi=140, bbox_inches="tight")
    return fig
# =============================================================================
# Block 4 (part 2 of 2): Phase 4 - scenarios A / B / C / D, comparison table, maps
#   A Baseline | B Eastern Seawall | C Retention Basins | D Seawall + Pump   (rain-only or with the east-side surge)
# (paste AFTER part 1; uses ENGINE_OPTS, VIZ palette and make_runner defined there)
# =============================================================================

# ----------------------------------------------------------------------------
# SCENARIO PANEL - every mitigation knob is here.   >>> DEMO siting: replace with the real proposal <<<
# ----------------------------------------------------------------------------
SCENARIO_OPTS = {
    "levee_height_m": 0.40,        # crest height added to the ground (m)
    "levee_n": 3,                  # number of levee segments placed by the auto-siting rule
    "levee_length": 11,            # cells per segment (odd number)
    "levee_sep": 14,               # min. spacing between segment centres (cells)
    "basin_depth_m": 0.40,         # excavation depth below the ground (m)
    "basin_n": 3,                  # number of basins placed by the auto-siting rule
    "basin_size": (4, 6),          # rows x cols of one basin (cells)
    "basin_sep": 8,
    "basin_infil_mult": 3.0,       # basin floor infiltration = this x the Horton f0 and fc
    "pump_q_m3s": 0.03,            # >>> DEMO <<< pumping-station capacity per pump (m3/s; 0.03 = 30 L/s, a 3-inch trash pump)
    "pump_n": 1,                   # number of pumps placed by the auto-siting rule
    "pump_zone": 6,                # cells landward of the seawall searched for the pump cell
    "pump_sep": 6,                 # min. spacing between pumps (cells)
    "keepout_ring": 2,             # cells kept clear around buildings
    "gate_buffer": 4,              # cells kept clear around the gates
    "inundation_depth_m": 0.01,    # a cell counts as inundated above this peak depth
    "hazard_level_m2s": 0.01,      # hazard threshold used for the first 'area above' row (a sensitive demo value for rain)
    "hazard_guideline_m2s": 0.5,   # second 'area above' row: the h*|v| guideline for people being knocked over
}
# Explicit siting overrides (grid cells, Python slices [row0:row1, col0:col1]); None -> auto-siting.
#   BASIN_SITES = [(48, 52, 90, 96)]
#   PUMP_SITES  = [(40, 98, 0.03)]                              # (row, col, Q in m3/s)
# LEVEE_SEGMENTS: the eastern-perimeter seawall = the easternmost cell of every row (the campus edge steps from
# column 94 at the top to column 99 below row 24).  east_perimeter_segments(c) rebuilds this list for any grid.
LEVEE_SEGMENTS = [(0, 4, 94, 95), (4, 9, 95, 96), (9, 14, 96, 97), (14, 19, 97, 98), (19, 24, 98, 99), (24, 60, 99, 100)]
BASIN_SITES = None
PUMP_SITES = None


def east_perimeter_segments(c):
    """Rectangles (r0, r1, c0, c1) covering the easternmost domain cell of every row, merged by constant column."""
    face = c.domain & np.isfinite(c.crest["E"])
    segs, start, col = [], None, None
    for i in range(c.z.shape[0] + 1):
        j = int(np.where(face[i])[0].max()) if i < c.z.shape[0] and face[i].any() else None
        if j != col:
            if col is not None:
                segs.append((start, i, col, col + 1))
            start, col = i, j
    return segs


def seawall_crest(c, mask, height):
    """Perimeter weir crests raised by `height` on every perimeter face of the levee cells (the gates stay open)."""
    keep = ~c.masks["gates"]
    return {d: np.where(mask & keep & np.isfinite(c.crest[d]), c.crest[d] + height, c.crest[d]) for d in DIRS}


def _siting_eligibility(c, o):
    keep = dilate(c.masks["building"], o["keepout_ring"])
    near_gate = dilate(c.masks["gates"], o["gate_buffer"])
    base = c.domain & ~keep & ~near_gate & ~c.masks["canal"] & ~c.masks["canteen"] & ~c.masks["ledge"]
    return base, base & (c.landuse == SOIL)


def _greedy_pick(score, n, sep):
    """Highest-score cells, one at a time, blanking +-sep cells around each pick."""
    score, picks = score.copy(), []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(score), score.shape)
        if not np.isfinite(score[i, j]):
            break
        picks.append((int(i), int(j), float(score[i, j])))
        score[max(0, i - sep):i + sep + 1, max(0, j - sep):j + sep + 1] = -np.inf
    return picks


def site_basins(c, base, o, sites=None):
    """Basins go where the baseline run ponds most, on free soil.  Returns (mask, [(r0, r1, c0, c1), ...])."""
    mask = np.zeros(c.z.shape, bool)
    if sites is None:
        bh, bw = o["basin_size"]
        _, soil_ok = _siting_eligibility(c, o)
        ok = ndi.uniform_filter(soil_ok.astype(float), size=(bh, bw), mode="constant") > 0.999
        score = np.where(ok, ndi.uniform_filter(base.h_max, size=(bh, bw), mode="constant"), -np.inf)
        sites = [(i - bh // 2, i - bh // 2 + bh, j - bw // 2, j - bw // 2 + bw)
                 for i, j, _ in _greedy_pick(score, o["basin_n"], o["basin_sep"])]
    for r0, r1, c0, c1 in sites:
        mask[r0:r1, c0:c1] = True
    return mask, list(sites)


def site_levees(c, base, o, segments=None):
    """
    Levees intercept the largest unit discharge: each candidate wall is scored by the mean of
    h_max * (flow speed component crossing the wall) along its length, so a wall is laid
    perpendicular to the baseline peak flow.  Returns (mask, [(r0, r1, c0, c1), ...]).
    """
    mask = np.zeros(c.z.shape, bool)
    if segments is None:
        L = int(o["levee_length"])
        elig, _ = _siting_eligibility(c, o)
        q_x = base.h_max * np.abs(base.ux_peak)                    # unit discharge crossing a N-S wall
        q_y = base.h_max * np.abs(base.uy_peak)                    # unit discharge crossing an E-W wall
        ok_h = ndi.uniform_filter(elig.astype(float), size=(1, L), mode="constant") > 0.999
        ok_v = ndi.uniform_filter(elig.astype(float), size=(L, 1), mode="constant") > 0.999
        s_h = np.where(ok_h, ndi.uniform_filter(q_y, size=(1, L), mode="constant"), -np.inf)   # wall along x
        s_v = np.where(ok_v, ndi.uniform_filter(q_x, size=(L, 1), mode="constant"), -np.inf)   # wall along y
        score = np.maximum(s_h, s_v)
        segments = []
        for i, j, _ in _greedy_pick(score, o["levee_n"], o["levee_sep"]):
            if s_h[i, j] >= s_v[i, j]:
                segments.append((i, i + 1, j - L // 2, j - L // 2 + L))
            else:
                segments.append((i - L // 2, i - L // 2 + L, j, j + 1))
    for r0, r1, c0, c1 in segments:
        mask[r0:r1, c0:c1] = True
    return mask, list(segments)


def site_pumps(c, base, lev_mask, o, sites=None):
    """
    Pumping station behind the seawall: a point sink on the open cell, within `pump_zone` cells landward of the levee,
    where the baseline run ponds deepest (ties: lowest ground).  `sites` = [(row, col, Q m3/s), ...] overrides.
    Returns (pump_q array in m3/s per cell, boolean mask, [(row, col, Q), ...]).
    """
    q = np.zeros(c.z.shape)
    if sites is None:
        sites = []
        if lev_mask.any():
            m = c.masks
            ok = c.domain & ~m["building"] & ~m["canal"] & ~m["canteen"] & ~m["ledge"] & ~m["gates"] & ~lev_mask
            zone = ok & dilate(lev_mask, int(o["pump_zone"]))
            score = np.where(zone, base.h_max - 1e-6 * c.z, -np.inf)
            for i, j, _ in _greedy_pick(score, int(o["pump_n"]), int(o["pump_sep"])):
                sites.append((i, j, float(o["pump_q_m3s"])))
    for i, j, Q in sites:
        q[i, j] = Q
    return q, q > 0, list(sites)


def build_scenarios(c, base, opts=None, levee_segments=None, basin_sites=None, pump_sites=None):
    """
    Scenario set  A: Baseline | B: Eastern Seawall | C: Retention Basins | D: Seawall + Pump.
    Each entry holds the ground surface `z`, perimeter `crest`, Horton triple `infil` and pump rates `pump_q`
    handed to the runner.  Levees raise z by levee_height_m on the wall cells (and the perimeter weir crest on any
    perimeter face of those cells: the seawall); basins lower z by basin_depth_m and multiply the Horton f0/fc
    there by basin_infil_mult; the pumping station removes up to Q m3/s from its cell and discharges it outside.
    """
    o = {**SCENARIO_OPTS, **(opts or {})}
    lev_mask, lev_seg = site_levees(c, base, o, LEVEE_SEGMENTS if levee_segments is None else levee_segments)
    bas_mask, bas_seg = site_basins(c, base, o, BASIN_SITES if basin_sites is None else basin_sites)
    pump_q, pump_mask, pump_seg = site_pumps(c, base, lev_mask, o, PUMP_SITES if pump_sites is None else pump_sites)
    z_b = c.z.copy(); z_b[lev_mask] += o["levee_height_m"]
    crest_b = seawall_crest(c, lev_mask, o["levee_height_m"])
    z_c = c.z.copy(); z_c[bas_mask] -= o["basin_depth_m"]
    m = np.where(bas_mask, o["basin_infil_mult"], 1.0)
    no = np.zeros_like(lev_mask)
    return {
        "Baseline": {"z": None, "crest": None, "infil": None, "pump_q": None, "levee": no, "basin": no, "pump": no},
        "Eastern Seawall": {"z": z_b, "crest": crest_b, "infil": None, "pump_q": None, "levee": lev_mask, "basin": no,
                            "pump": no, "sites": lev_seg},
        "Retention Basins": {"z": z_c, "crest": None, "infil": (c.f0 * m, c.fc * m, c.kh), "pump_q": None,
                             "levee": no, "basin": bas_mask, "pump": no, "sites": bas_seg},
        "Seawall + Pump": {"z": z_b, "crest": crest_b, "infil": None, "pump_q": pump_q, "levee": lev_mask, "basin": no,
                           "pump": pump_mask, "sites": pump_seg},
        "_opts": o,
    }


def run_scenarios(c, run_fn, scen, gauge=None, t_end=None, verbose=True, done=None, **overrides):
    """Run every scenario with the same calibrated parameters (`overrides` = e.g. cal.params).
    `done` = results already computed (e.g. the Baseline used for siting) that must not be re-run."""
    out = {}
    for name, s in scen.items():
        if name.startswith("_"):
            continue
        res = (done or {}).get(name)
        if res is None:
            res = run_fn(z=s["z"], infil=s["infil"], crest=s["crest"], pump_q=s["pump_q"], gauge=gauge, t_end=t_end, **overrides)
        out[name] = res
        if verbose:
            print(f"   {name:17s} peak depth {res.h_max[c.domain].max():.3f} m | outflow {res.volumes['out']:6.1f} m3 "
                  f"| infiltrated {res.volumes['infiltrated']:6.1f} | drained {res.volumes.get('drained', 0.0):5.1f} "
                  f"| pumped {res.volumes.get('pumped', 0.0):5.1f} "
                  f"| stored {res.volumes['stored']:5.1f} "
                  f"| mass err {res.mass_error_pct:.1e} % | {res.runtime_s:.0f} s")
    return out


# ----------------------------------------------------------------------------
# Comparison table (all cells are judged on the SAME evaluation mask: domain minus buildings,
# levee crests and basin pits, so the footprints themselves never flatter or penalise a scenario)
# ----------------------------------------------------------------------------
def evaluation_mask(c, scen):
    foot = np.zeros(c.z.shape, bool)
    for k, s in scen.items():
        if not k.startswith("_"):
            foot |= s["levee"] | s["basin"] | s["pump"]
    return c.domain & ~c.masks["building"] & ~foot


def comparison_table(c, results, scen):
    o = scen["_opts"]
    ev = evaluation_mask(c, scen)
    cell = c.dx * c.dy
    rows = {}
    for name, r in results.items():
        k = int(np.argmax(r.q_out))
        rows[name] = {
            "Peak depth, all open cells (m)": r.h_max[c.domain & ~c.masks["building"]].max(),
            "Peak depth outside footprints (m)": r.h_max[ev].max(),
            f"Inundated area, h > {o['inundation_depth_m'] * 1000:.0f} mm (m2)": (r.h_max[ev] > o["inundation_depth_m"]).sum() * cell,
            "Peak speed (m/s)": r.v_max[ev].max(),
            "Peak hazard h*|v| (m2/s)": r.hazard_max[ev].max(),
            f"Area with hazard > {o['hazard_level_m2s']} m2/s (m2)": (r.hazard_max[ev] > o["hazard_level_m2s"]).sum() * cell,
            f"Area with hazard > {o['hazard_guideline_m2s']} m2/s (m2)": (r.hazard_max[ev] > o["hazard_guideline_m2s"]).sum() * cell,
            "Peak outflow (m3/s)": r.q_out[k],
            "Time to peak outflow (min)": r.t[k] / 60.0,
            "Outflow volume: gates, perimeter, pump (m3)": r.volumes["out"],
            "Infiltrated (m3)": r.volumes["infiltrated"],
            "Drained by canteen outlet (m3)": r.volumes.get("drained", 0.0),
            "Pumped out by the station (m3)": r.volumes.get("pumped", 0.0),
            "Peak pump discharge (m3/s)": float(r.q_pump.max()) if r.q_pump is not None else 0.0,
            "Surge inflow over the east perimeter (m3)": r.volumes.get("surge_in", 0.0),
            "Peak surge inflow (m3/s)": float(r.q_surge.max()) if r.q_surge is not None else 0.0,
            "Left on campus at end (m3)": r.volumes["stored"],
            "Mass-balance error (%)": r.mass_error_pct,
        }
    tab = pd.DataFrame(rows)
    base = tab["Baseline"]
    for k in [r for r in tab.index if r.startswith(("Peak depth outside", "Inundated", "Peak speed", "Peak hazard",
                                                    "Area with hazard", "Peak outflow", "Surge inflow over"))]:
        for name in [n for n in tab.columns if n != "Baseline"]:
            tab.loc[f"  change vs Baseline: {k.split(' (')[0].split(',')[0]}", name] = (
                100.0 * (tab.loc[k, name] - base[k]) / base[k] if base[k] else np.nan)
    return tab


def print_table(tab):
    with pd.option_context("display.float_format", lambda v: f"{v:,.4g}", "display.width", 160,
                           "display.max_colwidth", 70):
        print(tab.fillna("").to_string())


# ----------------------------------------------------------------------------
# Maps and hydrographs
# ----------------------------------------------------------------------------
def _extent(c):
    return [0.0, c.z.shape[1] * c.dx, c.z.shape[0] * c.dy, 0.0]


def _base_axes(ax, c):
    ax.imshow(np.ma.masked_where(~c.masks["building"], np.ones(c.z.shape)), cmap=ListedColormap([VIZ["bldg"]]),
              extent=_extent(c), interpolation="nearest", zorder=3)
    ax.set_xlabel("east (m)"); ax.set_ylabel("south (m)")
    ax.set_xlim(0, c.z.shape[1] * c.dx); ax.set_ylim(c.z.shape[0] * c.dy, 0)


def _outline(ax, mask, c, color):
    if mask.any():
        ax.contour((np.arange(mask.shape[1]) + 0.5) * c.dx * np.ones(mask.shape),
                   (np.arange(mask.shape[0])[:, None] + 0.5) * c.dy * np.ones(mask.shape),
                   mask.astype(float), levels=[0.5], colors=color, linewidths=1.2, zorder=4)


def _field(c, A):
    return np.ma.masked_where(~c.domain, A)


def _mark_sites(ax, c, name, scen):
    _outline(ax, scen[name]["levee"], c, VIZ["ink"])
    _outline(ax, scen[name]["basin"], c, VIZ["ink"])
    ii, jj = np.nonzero(scen[name]["pump"])                                  # pumping station: triangle at the pump cell
    if ii.size:
        ax.scatter((jj + 0.5) * c.dx, (ii + 0.5) * c.dy, marker="^", s=70, facecolor=VIZ["ink"],
                   edgecolor=VIZ["surface"], linewidths=1.0, zorder=6)


def _end_labels(ax, items, gap=0.075):
    """Direct labels at the right end of each curve, nudged apart (with a thin leader line) so they never collide."""
    y0, y1 = ax.get_ylim()
    items = sorted(items, key=lambda it: it[1])
    pos, lo = [], -np.inf
    for _, y, _ in items:
        lo = max(y, lo + gap * (y1 - y0))
        pos.append(lo)
    for (txt, y, x), yy in zip(items, pos):
        ax.annotate(txt, (x, y), xytext=(x + 0.035 * (ax.get_xlim()[1] - ax.get_xlim()[0]), yy), textcoords="data",
                    fontsize=8, color=VIZ["ink2"], va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=VIZ["muted"], lw=0.7, shrinkA=1, shrinkB=1))


def plot_maps(c, results, scen, out_dir=None, vec_stride=3, vec_floor=0.15, min_depth=0.03, label=None):
    """
    Five figures: (1) peak depth A and the differential depth B-A, C-A, D-A;  (2) differential peak-velocity
    vectors (arrows) over the speed change;  (3) hazard maps h*|v| for every scenario on one scale and (3b) their
    differences;  (4) outlet hydrographs.  Differences are scenario minus Baseline: red = more, blue = less.
    Levee crests and basin pits are outlined and left out of the difference maps (their own depth is
    the design, not a result).  Velocity differences are drawn only where BOTH runs have peak depth
    >= min_depth: speed is recorded only above the engine's 2 cm threshold, so a film that just
    crosses it in one run would otherwise show a fake +-0.5 m/s jump.
    `label` (e.g. the driver 'Surge + rain') is written above every figure.
    """
    apply_viz_style()
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    A = results["Baseline"]
    others = [n for n in results if n != "Baseline"]
    figs = {}

    # (1) depth: baseline absolute + differences
    foot = {n: scen[n]["levee"] | scen[n]["basin"] for n in others}
    dh = {n: np.ma.masked_where(~c.domain | foot[n], results[n].h_max - A.h_max) for n in others}
    lim = max(float(np.abs(d).max()) for d in dh.values()) or 1e-6
    fig, axs = plt.subplots(1, 1 + len(others), figsize=(5.4 * (1 + len(others)), 4.4), constrained_layout=True,
                            squeeze=False)
    axs = axs[0]
    im = axs[0].imshow(_field(c, A.h_max), cmap=CMAP_DEPTH, extent=_extent(c), vmin=0, interpolation="nearest")
    axs[0].set_title(f"A  Baseline - peak depth (max {A.h_max[c.domain].max():.3f} m)", loc="left")
    fig.colorbar(im, ax=axs[0], shrink=0.85, label="peak depth (m)")
    for a, n in zip(axs[1:], others):
        im = a.imshow(dh[n], cmap=CMAP_DIFF, extent=_extent(c), vmin=-lim, vmax=lim, interpolation="nearest")
        a.set_title(f"{n} minus Baseline - peak depth\n(blue = shallower, red = deeper)", loc="left")
        _mark_sites(a, c, n, scen)
        fig.colorbar(im, ax=a, shrink=0.85, label="change in peak depth (m)")
    for a in axs:
        _base_axes(a, c)
    if label:
        fig.suptitle(label, x=0.01, ha="left", fontsize=11, color=VIZ["ink2"])
    fig.savefig(f"{out_dir}/maps_depth.png", dpi=140, bbox_inches="tight"); figs["depth"] = fig

    # (2) differential peak-velocity vectors
    ok = {n: c.domain & (A.h_max >= min_depth) & (results[n].h_max >= min_depth) & ~foot[n] for n in others}
    dsp = {n: np.ma.masked_where(~ok[n], results[n].v_max - A.v_max) for n in others}
    lim_s = max(float(np.abs(d).max()) for d in dsp.values()) or 1e-6
    fig, axs = plt.subplots(1, len(others), figsize=(7.2 * len(others), 4.6), constrained_layout=True, squeeze=False)
    yy, xx = np.mgrid[0:c.z.shape[0], 0:c.z.shape[1]]
    for a, n in zip(axs[0], others):
        r = results[n]
        du, dv = r.ux_peak - A.ux_peak, r.uy_peak - A.uy_peak
        mag = np.where(ok[n], np.hypot(du, dv), 0.0)
        im = a.imshow(dsp[n], cmap=CMAP_DIFF, extent=_extent(c), vmin=-lim_s, vmax=lim_s, interpolation="nearest")
        pick = (mag >= vec_floor * mag.max()) & ok[n]
        pick &= (yy % vec_stride == 0) & (xx % vec_stride == 0)
        if pick.any():
            scale = mag.max() / (2.5 * vec_stride * c.dx)
            q = a.quiver((xx[pick] + 0.5) * c.dx, (yy[pick] + 0.5) * c.dy, du[pick], dv[pick], angles="xy",
                         scale_units="xy", scale=scale, width=0.0022, color=VIZ["ink"], zorder=5)
            a.quiverkey(q, 0.09, 0.90, mag.max(), f"{mag.max():.2f} m/s", labelpos="N",
                        coordinates="axes", fontproperties={"size": 8}, zorder=6)
        _mark_sites(a, c, n, scen); _base_axes(a, c)
        a.set_title(f"{n} minus Baseline: change in peak velocity\n(arrows: vector change; shaded: speed, blue = slower, red = faster)", loc="left")
        fig.colorbar(im, ax=a, shrink=0.85, label="change in peak speed (m/s)")
    if label:
        fig.suptitle(label, x=0.01, ha="left", fontsize=11, color=VIZ["ink2"])
    fig.savefig(f"{out_dir}/maps_velocity.png", dpi=140, bbox_inches="tight"); figs["velocity"] = fig

    # (3) hazard maps h*|v|, one shared scale
    vmax = max(float(r.hazard_max[c.domain].max()) for r in results.values()) or 1e-6
    names = list(results)
    fig, axs = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.4), constrained_layout=True, squeeze=False)
    for a, n in zip(axs[0], names):
        im = a.imshow(_field(c, results[n].hazard_max), cmap=CMAP_HEAT, extent=_extent(c), vmin=0, vmax=vmax,
                      interpolation="nearest")
        a.set_title(f"{n} - peak hazard (max {results[n].hazard_max[c.domain].max():.4f})", loc="left")
        _mark_sites(a, c, n, scen); _base_axes(a, c)
    fig.colorbar(im, ax=axs[0], shrink=0.85, label="hazard  h x |v|  (m2/s)")
    if label:
        fig.suptitle(label, x=0.01, ha="left", fontsize=11, color=VIZ["ink2"])
    fig.savefig(f"{out_dir}/maps_hazard.png", dpi=140, bbox_inches="tight"); figs["hazard"] = fig

    # (3b) hazard DIFFERENCE h*|v| (scenario minus Baseline): blue = less hazardous, red = more
    dz = {n: np.ma.masked_where(~c.domain | foot[n], results[n].hazard_max - A.hazard_max) for n in others}
    lim_z = max(float(np.abs(d).max()) for d in dz.values()) or 1e-6
    fig, axs = plt.subplots(1, len(others), figsize=(5.4 * len(others), 4.4), constrained_layout=True, squeeze=False)
    for a, n in zip(axs[0], others):
        im = a.imshow(dz[n], cmap=CMAP_DIFF, extent=_extent(c), vmin=-lim_z, vmax=lim_z, interpolation="nearest")
        a.set_title(f"{n} minus Baseline - peak hazard\n(blue = less hazardous, red = more)", loc="left")
        _mark_sites(a, c, n, scen); _base_axes(a, c)
    fig.colorbar(im, ax=axs[0], shrink=0.85, label="change in hazard  h x |v|  (m2/s)")
    if label:
        fig.suptitle(label, x=0.01, ha="left", fontsize=11, color=VIZ["ink2"])
    fig.savefig(f"{out_dir}/maps_hazard_diff.png", dpi=140, bbox_inches="tight"); figs["hazard_diff"] = fig

    # (4) outlet hydrographs + water left on the surface
    surge = any(r.q_surge is not None and r.q_surge.max() > 0 for r in results.values())
    fig, axs = plt.subplots(1, 3 if surge else 2, figsize=(17.5 if surge else 12, 3.9), constrained_layout=True)
    for n, r in reversed(list(results.items())):                      # Baseline drawn last and thin: it stays visible
        ls = "--" if n == "Seawall + Pump" else "-"                   # when a scenario changes almost nothing; dashes: the pump
        lw = 1.2 if n == "Baseline" else 2.4                          # scenario sits next to the seawall
        axs[0].plot(r.t / 60, r.q_out, color=VIZ["scen"][n], ls=ls, lw=lw, label=n, zorder=3 if n == "Baseline" else 2)
        axs[1].plot(r.t / 60, r.storage, color=VIZ["scen"][n], ls=ls, lw=lw, label=n, zorder=3 if n == "Baseline" else 2)
        if surge:
            axs[2].plot(r.t / 60, r.q_surge, color=VIZ["scen"][n], ls=ls, lw=lw, label=n, zorder=3 if n == "Baseline" else 2)
    _end_labels(axs[1], [(n, r.storage[-1], r.t[-1] / 60) for n, r in results.items()])
    axs[0].set_title("Total perimeter outflow: gates, fence, pump", loc="left"); axs[0].set_ylabel("m3/s")
    axs[1].set_title("Water stored on the campus surface", loc="left"); axs[1].set_ylabel("m3")
    if surge:
        axs[2].set_title("Surge inflow over the east perimeter", loc="left"); axs[2].set_ylabel("m3/s")
    for a in axs:
        a.set_xlabel("time (min)"); a.yaxis.grid(True); a.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    axs[0].legend(h[::-1], l[::-1], loc="upper right")                # legend in scenario order A, B, C, D
    if label:
        fig.suptitle(label, x=0.01, ha="left", fontsize=11, color=VIZ["ink2"])
    fig.savefig(f"{out_dir}/scenario_hydrographs.png", dpi=140, bbox_inches="tight"); figs["hydro"] = fig
    return figs


def plot_surge_forcing(c, scen, t, level, out_dir=None, label="Storm-surge forcing"):
    """Sea level z_surge(t) against the east-perimeter crests of the Baseline fence and the Eastern Seawall (m above the mean east ground)."""
    apply_viz_style()
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    east = east_perimeter_cells(c)                                      # the cells the surge attacks (Block 3)
    g0 = float(c.z[east].mean())                                          # mean east ground elevation (datum of the plot)
    fence = float(np.nanmean(c.crest["E"][east])) - g0
    wall_crest = scen["Eastern Seawall"]["crest"]
    wall = (float(np.nanmean(wall_crest["E"][east])) if wall_crest is not None else float(np.nanmean(c.crest["E"][east]))) - g0
    fig, ax = plt.subplots(figsize=(7.4, 3.9), constrained_layout=True)
    m = np.asarray(level) - g0
    tm = np.asarray(t) / 60.0
    ax.fill_between(tm, np.minimum(m, wall), m, where=m > wall, color=VIZ["scen"]["Eastern Seawall"], alpha=0.25, lw=0)
    ax.plot(tm, m, color=VIZ["ink"], lw=2.2)
    for y, name in ((fence, "Baseline fence crest"), (wall, "Eastern Seawall crest")):
        col = VIZ["scen"]["Baseline" if name.startswith("Baseline") else "Eastern Seawall"]
        ax.axhline(y, color=col, lw=1.6, ls="-")
        ax.annotate(f"{name}  +{y:.2f} m", (tm[-1], y), xytext=(-4, 5), textcoords="offset points", ha="right", fontsize=8, color=VIZ["ink2"])
    ax.axhline(0.0, color=VIZ["axis"], lw=1.0)
    ax.annotate("mean east ground", (tm[-1], 0.0), xytext=(-4, 5), textcoords="offset points", ha="right", fontsize=8, color=VIZ["muted"])
    ax.annotate("sea level  z_surge(t)", (tm[int(np.argmax(m))], m.max()), xytext=(8, -2), textcoords="offset points", fontsize=8, color=VIZ["ink2"])
    ax.set_xlabel("time (min)"); ax.set_ylabel("height above mean east ground (m)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title(label + "  (shaded: overtopping of the seawall)", loc="left")
    fig.savefig(f"{out_dir}/surge_forcing.png", dpi=140, bbox_inches="tight")
    return fig


def export_outputs(c, results, scen, tab, out_dir=None):
    """Table-view twins of every figure: the numbers behind each map and curve."""
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    tab.to_csv(f"{out_dir}/scenario_comparison.csv")
    t = results["Baseline"].t
    hyd = {"time_min": t / 60.0}
    for n, r in results.items():
        hyd[f"{n} outflow m3/s"] = r.q_out
        hyd[f"{n} stored m3"] = r.storage
        for g, q in r.q_gates.items():
            hyd[f"{n} {g} m3/s"] = q
        if r.q_pump is not None and r.q_pump.max() > 0:
            hyd[f"{n} pump m3/s"] = r.q_pump
        if r.q_surge is not None and r.q_surge.max() > 0:
            hyd[f"{n} surge inflow m3/s"] = r.q_surge
    lv = results["Baseline"].surge_level
    if lv is not None and np.isfinite(lv).any():
        hyd["sea level z_surge m"] = lv
    pd.DataFrame(hyd).round(6).to_csv(f"{out_dir}/scenario_hydrographs.csv", index=False)
    np.savez_compressed(f"{out_dir}/scenario_fields.npz", **{
        f"{n.replace(' ', '_')}_{k}": getattr(r, k) for n, r in results.items()
        for k in ("h_max", "v_max", "hazard_max", "ux_peak", "uy_peak", "h_final")},
        levee_mask=scen["Eastern Seawall"]["levee"], basin_mask=scen["Retention Basins"]["basin"],
        pump_mask=scen["Seawall + Pump"]["pump"])
    return out_dir


def run_phase4(c, run_fn, params, gauge=None, t_end=3600.0, opts=None, plot=True):
    """RAIN-ONLY convenience driver: Baseline -> siting -> scenarios B, C and D -> table -> figures -> CSV/NPZ.
    `params` = cal.params.  The surge driver and the two-driver matrix live in Block 5 (run_dual_hazard)."""
    print("   Scenario A (Baseline)")
    base = run_fn(gauge=gauge, t_end=t_end, **params)
    scen = build_scenarios(c, base, opts)
    for k, what in (("Eastern Seawall", "segments (r0, r1, c0, c1)"), ("Retention Basins", "sites (r0, r1, c0, c1)"),
                    ("Seawall + Pump", "pump (row, col, Q m3/s)")):
        print(f"   {k}: {what} = {scen[k]['sites']}")
    results = run_scenarios(c, run_fn, scen, gauge=gauge, t_end=t_end, done={"Baseline": base}, **params)
    tab = comparison_table(c, results, scen)
    print_table(tab)
    if plot:
        plot_maps(c, results, scen)
    export_outputs(c, results, scen, tab)
    return {"scenarios": scen, "results": results, "table": tab}
# =============================================================================
# Block 4c (v2): Real-data forcing
#   A  PAGASA Iba official RIDF table -> design-storm depth -> Alternating Block hyetograph -> rain_fn
#   B  Subic tide gauge: raw RLR levels -> MSL = 0.0 m, tide + typhoon surge offshore level (surge 0.6-1.4 m sweep)
#   C  Ground elevation above MSL: the placeholder cases for the sensitivity sweep (the loop itself is in Block 5)
# (paste AFTER Block 4b and BEFORE Block 5; replaces the earlier Block 4c)
# =============================================================================
"""
RAIN  i(T, D) = (a - b ln[-ln(1 - 1/T)]) / (D + K)^N          PAGASA Iba RIDF, i in mm/h
        a, b, K, N are recovered from the official table by fit_ridf() (it reproduces all 55 entries to < 1e-5)
        depth P(D) = i * D / 60  ->  Alternating Block hyetograph (24 h)  ->  central window for the CA run  ->  rain_fn(t) in m/s
SEA   everything offshore is expressed about local mean sea level, MSL = 0.0 m:
        level(t) = baseline + tide(t) + surge(t) + setup                 (offshore_water_level)
        gauge data: level_m = (RLR_mm - station_offset_mm) / 1000        (harmonize_to_msl)
      and is tied to the campus DEM by ONE number, the ground elevation above MSL (GROUND_ELEV_MSL, Block 5):
        z_msl = mean east-perimeter ground - ground_above_msl_m ;   z_sea(t) = z_msl + level(t)     (make_sea_level_fn)
"""
import re
import tempfile
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace

from scipy.optimize import minimize

# ============================================================================
# A. RAINFALL: PAGASA Iba rainfall intensity-duration-frequency (RIDF)
# ============================================================================
IDF_STATION = {"name": "Iba, Zambales (PAGASA synoptic)", "id": 324, "lat": 15 + 19 / 60 + 34 / 3600,
               "lon": 119 + 58 / 60 + 4 / 3600, "elev_m": 5.5}

# ---- A1. the official table: rainfall intensity (mm/h), rows = return period T (yr), columns = duration D -------------
RIDF_T_YR = (2, 5, 10, 15, 20, 25, 30, 50, 75, 100, 200)
RIDF_D = (1, 3, 6, 12, 24)
RIDF_IBA_TABLE = pd.DataFrame(
    [[391.7673, 235.9332, 171.3301, 124.4165, 90.3489],
     [497.1139, 299.3758, 217.4009, 157.8723, 114.6438],
     [566.8625, 341.3804, 247.9038, 180.0229, 130.7291],
     [606.2141, 365.0790, 265.1132, 192.5201, 139.8043],
     [633.7671, 381.6722, 277.1629, 201.2703, 146.1585],
     [654.9901, 394.4533, 286.4443, 208.0102, 151.0530],
     [672.2556, 404.8511, 293.9949, 213.4934, 155.0347],
     [720.3682, 433.8258, 315.0358, 228.7728, 166.1304],
     [758.3684, 456.7106, 331.6543, 240.8409, 174.8939],
     [785.2635, 472.9075, 343.4162, 249.3821, 181.0964],
     [849.9220, 511.8467, 371.6931, 269.9162, 196.0079]],
    index=pd.Index(RIDF_T_YR, name="T_yr"), columns=pd.Index(RIDF_D, name="D"))

# UNIT OF D.  The formula printed with the table says "D - duration (mins)", and the table is exactly that formula evaluated at
# D = 1, 3, 6, 12, 24 minutes.  Read as HOURS the table implies 2,168 mm (2-yr) to 4,704 mm (200-yr) in 24 h, which is
# impossible (Iba's record 24-h rainfall is 623.7 mm, PAGASA climatological extremes, 21 Sep 1935; the world record is ~1.8 m).
RIDF_D_UNIT = "min"                   # "min" (default, plausible) | "h" (refused by design_storm unless allow_implausible)
RIDF_T_RANGE = (2.0, 200.0)           # return periods covered by the table
IBA_RECORD_24H_MM = 623.7             # greatest daily rainfall at Iba (PAGASA), used only as a plausibility yardstick
RIDF_MAX_24H_MM = 2.0 * IBA_RECORD_24H_MM


def _gumbel_y(T):
    """Gumbel reduced variate  -ln(-ln(1 - 1/T))  (the formula's  - ln[-ln(1 - 1/T)] term)."""
    return -np.log(-np.log(1.0 - 1.0 / np.asarray(T, float)))


@dataclass
class RidfParams:
    a: float
    b: float
    K: float
    N: float
    max_rel_err: float       # largest |model / table - 1| over the table
    rms_rel_err: float


def fit_ridf(table=None):
    """Recover a, b, K, N of  i = (a + b*y_T) / (D + K)^N  from an intensity table (K >= 0).  For fixed (K, N) the model is linear in
    (a, b), so only (K, N) are searched (Nelder-Mead); the objective is the sum of squared RELATIVE errors."""
    table = RIDF_IBA_TABLE if table is None else table
    T, D, I = table.index.to_numpy(float), table.columns.to_numpy(float), table.to_numpy(float)
    y = _gumbel_y(T)

    def design(K, N):
        g = (D[None, :] + K) ** (-N)
        A = np.column_stack([(g / I).ravel(), (g * y[:, None] / I).ravel()])
        ab = np.linalg.lstsq(A, np.ones(A.shape[0]), rcond=None)[0]
        return ab, A @ ab - 1.0

    sol = minimize(lambda p: float(np.sum(design(p[0] ** 2, p[1])[1] ** 2)), x0=[1.0, 0.5], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-20, "maxiter": 5000})
    K, N = float(sol.x[0] ** 2), float(sol.x[1])
    (a, b), rel = design(K, N)
    return RidfParams(float(a), float(b), K, N, float(np.abs(rel).max()), float(np.sqrt(np.mean(rel ** 2))))


RIDF_IBA = fit_ridf()


def _d_table_units(D_min, d_unit):
    """Duration in minutes -> duration in the unit the table / formula uses."""
    unit = RIDF_D_UNIT if d_unit is None else d_unit
    if unit not in ("min", "h"):
        raise ValueError("d_unit must be 'min' or 'h'")
    return np.asarray(D_min, float) / (60.0 if unit == "h" else 1.0)


def _check_T(T):
    if np.any(np.asarray(T, float) < RIDF_T_RANGE[0] - 1e-9) or np.any(np.asarray(T, float) > RIDF_T_RANGE[1] + 1e-9):
        raise ValueError(f"return period {T} yr is outside the tabulated range {RIDF_T_RANGE[0]:g}-{RIDF_T_RANGE[1]:g} yr")


# ---- A2. intensity and depth ---------------------------------------------------------------------------------------------
def ridf_intensity(T, D_min, d_unit=None, params=None):
    """Rainfall intensity (mm/h) for return period T (yr, 2-200) and duration D_min (minutes), from the official formula."""
    P = RIDF_IBA if params is None else params
    _check_T(T)
    return (P.a + P.b * _gumbel_y(T)) / (_d_table_units(D_min, d_unit) + P.K) ** P.N


def ridf_depth_mm(T, D_min, d_unit=None, params=None):
    """Design rainfall depth (mm) in D_min minutes: P = i * D / 60."""
    return ridf_intensity(T, D_min, d_unit, params) * np.asarray(D_min, float) / 60.0


def ridf_table_lookup(T, D_min, d_unit=None, table=None):
    """Intensity (mm/h) read straight from the official TABLE: exact at a tabulated (T, D), log-log bilinear between entries
    (approximate in T: the formula is exact), refused outside the table (extrapolation is what ridf_intensity() is for)."""
    table = RIDF_IBA_TABLE if table is None else table
    Ts, Ds = table.index.to_numpy(float), table.columns.to_numpy(float)
    Dt = float(_d_table_units(D_min, d_unit))
    if not (Ts[0] <= T <= Ts[-1]) or not (Ds[0] - 1e-9 <= Dt <= Ds[-1] + 1e-9):
        raise ValueError(f"(T = {T} yr, D = {Dt:g}) is outside the table (T {Ts[0]:g}-{Ts[-1]:g} yr, D {Ds[0]:g}-{Ds[-1]:g})")
    L = np.log(table.to_numpy(float))
    row = np.array([np.interp(np.log(Dt), np.log(Ds), L[k]) for k in range(len(Ts))])
    return float(np.exp(np.interp(np.log(T), np.log(Ts), row)))


def ridf_depth_table(T_yr=(2, 5, 10, 25, 50, 100), D_min=(10, 30, 60, 180, 360, 720, 1440), d_unit=None):
    """Design depth (mm) for a set of return periods and durations (minutes): the 'storm depth extractor'."""
    return pd.DataFrame({f"{d:g} min": [float(ridf_depth_mm(T, d, d_unit)) for T in T_yr] for d in D_min},
                        index=pd.Index(T_yr, name="T_yr")).round(1)


def ridf_unit_check(T_yr=(2, 25, 100, 200), verbose=True):
    """24-h depth implied by each reading of the unit of D, against the Iba record.  Returns a DataFrame."""
    rows = []
    for unit in ("min", "h"):
        for T in T_yr:
            d1, d24 = float(ridf_depth_mm(T, 60.0, unit)), float(ridf_depth_mm(T, 1440.0, unit))
            rows.append({"D_unit": unit, "T_yr": T, "depth_1h_mm": round(d1), "depth_24h_mm": round(d24),
                         "x_Iba_record": round(d24 / IBA_RECORD_24H_MM, 2), "plausible": d24 <= RIDF_MAX_24H_MM})
    df = pd.DataFrame(rows)
    if verbose:
        m, h = df[(df.D_unit == "min") & (df.T_yr == df.T_yr.max())].iloc[0], df[(df.D_unit == "h") & (df.T_yr == df.T_yr.min())].iloc[0]
        print(f"   RIDF unit check: D read as MINUTES (the printed formula) -> {m.T_yr:g}-yr 24-h depth {m.depth_24h_mm:.0f} mm "
              f"({m.x_Iba_record:.2f} x the Iba record of {IBA_RECORD_24H_MM:g} mm); read as HOURS -> {h.T_yr:g}-yr "
              f"{h.depth_24h_mm:.0f} mm ({h.x_Iba_record:.1f} x the record: impossible).")
    return df


# ---- A3. the earlier A/(C+t)^b coefficients (kept as an alternative source and for comparison) ----------------------------
IDF_COEFFS = {2: (4471.45, 14.83, 0.92), 5: (7333.60, 6.41, 0.96), 10: (10115.33, 6.09, 0.98),     # (A, C, b): i[mm/h] = A/(C+t[min])^b
              25: (13013.41, 6.09, 0.99), 50: (12494.34, 6.09, 0.98), 100: (14708.26, 6.09, 0.99)}
IDF_VALID_MIN = (60.0, 1440.0)


def idf_intensity(T, t_min, coeffs=None):
    """Earlier A/(C+t)^b equation; T between tabulated return periods is interpolated in log(i)-log(T)."""
    coeffs = {float(k): v for k, v in (IDF_COEFFS if coeffs is None else coeffs).items()}
    t = np.asarray(t_min, float)
    Ts = np.array(sorted(coeffs))
    if not (Ts[0] <= T <= Ts[-1]):
        raise ValueError(f"return period {T} yr is outside the tabulated range {Ts[0]:g}-{Ts[-1]:g} yr")
    one = lambda Tk: coeffs[float(Tk)][0] / (coeffs[float(Tk)][1] + t) ** coeffs[float(Tk)][2]
    if float(T) in coeffs:
        return one(T)
    k = int(np.searchsorted(Ts, T))
    w = np.log(T / Ts[k - 1]) / np.log(Ts[k] / Ts[k - 1])
    return np.exp((1.0 - w) * np.log(one(Ts[k - 1])) + w * np.log(one(Ts[k])))


def idf_depth_mm(T, t_min, coeffs=None):
    t = np.asarray(t_min, float)
    return idf_intensity(T, t, coeffs) * t / 60.0


def compare_rain_sources(T_yr=(2, 10, 25, 100)):
    """1-h and 24-h design depth (mm): official RIDF formula (D in minutes) against the earlier A/C/b coefficients and the record."""
    rows = []
    for T in T_yr:
        rows.append({"T_yr": T, "RIDF_1h_mm": round(float(ridf_depth_mm(T, 60)), 1), "ABC_1h_mm": round(float(idf_depth_mm(T, 60)), 1),
                     "RIDF_24h_mm": round(float(ridf_depth_mm(T, 1440)), 1), "ABC_24h_mm": round(float(idf_depth_mm(T, 1440)), 1),
                     "Iba_record_24h_mm": IBA_RECORD_24H_MM})
    return pd.DataFrame(rows)


# ---- A4. Alternating Block Method ----------------------------------------------------------------------------------------
@dataclass
class Hyetograph:
    t_edges_s: np.ndarray                    # block edges (s), length n + 1
    i_mm_h: np.ndarray                       # block intensity (mm/h), length n
    T_yr: float
    dt_min: float
    meta: dict = field(default_factory=dict)

    @property
    def depth_mm(self):
        return float(np.sum(self.i_mm_h * np.diff(self.t_edges_s) / 3600.0))

    @property
    def duration_s(self):
        return float(self.t_edges_s[-1])

    @property
    def peak_index(self):
        return int(np.argmax(self.i_mm_h))

    @property
    def peak_time_s(self):                   # middle of the peak block
        k = self.peak_index
        return float(0.5 * (self.t_edges_s[k] + self.t_edges_s[k + 1]))


def alternating_block_hyetograph(T, duration_min=1440.0, dt_min=10.0, peak_frac=0.5, depth_fn=None, label=None, quiet=False):
    """
    Alternating Block Method.  P(k*dt) = design depth for duration k*dt (depth_fn(T, minutes); default = the official RIDF);
    the increments are sorted, the largest goes to the block at `peak_frac` of the storm, the next to its right, the next to its
    left, and so on outward.  The storm depth equals the design depth of the whole duration and the k central blocks hold the
    design depth of k*dt.
    """
    depth_fn = ridf_depth_mm if depth_fn is None else depth_fn
    n = int(round(duration_min / dt_min))
    if n < 1 or abs(n * dt_min - duration_min) > 1e-9:
        raise ValueError("duration_min must be a whole number of dt_min blocks")
    if not quiet and depth_fn is idf_depth_mm and (dt_min < IDF_VALID_MIN[0] or duration_min > IDF_VALID_MIN[1] + 1e-9):
        print(f"   WARNING: dt_min = {dt_min:g} min is shorter than the stated validity range (1-24 h) of the A/C/b equation.")
    P = np.asarray(depth_fn(T, dt_min * np.arange(1, n + 1)), float)
    dP = np.diff(P, prepend=0.0)
    if (dP <= 0).any():
        raise ValueError("the design depth does not increase with duration")
    p0 = int(np.clip(np.floor(peak_frac * n), 0, n - 1))
    pos, k = [p0], 1
    while len(pos) < n:
        for s in (1, -1):
            if 0 <= p0 + s * k < n:
                pos.append(p0 + s * k)
        k += 1
    depth = np.empty(n)
    depth[pos] = np.sort(dP)[::-1]
    hy = Hyetograph(dt_min * 60.0 * np.arange(n + 1), depth / (dt_min / 60.0), float(T), float(dt_min),
                    {"design_depth_mm": float(P[-1]), "peak_frac": peak_frac, "station": IDF_STATION["name"],
                     "depth_source": label or ("PAGASA Iba RIDF" if depth_fn is ridf_depth_mm else "design depth function")})
    assert abs(hy.depth_mm - P[-1]) < 1e-9 * max(P[-1], 1.0), "ABM depth does not close"
    return hy


def window_hyetograph(hy, window_min):
    """Central window of the storm (peak block in the middle) for the CA run; records what was dropped."""
    n = len(hy.i_mm_h)
    nb = int(round(window_min / hy.dt_min))
    if nb >= n:
        return hy
    nb = max(nb, 1)
    i0 = int(np.clip(hy.peak_index - nb // 2, 0, n - nb))
    e = hy.t_edges_s[i0:i0 + nb + 1] - hy.t_edges_s[i0]
    dep = hy.i_mm_h * np.diff(hy.t_edges_s) / 3600.0
    meta = {**hy.meta, "window_min": nb * hy.dt_min, "full_depth_mm": hy.depth_mm, "start_index": i0,
            "dropped_before_mm": float(dep[:i0].sum()), "dropped_after_mm": float(dep[i0 + nb:].sum())}
    return Hyetograph(e, hy.i_mm_h[i0:i0 + nb].copy(), hy.T_yr, hy.dt_min, meta)


def hyetograph_rain_fn(hy):
    """rain_fn(t) -> m/s, piecewise constant per block, 0 outside the storm: plugs into make_runner()."""
    edges, vals = hy.t_edges_s, hy.i_mm_h * MM_HR_TO_M_S

    def rain(t):
        k = int(np.searchsorted(edges, t, side="right")) - 1
        return float(vals[k]) if 0 <= k < len(vals) else 0.0
    return rain


def design_storm(cfg):
    """
    cfg = RUN['rain']  ->  (full 24-h storm, windowed storm used by the CA run).
      source "pagasa_ridf"  the official Iba RIDF table/formula (D in cfg['d_unit'], default minutes)
      source "pagasa_idf"   the earlier A/(C+t)^b coefficients
    The return period is any value in 2-200 yr (the formula needs no interpolation between the tabulated periods).
    """
    src, T = cfg.get("source", "pagasa_ridf"), cfg["return_period_yr"]
    if src == "pagasa_ridf":
        unit = cfg.get("d_unit", RIDF_D_UNIT)
        d24 = float(ridf_depth_mm(T, 1440.0, d_unit=unit))
        if d24 > RIDF_MAX_24H_MM and not cfg.get("allow_implausible", False):
            raise ValueError(f"with D in '{unit}' the {T:g}-yr 24-h depth is {d24:.0f} mm, {d24 / IBA_RECORD_24H_MM:.1f} x the Iba record "
                             f"({IBA_RECORD_24H_MM:g} mm): the unit of D must be minutes (set allow_implausible=True to override)")
        fn = lambda T_, t_: ridf_depth_mm(T_, t_, d_unit=unit)
        label = f"PAGASA Iba RIDF (D in {unit})"
    elif src == "pagasa_idf":
        fn, label = idf_depth_mm, "PAGASA Iba A/(C+t)^b"
    else:
        raise ValueError(f"unknown rain source {src!r}")
    full = alternating_block_hyetograph(T, cfg["duration_min"], cfg["dt_min"], cfg.get("peak_frac", 0.5), depth_fn=fn, label=label)
    win = window_hyetograph(full, cfg["window_min"]) if cfg.get("window_min") else full
    return full, win


def hyetograph_table(hy):
    dt = np.diff(hy.t_edges_s)
    dep = hy.i_mm_h * dt / 3600.0
    return pd.DataFrame({"start_min": hy.t_edges_s[:-1] / 60.0, "end_min": hy.t_edges_s[1:] / 60.0,
                         "intensity_mm_h": hy.i_mm_h, "depth_mm": dep, "cumulative_mm": np.cumsum(dep)}).round(3)


def plot_hyetograph(full, win=None, path=None):
    """Design hyetograph (mm/h); the part simulated by the CA model is highlighted."""
    apply_viz_style()
    fig, ax = plt.subplots(figsize=(7.4, 3.6), constrained_layout=True)
    w = full.dt_min / 60.0
    lw = 1.2 if full.dt_min >= 30 else 0.0
    th = full.t_edges_s[:-1] / 3600.0
    ax.bar(th, full.i_mm_h, width=w, align="edge", color=VIZ["axis"], edgecolor=VIZ["surface"], linewidth=lw)
    if win is not None and win is not full:
        i0, nb = win.meta["start_index"], len(win.i_mm_h)
        ax.bar(th[i0:i0 + nb], win.i_mm_h, width=w, align="edge", color=VIZ["scen"]["Baseline"], edgecolor=VIZ["surface"], linewidth=lw)
        ax.annotate("simulated window", (th[i0 + nb // 2] + w / 2, win.i_mm_h.max()), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=VIZ["ink2"])
    ax.set_xlabel("time (h)"); ax.set_ylabel("rain intensity (mm/h)")
    ax.set_xlim(0, full.t_edges_s[-1] / 3600.0); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_ylim(0, full.i_mm_h.max() * 1.15)
    ax.set_title(f"PAGASA Iba {full.T_yr:g}-yr design storm: {full.depth_mm:.0f} mm in {full.t_edges_s[-1] / 3600:g} h, "
                 f"peak {full.i_mm_h.max():.0f} mm/h (Alternating Block, {full.dt_min:g}-min blocks)", loc="left", fontsize=9)
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


# ============================================================================
# B. SEA LEVEL: Subic (NAMRIA tide gauge, PSMSL 2176 / UHSLC 382) - RLR -> MSL, tide + typhoon surge
# ============================================================================
SEA_STATION = {"name": "Subic, Zambales (NAMRIA)", "psmsl_id": 2176, "uhslc_id": 382, "lat": 14.766667, "lon": 120.25,
               "rlr_nominal_offset_mm": 7000.0,         # PSMSL convention: the RLR datum lies ~7000 mm below mean sea level
               "bm4_above_tso2007_m": 34.558}           # benchmark of the station (not used for the campus: ~115 km away)
RLR_NOMINAL_OFFSET_MM = SEA_STATION["rlr_nominal_offset_mm"]
# Raw PSMSL values (6700-7200 mm) are RLR values, NOT heights above sea level: they sit ~7 m above the RLR datum, which itself is
# defined ~7 m BELOW mean sea level.  Only after subtracting the station offset do they mean "x m about MSL".
SUBIC_ANNUAL_RLR_MM = {2011: 6955, 2012: 6977, 2013: 6818, 2014: 6797, 2015: 6873,       # read off the annual plot (+/- 5 mm):
                       2016: 6897, 2017: 6944, 2018: 7002, 2019: 7011, 2020: 7043}       # replace by the PSMSL file
SUBIC_MONTHLY_RLR_MM = (6650, 7190)          # lowest / highest monthly mean read off the monthly plot (2011-2021)

TIDE_SPEED_DEG_H = {"M2": 28.9841042, "S2": 30.0, "N2": 28.4397295, "K2": 30.0821373,
                    "K1": 15.0410686, "O1": 13.9430356, "P1": 14.9589314, "Q1": 13.3986609}
# >>> DEMO <<< mixed, mainly diurnal tide of a plausible size for the west Luzon coast.  All constituents are in phase at the
# epoch, so the highest water of the cycle is about the sum of the amplitudes (0.75 m, a highest-astronomical-tide level).
# Replace by fit_tide() on the UHSLC 382 hourly record.
TIDE_DEMO = {"epoch": pd.Timestamp("2026-09-01 00:00"), "mean_m": 0.0,
             "const": {"K1": (0.22, 0.0), "O1": (0.19, 0.0), "M2": (0.14, 0.0), "S2": (0.05, 0.0),
                       "P1": (0.07, 0.0), "N2": (0.03, 0.0), "Q1": (0.04, 0.0), "K2": (0.01, 0.0)}}

SURGE_SWEEP_M = (0.6, 0.8, 1.0, 1.2, 1.4)    # peak typhoon storm-surge heights above the tide to sweep (m)

SEA_DEFAULTS = {
    "source": "synthetic",            # "synthetic": baseline + tide + surge pulse | "record": a real gauge event window
    "ground_above_msl_m": 1.0,        # >>> SURVEY <<< mean east-perimeter ground above local mean sea level (m)  (Block 5: GROUND_ELEV_MSL)
    "station_offset_mm": "epoch_mean",# RLR -> MSL offset subtracted from the PSMSL values: "epoch_mean" | "rlr" (7000 mm) | a number (mm)
    "ref_years": None,                # (first, last) year of the epoch whose mean is MSL; None = the whole PSMSL record
    "msl_baseline": "mean",           # level of the monthly/annual mean sea level ABOUT MSL: "mean" (= 0.0 m) | "highest_month" |
                                      #   "typhoon_season" | "highest_year" | "latest_year" | a number (m)
    "psmsl_monthly_file": None,       # PSMSL 2176 monthly .rlrdata (optional; without it the plot-derived values are used)
    "psmsl_annual_file": None,
    "slr_allowance_m": 0.0,           # extra mean-sea-level rise (m) for a future scenario
    "tide": "demo",                   # "demo" | "fit" (fit_tide on hourly_file) | "none"
    "hourly_file": None, "hourly_columns": "ymdh", "hourly_unit": "mm",     # UHSLC hourly record (times are UTC)
    "hourly_offset_mm": "epoch_mean", # same convention for the hourly record
    "tide_start": "2026-09-01 00:00", # UTC clock time of t = 0 of the run (only matters when align_high_tide is False)
    "align_high_tide": "spring",      # "spring": the highest tide of a +/-15-day cycle falls on the surge peak (conservative) |
                                      # "nearest": the nearest tide crest | False: the clock time tide_start decides
    "surge_peak_m": 1.0,              # >>> peak typhoon storm surge above the astronomical tide (m); sweep SURGE_SWEEP_M = 0.6 ... 1.4
    "surge_rise_s": 10800.0, "surge_fall_s": 10800.0,
    "surge_peak_offset_min": 0.0,     # surge peak relative to the rain peak (min); 0 = coincident
    "target_peak_stage_m": None,      # if set: solve the surge height so the peak sea level is this high above the mean east ground
    "wave_setup_m": 0.0,              # optional wave set-up added to the whole event (m)
    "site_amp_scale": 1.0, "site_lag_s": 0.0,   # Subic -> campus transfer of the tide (amplitude factor, delay in s)
    "event_start": None, "event_hours": 24.0,   # "record" mode: UTC start of the event window cut from hourly_file
}


# ---- B1. RLR datum harmonisation: raw gauge level (mm) -> metres about MSL (MSL = 0.0 m) -----------------------------------
def harmonize_to_msl(level_mm, offset_mm="epoch_mean", ref=None):
    """
    Raw gauge water level (mm, in the gauge's own datum: PSMSL RLR, UHSLC station datum, tide-staff zero ...) -> metres about
    local mean sea level, i.e. MSL = 0.0 m.   level_m = (level_mm - station offset) / 1000
        offset_mm = "epoch_mean"  the station offset is the mean of the reference epoch (`ref`: boolean mask of the same series;
                                  default = the whole series), so the MSL of that epoch is EXACTLY 0.0 m   <- default
                  = "rlr"         the nominal PSMSL RLR offset, 7000 mm; the epoch MSL then lands near (not at) 0.0 m
                  = a number      that offset in mm (e.g. from the station's datum sheet)
    Returns (level_m, info); level_m keeps the type of the input (a Series keeps its index).
    """
    is_s = isinstance(level_mm, pd.Series)
    s = level_mm.astype(float) if is_s else pd.Series(np.asarray(level_mm, float))
    sel = s if ref is None else s[np.asarray(ref, bool)]
    if not np.isfinite(sel.to_numpy()).any():
        raise ValueError("no finite values in the reference epoch")
    if isinstance(offset_mm, str):
        if offset_mm == "epoch_mean":
            off = float(sel.mean())
        elif offset_mm == "rlr":
            off = RLR_NOMINAL_OFFSET_MM
        else:
            raise ValueError("offset_mm must be 'epoch_mean', 'rlr' or a number of mm")
        mode = offset_mm
    else:
        off, mode = float(offset_mm), "user value"
    lv = (s - off) / 1000.0
    sel_m = lv if ref is None else lv[np.asarray(ref, bool)]
    info = {"mode": mode, "offset_mm": off, "epoch_msl_m": float(sel_m.mean()), "n_ref": int(np.isfinite(sel_m.to_numpy()).sum())}
    return (lv if is_s else lv.to_numpy()), info


def load_psmsl(path_or_text, kind="monthly", offset_mm="epoch_mean", ref_years=None):
    """PSMSL .rlrdata: semicolon-separated.  monthly: year+(month-0.5)/12; RLR mm; missing days; flag.  annual: year; RLR mm; N/Y; flag.
    -99999 = missing.  Returns t_year, year, month, rlr_mm and level_msl_m (m about MSL after subtracting the station offset;
    anom_m is the same column under its old name).  The datum used is in df.attrs['datum']."""
    text = open(path_or_text).read() if os.path.exists(str(path_or_text)) else str(path_or_text)
    rows = []
    for line in text.splitlines():
        f = [s for s in re.split(r"[;,\s]+", line.strip()) if s]
        try:
            x, v = float(f[0]), float(f[1])
        except (ValueError, IndexError):
            continue
        if v > -9999:
            rows.append((x, v))
    if not rows:
        raise ValueError("no numeric rows found: expected PSMSL lines such as '2011.0417; 6892; 0; 000'")
    df = pd.DataFrame(rows, columns=["t_year", "rlr_mm"])
    df["year"] = np.floor(df.t_year + 1e-6).astype(int) if kind == "monthly" else df.t_year.round().astype(int)
    df["month"] = np.clip(np.round((df.t_year - df.year) * 12 + 0.5).astype(int), 1, 12) if kind == "monthly" else 0
    ref = None if ref_years is None else df.year.between(ref_years[0], ref_years[1]).to_numpy()
    df["level_msl_m"], info = harmonize_to_msl(df.rlr_mm, offset_mm, ref)
    df["anom_m"] = df.level_msl_m
    df.attrs["datum"] = info
    return df


def psmsl_fallback(offset_mm="epoch_mean", ref_years=None):
    """The ten annual means read off the Subic plot, as a PSMSL-style table (same datum handling as load_psmsl)."""
    y = np.array(sorted(SUBIC_ANNUAL_RLR_MM))
    df = pd.DataFrame({"t_year": y, "rlr_mm": [float(SUBIC_ANNUAL_RLR_MM[k]) for k in y], "year": y, "month": 0})
    ref = None if ref_years is None else df.year.between(ref_years[0], ref_years[1]).to_numpy()
    df["level_msl_m"], info = harmonize_to_msl(df.rlr_mm, offset_mm, ref)
    df["anom_m"] = df.level_msl_m
    df.attrs["datum"] = info
    return df


def msl_baseline_m(mode="mean", monthly=None, annual=None, offset_mm="epoch_mean", ref_years=None):
    """Level of the Subic monthly / annual mean sea level ABOUT MSL (m), added to the tide.  Returns (value_m, description)."""
    if isinstance(mode, (int, float)):
        return float(mode), "user value"
    ann = psmsl_fallback(offset_mm, ref_years) if annual is None else annual
    if mode == "mean":
        return 0.0, "MSL itself (0.0 m)"
    if mode == "highest_year":
        return float(ann.anom_m.max()), f"highest annual mean ({int(ann.year[ann.anom_m.idxmax()])})"
    if mode == "latest_year":
        return float(ann.anom_m.iloc[-1]), f"latest annual mean ({int(ann.year.iloc[-1])})"
    if mode == "highest_month":
        if monthly is not None:
            return float(monthly.anom_m.max()), "highest monthly mean of the PSMSL record"
        off = ann.attrs["datum"]["offset_mm"]
        return (SUBIC_MONTHLY_RLR_MM[1] - off) / 1000.0, "highest monthly mean read off the plot (approximate)"
    if mode == "typhoon_season":
        if monthly is None:
            raise ValueError("'typhoon_season' needs the PSMSL monthly file (psmsl_monthly_file)")
        return float(monthly[monthly.month.between(6, 11)].anom_m.mean()), "mean of the June-November monthly anomalies"
    raise ValueError(f"unknown msl_baseline mode {mode!r}")


def load_hourly_sea_level(path, columns="ymdh", unit="mm"):
    """UHSLC-style hourly record -> DataFrame indexed by UTC time with level_m (raw, gauge datum).  columns='ymdh': year, month, day,
    hour, value (no header needed); 'datetime': 'time, value'.  -32767 / -99999 / -9999 are treated as missing.
    CHECK your download's layout.  Run harmonize_to_msl() on level_m * 1000 to get metres about MSL."""
    raw = pd.read_csv(path, header=None, sep=r"[,;\s]+", engine="python", comment="#", dtype=str)
    if columns == "ymdh":
        num = raw.iloc[:, :5].apply(pd.to_numeric, errors="coerce").dropna()
        t = pd.to_datetime(dict(year=num[0].astype(int), month=num[1].astype(int), day=num[2].astype(int), hour=num[3].astype(int)))
        v = num[4].to_numpy(float)
    elif columns == "datetime":
        t = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
        v = pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(float)
        keep = t.notna().to_numpy() & np.isfinite(v)
        t, v = t[keep], v[keep]
    else:
        raise ValueError("columns must be 'ymdh' or 'datetime'")
    v = np.where(v <= -9999, np.nan, v) * (1e-3 if unit == "mm" else 1.0)
    return pd.DataFrame({"level_m": v}, index=pd.DatetimeIndex(t).sort_values())


# ---- B2. tide, surge, extremes ---------------------------------------------------------------------------------------------
def fit_tide(times, eta_m, names=("M2", "S2", "K1", "O1", "N2", "P1", "Q1", "K2"), epoch=None, min_days=14):
    """Least-squares harmonic fit.  A constituent is used only if the record resolves it from the ones already chosen
    (Rayleigh criterion: frequency difference x record length >= 360 deg).  eta = mean + sum A cos(w t - phase)."""
    t = pd.DatetimeIndex(times)
    epoch = t[0] if epoch is None else pd.Timestamp(epoch)
    th = np.asarray((t - epoch).total_seconds(), float) / 3600.0
    eta = np.asarray(eta_m, float)
    ok = np.isfinite(eta)
    th, eta = th[ok], eta[ok]
    L = th.max() - th.min()
    if L < 24.0 * min_days:
        raise ValueError(f"record is {L / 24:.1f} days: tidal analysis needs at least {min_days} days")
    use = []
    for nme in names:
        if all(abs(TIDE_SPEED_DEG_H[nme] - TIDE_SPEED_DEG_H[u]) * L >= 360.0 for u in use):
            use.append(nme)
    X = [np.ones_like(th)]
    for nme in use:
        w = np.deg2rad(TIDE_SPEED_DEG_H[nme]) * th
        X += [np.cos(w), np.sin(w)]
    X = np.column_stack(X)
    beta = np.linalg.lstsq(X, eta, rcond=None)[0]
    const = {nme: (float(np.hypot(beta[1 + 2 * k], beta[2 + 2 * k])),
                   float(np.degrees(np.arctan2(beta[2 + 2 * k], beta[1 + 2 * k])) % 360.0)) for k, nme in enumerate(use)}
    return {"epoch": epoch, "mean_m": float(beta[0]), "const": const, "used": use,
            "dropped": [n for n in names if n not in use], "rms_m": float(np.sqrt(np.mean((eta - X @ beta) ** 2)))}


def tide_series_m(tide, t_s, start=None, shift_s=0.0):
    """Astronomical tide (m about mean) at t_s seconds after `start` (UTC); shift_s moves the tide later (+) or earlier (-) in time."""
    start = tide["epoch"] if start is None else pd.Timestamp(start)
    th = (start - tide["epoch"]).total_seconds() / 3600.0 + (np.asarray(t_s, float) + shift_s) / 3600.0
    eta = np.zeros_like(th)
    for nme, (a, ph) in tide["const"].items():
        eta += a * np.cos(np.deg2rad(TIDE_SPEED_DEG_H[nme] * th - ph))
    return eta


def surge_pulse_m(t_s, peak_m, t_peak_s, rise_s, fall_s=None):
    """Storm-surge pulse: half-cosine rise over rise_s to peak_m at t_peak_s, half-cosine fall over fall_s."""
    t = np.asarray(t_s, float)
    fall_s = rise_s if fall_s is None else fall_s
    x = np.where(t < t_peak_s, (t_peak_s - t) / rise_s, (t - t_peak_s) / fall_s)
    return np.where(x < 1.0, peak_m * 0.5 * (1.0 + np.cos(np.pi * np.minimum(x, 1.0))), 0.0)


def gumbel_return_level(x, T):
    """Gumbel (method of moments) return level of annual maxima x for return period T (yr).  Few years = wide uncertainty."""
    x = np.asarray(x, float)
    beta = x.std(ddof=1) * np.sqrt(6.0) / np.pi
    mu = x.mean() - 0.5772157 * beta
    return mu - beta * np.log(-np.log(1.0 - 1.0 / np.asarray(T, float)))


def record_extremes(df, tide=None, min_hours_per_year=6000, T=(2, 5, 10, 25, 50, 100)):
    """Storm-tide statistics of an hourly record: fitted tide, annual maxima of the total level and of the non-tidal
    residual (the surge), Gumbel return levels (m above the record mean) and the largest events."""
    lv = df.level_m.dropna()
    tide = fit_tide(lv.index, lv.to_numpy()) if tide is None else tide
    resid = lv - tide_series_m(tide, np.asarray((lv.index - tide["epoch"]).total_seconds())) - tide["mean_m"]
    tot = lv - lv.mean()
    yr = lv.groupby(lv.index.year).size()
    good = yr[yr >= min_hours_per_year].index
    ann = pd.DataFrame({"total_max_m": tot.groupby(tot.index.year).max(), "surge_max_m": resid.groupby(resid.index.year).max()}).loc[good]
    out = {"tide": tide, "annual_maxima": ann, "top_events": tot.nlargest(5)}
    if len(ann) >= 5:
        out["return_levels"] = pd.DataFrame({"T_yr": list(T), "total_level_m": gumbel_return_level(ann.total_max_m, T),
                                             "surge_m": gumbel_return_level(ann.surge_max_m, T)}).round(3)
    return out


# ---- B3. the combined offshore water level (about MSL = 0.0 m) --------------------------------------------------------------
def offshore_water_level(opts=None, t_ref_s=None, t_end=3600.0, dt_s=60.0):
    """
    Offshore (Subic) water level about local MSL (0.0 m):   level = baseline + tide(t) + surge(t) + setup
      baseline  Subic monthly / annual mean sea level about MSL (msl_baseline; 'mean' = 0.0 m), after the RLR station offset is subtracted
      tide      harmonic tide (demo constituents or fitted to the UHSLC hourly record), the highest tide of a +/-15-day cycle placed
                on the surge peak (align_high_tide) - the tide and the surge are simply added (no tide-surge interaction)
      surge     half-cosine pulse of height surge_peak_m (sweep SURGE_SWEEP_M = 0.6 ... 1.4 m), peak at t_ref_s + surge_peak_offset_min
    Returns (DataFrame[t_s, msl_m, tide_m, surge_m, setup_m, level_msl_m], meta).  No campus needed: this is pure sea level.
    """
    o = {**SEA_DEFAULTS, **(opts or {})}
    tg = np.arange(0.0, t_end + 2.0 * dt_s, dt_s)
    t_pk = (0.5 * t_end if t_ref_s is None else t_ref_s) + 60.0 * o["surge_peak_offset_min"]
    comp, datum = {}, None
    if o["source"] == "record":                                    # a measured event: total level, already tide + surge + seasonal MSL
        df = load_hourly_sea_level(o["hourly_file"], o["hourly_columns"], o["hourly_unit"])
        lvl_m, datum = harmonize_to_msl(df.level_m * 1000.0, o["hourly_offset_mm"])
        t0 = pd.Timestamp(o["event_start"])
        win = lvl_m.loc[t0:t0 + pd.Timedelta(hours=o["event_hours"])].dropna()
        if len(win) < 3:
            raise ValueError("no data in the requested event window")
        ts = np.asarray((win.index - t0).total_seconds())
        comp["msl_m"] = np.zeros_like(tg)
        comp["tide_m"] = np.interp(tg, ts, win.to_numpy())         # total observed level about MSL (tide + surge)
        comp["surge_m"] = np.zeros_like(tg)
        comp["setup_m"] = np.full_like(tg, o["wave_setup_m"] + o["slr_allowance_m"])
        base_txt, S = "observed record (about its mean)", 0.0
    else:
        monthly = None if not o["psmsl_monthly_file"] else load_psmsl(o["psmsl_monthly_file"], "monthly", o["station_offset_mm"], o["ref_years"])
        annual = None if not o["psmsl_annual_file"] else load_psmsl(o["psmsl_annual_file"], "annual", o["station_offset_mm"], o["ref_years"])
        base, base_txt = msl_baseline_m(o["msl_baseline"], monthly, annual, o["station_offset_mm"], o["ref_years"])
        base += o["slr_allowance_m"]
        datum = (annual if annual is not None else psmsl_fallback(o["station_offset_mm"], o["ref_years"])).attrs["datum"]
        if o["tide"] == "none":
            tide_c = np.zeros_like(tg)
        else:
            if o["tide"] == "fit":
                lv = load_hourly_sea_level(o["hourly_file"], o["hourly_columns"], o["hourly_unit"]).level_m.dropna()
                tide = fit_tide(lv.index, lv.to_numpy())
            else:
                tide = TIDE_DEMO
            shift = -o["site_lag_s"]
            al = o["align_high_tide"]
            if al:                                                  # slide the tide so that a high water falls on the surge peak
                half, step = (15 * 86400.0, 300.0) if al in (True, "spring") else (13 * 3600.0, 60.0)
                tw = np.arange(t_pk - half, t_pk + half, step)
                t_hi = float(tw[np.argmax(tide_series_m(tide, tw, o["tide_start"], shift))])
                tf = np.arange(t_hi - step, t_hi + step, 5.0)       # refine the crest time to 5 s
                t_hi = float(tf[np.argmax(tide_series_m(tide, tf, o["tide_start"], shift))])
                shift += t_hi - t_pk
            tide_c = o["site_amp_scale"] * tide_series_m(tide, tg, o["tide_start"], shift)
        shape = surge_pulse_m(tg, 1.0, t_pk, o["surge_rise_s"], o["surge_fall_s"])
        S = float(o["surge_peak_m"])
        if o["target_peak_stage_m"] is not None:                    # solve the surge height for a target peak sea level
            want = o["target_peak_stage_m"] + o["ground_above_msl_m"] - o["wave_setup_m"]    # peak (base + tide + S*shape) above MSL
            lo, hi = 0.0, 30.0
            for _ in range(60):
                S = 0.5 * (lo + hi)
                lo, hi = (S, hi) if np.max(base + tide_c + S * shape) < want else (lo, S)
            S = 0.5 * (lo + hi)
            if np.max(base + tide_c) > want:
                warnings.warn("baseline + tide alone already exceed target_peak_stage_m: surge height set to 0")
                S = 0.0
        comp["msl_m"] = np.full_like(tg, base)
        comp["tide_m"] = tide_c
        comp["surge_m"] = S * shape
        comp["setup_m"] = np.full_like(tg, o["wave_setup_m"])
    out = pd.DataFrame({"t_s": tg, **comp})
    out["level_msl_m"] = out.msl_m + out.tide_m + out.surge_m + out.setup_m
    return out, {"baseline": base_txt, "surge_peak_m": float(S), "t_pk_s": float(t_pk), "datum": datum}


def surge_height_sweep(opts=None, heights=SURGE_SWEEP_M, t_ref_s=None, t_end=43200.0):
    """Offshore peak level about MSL for each surge height (no campus needed): the tide stays fixed, only the surge changes."""
    rows = []
    for h in heights:
        df, _ = offshore_water_level({**(opts or {}), "surge_peak_m": float(h), "target_peak_stage_m": None}, t_ref_s, t_end)
        k = int(df.level_msl_m.idxmax())
        rows.append({"surge_peak_m": float(h), "tide_at_peak_m": float(df.tide_m[k]), "peak_level_msl_m": float(df.level_msl_m[k]),
                     "t_peak_h": float(df.t_s[k] / 3600.0)})
    return pd.DataFrame(rows).round(3)


# ---- B4. tie the offshore level to the campus DEM ---------------------------------------------------------------------------
def make_sea_level_fn(c, opts=None, t_ref_s=None, t_end=3600.0):
    """
    z_surge(t) in the campus DEM datum for simulate(), plus an info dict.
      z_msl  = mean east-perimeter ground - ground_above_msl_m          (the ONE survey number that ties the sea to the DEM)
      z_sea  = z_msl + offshore level about MSL
      t_ref_s  reference time of the storm (the rain peak, s); the surge peak is at t_ref_s + surge_peak_offset_min.
    """
    o = {**SEA_DEFAULTS, **(opts or {})}
    east = east_perimeter_cells(c)
    g0 = float(c.z[east].mean())                                   # mean east-perimeter ground (DEM datum)
    z_msl = g0 - o["ground_above_msl_m"]                           # local mean sea level in the DEM datum
    z_fence = float(np.nanmean(c.crest["E"][east]))
    z_wall = z_fence + SCENARIO_OPTS["levee_height_m"]
    off, meta = offshore_water_level(o, t_ref_s, t_end)
    tg = off.t_s.to_numpy()
    z = z_msl + off.level_msl_m.to_numpy()
    fn = lambda t, _t=tg, _z=z: float(np.interp(t, _t, _z))
    dt_h = (tg[1] - tg[0]) / 3600.0
    info = {"east_ground_m": g0, "z_msl_m": z_msl, "ground_above_msl_m": o["ground_above_msl_m"], "baseline": meta["baseline"],
            "datum": meta["datum"], "offshore_peak_msl_m": float(off.level_msl_m.max()),
            "peak_level_m": float(z.max()), "peak_stage_m": float(z.max() - g0), "t_peak_s": float(tg[int(np.argmax(z))]),
            "surge_peak_m": meta["surge_peak_m"], "tide_high_m": float(off.tide_m.max()),
            "fence_crest_m": z_fence, "seawall_crest_m": z_wall,
            "head_over_fence_m": float(z.max() - z_fence), "head_over_seawall_m": float(z.max() - z_wall),
            "hours_above_fence": float((z > z_fence).sum() * dt_h), "hours_above_seawall": float((z > z_wall).sum() * dt_h),
            "series": {"t_s": tg, "z_sea_m": z, "msl_m": off.msl_m.to_numpy(), "tide_m": off.tide_m.to_numpy(),
                       "surge_m": off.surge_m.to_numpy(), "setup_m": off.setup_m.to_numpy(), "level_msl_m": off.level_msl_m.to_numpy()}}
    return fn, info


# ============================================================================
# C. GROUND ELEVATION ABOVE MSL: placeholder cases for the sensitivity sweep
# ============================================================================
GROUND_ELEV_STEP_M = 0.2             # optimistic / conservative cases = base +/- this step (1.2 / 1.0 / 0.8 m for a base of 1.0 m)


def ground_elevation_cases(base=1.0, step=GROUND_ELEV_STEP_M):
    """The three test cases for the mean east-perimeter ground elevation above MSL (m).  Higher ground = the sea is lower
    relative to the campus (less overtopping); lower ground = more."""
    return {"Optimistic (higher ground)": round(base + step, 6), "Baseline": float(base),
            "Conservative (lower ground)": round(base - step, 6)}


def ground_sweep_geometry(c, sea_opts, cases, heights=None, t_ref_s=None, t_end=43200.0):
    """Seconds, no flow model: for each ground elevation (and surge height) the peak sea level against the fence and seawall crests."""
    rows = []
    for name, g in cases.items():
        for h in (heights if heights is not None else [sea_opts.get("surge_peak_m", SEA_DEFAULTS["surge_peak_m"])]):
            _, i = make_sea_level_fn(c, {**sea_opts, "ground_above_msl_m": g, "surge_peak_m": float(h), "target_peak_stage_m": None}, t_ref_s, t_end)
            rows.append({"case": name, "ground_above_msl_m": g, "surge_peak_m": float(h), "peak_stage_m": i["peak_stage_m"],
                         "head_over_fence_m": i["head_over_fence_m"], "head_over_seawall_m": i["head_over_seawall_m"],
                         "hours_above_fence": i["hours_above_fence"], "hours_above_seawall": i["hours_above_seawall"]})
    return pd.DataFrame(rows).round(3)


def plot_offshore_levels(c, sea_opts, heights=SURGE_SWEEP_M, cases=None, path=None):
    """Offshore level about MSL (12-h window, surge peak at 6 h) for each surge height, against the fence and seawall crests for
    the three ground elevations (the shaded bands: the crest moves up and down with the ground elevation above MSL)."""
    apply_viz_style()
    t_ref_s, t_end = 21600.0, 43200.0
    east = east_perimeter_cells(c)
    g0 = float(c.z[east].mean())
    fence_h = float(np.nanmean(c.crest["E"][east])) - g0
    wall_h = fence_h + SCENARIO_OPTS["levee_height_m"]
    gs = list((ground_elevation_cases(sea_opts.get("ground_above_msl_m", 1.0)) if cases is None else cases).values())
    fig, ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    ax.axhspan(min(gs) + fence_h, max(gs) + fence_h, color=SEQ_ORANGE[1], alpha=0.8, lw=0)
    ax.axhspan(min(gs) + wall_h, max(gs) + wall_h, color=SEQ_ORANGE[3], alpha=0.55, lw=0)
    ax.axhline(0.0, color=VIZ["ink2"], lw=1.0)
    ax.annotate("MSL = 0.0 m", (0.1, 0.0), xytext=(0, 3), textcoords="offset points", fontsize=8, color=VIZ["ink2"])
    ax.annotate(f"fence crest ({min(gs):g}-{max(gs):g} m ground above MSL)", (0.1, min(gs) + fence_h), xytext=(0, 3),
                textcoords="offset points", fontsize=8, color=SEQ_ORANGE[6])
    ax.annotate("seawall crest", (0.1, min(gs) + wall_h), xytext=(0, 3), textcoords="offset points", fontsize=8, color=SEQ_ORANGE[6])
    for h, col in zip(heights, SEQ_BLUE[2:2 + len(heights)] if len(heights) <= 5 else SEQ_BLUE):
        df, _ = offshore_water_level({**sea_opts, "surge_peak_m": float(h), "target_peak_stage_m": None}, t_ref_s, t_end)
        ax.plot(df.t_s / 3600.0, df.level_msl_m, color=col, lw=1.8)
        k = int(df.level_msl_m.idxmax())
        ax.annotate(f"surge {h:.1f} m", (df.t_s[k] / 3600.0, df.level_msl_m[k]), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=VIZ["ink2"], ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.12", fc=VIZ["surface"], ec="none", alpha=0.9))
    ax.set_xlim(0, t_end / 3600.0); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("time (h)"); ax.set_ylabel("offshore level about MSL (m)")
    ax.set_title("Offshore level = MSL (0.0) + tide + surge, against the crests for the three ground elevations", loc="left", fontsize=9)
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def describe_forcing(full, win, info):
    """Printable summary of the rain and sea forcing."""
    if full is not None:
        w = win.meta.get("window_min", win.duration_s / 60.0)
        print(f"   rain: {full.meta.get('depth_source', 'design storm')} {full.T_yr:g}-yr, {full.depth_mm:.0f} mm in {full.duration_s / 3600:g} h, "
              f"Alternating Block {full.dt_min:g}-min blocks, peak {full.i_mm_h.max():.0f} mm/h at {full.peak_time_s / 3600:.1f} h")
        if win is not full:
            print(f"         CA window {w:g} min around the peak: {win.depth_mm:.0f} mm "
                  f"(dropped {win.meta['dropped_before_mm']:.0f} mm before and {win.meta['dropped_after_mm']:.0f} mm after: "
                  f"the soil starts dry, so infiltration is slightly over-estimated)")
        if "RIDF" in full.meta.get("depth_source", ""):
            print(f"         the formula is tabulated for D = 1-24 (minutes); depths for 10 min - 24 h extend it, "
                  f"and the Iba record 24-h rainfall is {IBA_RECORD_24H_MM:g} mm")
    if info is not None and "z_msl_m" in info:
        d = info.get("datum")
        if d:
            print(f"   sea datum: gauge RLR minus {d['offset_mm']:.1f} mm ({d['mode']}) -> MSL = 0.0 m; baseline {info['baseline']}; "
                  f"offshore peak {info['offshore_peak_msl_m']:+.2f} m about MSL = tide high {info['tide_high_m']:+.2f} m + surge {info['surge_peak_m']:.2f} m")
        print(f"   sea: local MSL = {info['z_msl_m']:.2f} m (DEM datum), east ground {info['east_ground_m']:.2f} m = MSL + {info['ground_above_msl_m']:.2f} m")
        print(f"        peak sea level {info['peak_level_m']:.2f} m = {info['peak_stage_m']:+.2f} m above the east ground | head over the fence crest "
              f"{info['head_over_fence_m']:+.2f} m ({info['hours_above_fence']:.1f} h above it), over the seawall crest "
              f"{info['head_over_seawall_m']:+.2f} m ({info['hours_above_seawall']:.1f} h)")


# ============================================================================
# D. Self-tests of the forcing code (synthetic data; seconds)
# ============================================================================
def _stub_campus():
    z = np.full((3, 5), 5.0)
    crest = {d: np.full(z.shape, np.inf) for d in DIRS}
    crest["E"][:, 4] = 5.5
    return SimpleNamespace(z=z, domain=np.ones(z.shape, bool), crest=crest, masks={"gates": np.zeros(z.shape, bool)})


def run_forcing_self_tests(strict=True):
    rows = []

    def case(name, fn):
        try:
            msg, ok = fn(), True
        except Exception as e:
            msg, ok = f"{type(e).__name__}: {e}", False
        rows.append({"test": name, "ok": ok, "detail": msg})
        print(f"   [{'PASS' if ok else 'FAIL'}] {name:34s} {msg}")

    def t_ridf():
        P = RIDF_IBA
        assert P.max_rel_err < 1e-5 and P.K < 1e-3 and abs(P.N - 0.4616) < 1e-3 and abs(P.a - 357.70) < 0.1 and abs(P.b - 92.945) < 0.05, P
        for T in RIDF_T_YR:                                           # the formula reproduces every table entry
            for D in RIDF_D:
                tv = RIDF_IBA_TABLE.loc[T, D]
                assert abs(float(ridf_intensity(T, D)) / tv - 1) < 1e-5, (T, D)
                assert abs(ridf_table_lookup(T, D) - tv) < 1e-9, (T, D)
        mid = ridf_table_lookup(27, 6)
        assert ridf_table_lookup(25, 6) < mid < ridf_table_lookup(30, 6) and abs(mid / float(ridf_intensity(27, 6)) - 1) < 0.01
        d = ridf_depth_table((2, 25, 100), (60, 360, 1440))
        assert (np.diff(d.to_numpy(), axis=0) > 0).all() and (np.diff(d.to_numpy(), axis=1) > 0).all(), "depth must grow with T and D"
        for bad in (1.5, 250.0):
            try:
                ridf_intensity(bad, 60)
                raise AssertionError(f"T = {bad} was accepted")
            except ValueError:
                pass
        try:
            ridf_table_lookup(25, 48)
            raise AssertionError("a duration outside the table was accepted by the lookup")
        except ValueError:
            pass
        return f"a={P.a:.2f} b={P.b:.3f} K={P.K:.1e} N={P.N:.4f}; all 55 table entries reproduced (max err {P.max_rel_err:.1e}); lookup exact"

    def t_unit():
        u = ridf_unit_check(verbose=False)
        m = u[u.D_unit == "min"].set_index("T_yr").depth_24h_mm
        h = u[u.D_unit == "h"].set_index("T_yr").depth_24h_mm
        assert u[u.D_unit == "min"].plausible.all() and not u[u.D_unit == "h"].plausible.any()
        assert 0.8 * IBA_RECORD_24H_MM < m[100] < 1.3 * IBA_RECORD_24H_MM and h[2] > 2000
        cfg = {"source": "pagasa_ridf", "return_period_yr": 25, "duration_min": 1440.0, "dt_min": 60.0, "window_min": None}
        design_storm(cfg)
        try:
            design_storm({**cfg, "d_unit": "h"})
            raise AssertionError("the impossible hours reading was accepted")
        except ValueError:
            pass
        design_storm({**cfg, "d_unit": "h", "allow_implausible": True})
        return f"24 h depth: minutes -> {m[2]:.0f}-{m[200]:.0f} mm (2-200 yr), hours -> {h[2]:.0f}-{h[200]:.0f} mm; hours refused, override works"

    def t_idf_legacy():
        assert abs(float(idf_intensity(2, 60)) - 84.4) < 0.1 and abs(float(idf_intensity(100, 1440)) - 10.94) < 0.01
        a, b, m = (float(idf_intensity(T, 120)) for T in (10, 15, 25))
        assert a < b < m, "interpolated return period must lie between its neighbours"
        hy = alternating_block_hyetograph(25, 1440, 60, depth_fn=idf_depth_mm, quiet=True)
        assert abs(hy.depth_mm - float(idf_depth_mm(25, 1440))) < 1e-9
        c = compare_rain_sources()
        assert (c.RIDF_24h_mm > c.ABC_24h_mm).all()
        return "earlier A/C/b equation unchanged and still usable as a source"

    def t_abm():
        for T in (2, 25, 100):
            for dt in (60.0, 30.0, 10.0, 5.0):
                hy = alternating_block_hyetograph(T, 1440, dt, quiet=True)
                P = float(ridf_depth_mm(T, 1440))
                dep = hy.i_mm_h * dt / 60.0
                assert abs(hy.depth_mm - P) < 1e-9 and hy.peak_index == int(np.floor(0.5 * len(dep)))
                for k in (1, 2, 3, 6, 12):                          # k central blocks hold the design depth of k*dt
                    best = np.convolve(dep, np.ones(k), "valid").max()
                    assert abs(best - float(ridf_depth_mm(T, k * dt))) < 1e-9, (T, dt, k)
                pk = hy.peak_index
                assert (np.diff(dep[pk:]) <= 1e-12).all() and (np.diff(dep[:pk + 1]) >= -1e-12).all(), "must fall away from the peak"
        hy = alternating_block_hyetograph(10, 1440, 60, peak_frac=0.25, quiet=True)
        assert hy.peak_index == 6 and abs(hy.depth_mm - float(ridf_depth_mm(10, 1440))) < 1e-9
        return "depth = RIDF depth, k central blocks = RIDF depth of k*dt (T 2-100, dt 5-60), decays outward, peak_frac honoured"

    def t_rain():
        hy = alternating_block_hyetograph(25, 1440, 10, quiet=True)
        f = hyetograph_rain_fn(hy)
        mm = sum(f(0.5 * (a + b)) * (b - a) for a, b in zip(hy.t_edges_s[:-1], hy.t_edges_s[1:])) * 1000.0   # exact integral, m/s -> mm
        assert abs(mm - hy.depth_mm) < 1e-6 * hy.depth_mm and f(-1.0) == 0.0 and f(86400.0 + 5) == 0.0
        w = window_hyetograph(hy, 360)
        assert w.i_mm_h.max() == hy.i_mm_h.max() and abs(w.duration_s - 21600.0) < 1e-9
        assert abs(w.depth_mm + w.meta["dropped_before_mm"] + w.meta["dropped_after_mm"] - hy.depth_mm) < 1e-9
        assert w.t_edges_s[0] == 0.0 and abs(hyetograph_rain_fn(w)(w.peak_time_s) - hy.i_mm_h.max() * MM_HR_TO_M_S) < 1e-15
        full, win = design_storm({"source": "pagasa_ridf", "return_period_yr": 25, "duration_min": 1440.0, "dt_min": 10.0, "window_min": 360.0})
        assert abs(full.depth_mm - hy.depth_mm) < 1e-9 and abs(win.depth_mm - w.depth_mm) < 1e-9
        return f"rain_fn integrates to {hy.depth_mm:.1f} mm; the 6-h window keeps the peak and {w.depth_mm:.0f} of {hy.depth_mm:.0f} mm"

    def t_rlr():
        raw = pd.Series([6955.0, 6977.0, 6818.0, 6797.0, 6873.0, 6897.0, 6944.0, 7002.0, 7011.0, 7043.0], index=range(2011, 2021))
        m, i = harmonize_to_msl(raw)                                  # default: epoch mean
        assert abs(m.mean()) < 1e-12 and abs(i["offset_mm"] - 6931.7) < 1e-9 and abs(i["epoch_msl_m"]) < 1e-12 and m.index.equals(raw.index)
        r, j = harmonize_to_msl(raw, "rlr")                           # nominal 7000 mm: exact subtraction, MSL not exactly zero
        assert np.allclose(r.to_numpy(), (raw.to_numpy() - 7000.0) / 1000.0) and abs(j["epoch_msl_m"] + 0.0683) < 1e-9
        u, k = harmonize_to_msl(raw.to_numpy(), 6900.0)               # a number; ndarray in -> ndarray out
        assert isinstance(u, np.ndarray) and abs(u[0] - 0.055) < 1e-12 and k["mode"] == "user value"
        ref = (raw.index >= 2011) & (raw.index <= 2015)
        s, q = harmonize_to_msl(raw, "epoch_mean", ref)               # MSL defined by a sub-epoch
        assert abs(s[ref].mean()) < 1e-12 and abs(s.mean()) > 1e-3 and q["n_ref"] == 5
        ann = psmsl_fallback()
        assert abs(ann.anom_m.mean()) < 1e-12 and ann.attrs["datum"]["offset_mm"] == 6931.7 and ann.level_msl_m.abs().max() < 0.2
        try:
            harmonize_to_msl(raw, "bogus")
            raise AssertionError("an unknown offset mode was accepted")
        except ValueError:
            pass
        return "raw RLR (6.8-7.0 m) minus the station offset -> metres about MSL: epoch mean exactly 0.0, nominal 7000 mm and a user offset honoured"

    def t_psmsl():
        txt = "2011.0417; 6892; 0; 000\n2011.1250; 6850; 2; 000\n2011.2083; -99999; 30; 000\n2011.2917; 6950; 0; 000\n# comment\n"
        df = load_psmsl(txt, "monthly")
        assert len(df) == 3 and list(df.month) == [1, 2, 4] and abs(df.level_msl_m.mean()) < 1e-12 and df.level_msl_m.abs().max() < 1.0
        assert df.attrs["datum"]["mode"] == "epoch_mean" and np.allclose(df.anom_m, df.level_msl_m)
        d7 = load_psmsl(txt, "monthly", "rlr")
        assert abs(d7.level_msl_m.iloc[0] - (6892 - 7000) / 1000.0) < 1e-12
        a = load_psmsl("2011; 6955; N; 000\n2012; 6977; N; 000\n", "annual")
        assert list(a.year) == [2011, 2012]
        v, _ = msl_baseline_m("highest_month")
        assert 0.25 < v < 0.27 and msl_baseline_m(0.1)[0] == 0.1 and msl_baseline_m("mean")[0] == 0.0
        return f"PSMSL lines -> metres about MSL (|x| < 1 m); highest monthly mean {v:+.3f} m about MSL; -99999 skipped"

    def t_tide():
        idx = pd.date_range("2020-01-01", periods=24 * 400, freq="h")
        truth = {"M2": (0.30, 40.0), "S2": (0.10, 70.0), "K1": (0.25, 110.0), "O1": (0.20, 80.0), "N2": (0.06, 20.0)}
        tide = {"epoch": idx[0], "const": truth, "mean_m": 0.0}
        rng = np.random.default_rng(1)
        eta = tide_series_m(tide, np.arange(len(idx)) * 3600.0) + 0.05 * rng.standard_normal(len(idx)) + 0.12
        fit = fit_tide(idx, eta)
        for k, (a, ph) in truth.items():
            assert abs(fit["const"][k][0] - a) < 0.01 and abs(((fit["const"][k][1] - ph + 180) % 360) - 180) < 4.0, k
        assert abs(fit["mean_m"] - 0.12) < 0.01
        short = fit_tide(idx[:24 * 20], eta[:24 * 20])                # 20 days: N2, P1, K2 cannot be resolved
        assert "N2" in short["dropped"] and "K2" in short["dropped"]
        try:
            fit_tide(idx[:24 * 5], eta[:24 * 5])
        except ValueError:
            return f"amplitudes within 1 cm, mean within 1 cm; Rayleigh rule drops {short['dropped']} for a 20-day record; 5 days refused"
        raise AssertionError("a 5-day record was accepted")

    def t_hourly():
        txt = "# h382\n2015,1,1,0,7012\n2015,1,1,1,-32767\n2015,1,1,2,7100\n"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h382_test.csv")
            open(p, "w").write(txt)
            df = load_hourly_sea_level(p)
        assert len(df) == 3 and np.isnan(df.level_m.iloc[1]) and abs(df.level_m.iloc[0] - 7.012) < 1e-12
        lv, info = harmonize_to_msl(df.level_m * 1000.0)
        assert abs(lv.mean()) < 1e-12 and abs(info["offset_mm"] - 7056.0) < 1e-9
        x = np.array([3.0, 3.5, 2.8, 3.2, 3.9, 3.1, 3.3, 3.6, 3.0, 3.4])
        r = gumbel_return_level(x, [2, 10, 100])
        assert r[0] < r[1] < r[2]
        return "hourly loader reads year,month,day,hour,mm and masks -32767; record mean -> 0.0 m; Gumbel levels increase with T"

    def t_offshore():
        z, _ = offshore_water_level({"msl_baseline": "mean", "tide": "none", "surge_peak_m": 0.0}, 1800.0, 7200.0)
        assert (z.level_msl_m == 0.0).all(), "no tide, no surge: the level must be exactly MSL = 0.0 m"
        mo = {"msl_baseline": "mean", "tide": "demo", "surge_peak_m": 0.0, "align_high_tide": False}
        zt, _ = offshore_water_level(mo, 15 * 86400.0, 30 * 86400.0, dt_s=600.0)
        assert abs(zt.tide_m.mean()) < 0.03 and abs(zt.level_msl_m.mean()) < 0.03, "the tide must average to MSL"
        sw = surge_height_sweep({"msl_baseline": "mean"}, SURGE_SWEEP_M, t_ref_s=7200.0, t_end=21600.0)
        assert np.allclose(np.diff(sw.peak_level_msl_m), np.diff(sw.surge_peak_m), atol=2e-3), sw
        assert abs(sw.peak_level_msl_m.iloc[2] - (sw.tide_at_peak_m.iloc[2] + 1.0)) < 2e-3 and sw.tide_at_peak_m.min() > 0.7
        zh, m = offshore_water_level({"msl_baseline": "highest_month", "tide": "none", "surge_peak_m": 0.9}, 1800.0, 7200.0)
        assert abs(zh.level_msl_m.max() - (0.2583 + 0.9)) < 2e-3 and abs(m["datum"]["offset_mm"] - 6931.7) < 1e-9
        return (f"MSL stays 0.0 m without tide/surge, tide averages {zt.tide_m.mean():+.3f} m, surge sweep 0.6-1.4 m -> peak level "
                f"{sw.peak_level_msl_m.iloc[0]:+.2f} to {sw.peak_level_msl_m.iloc[-1]:+.2f} m about MSL")

    def t_sea():
        c = _stub_campus()
        base = {"msl_baseline": 0.0, "tide": "none", "surge_peak_m": 0.0, "ground_above_msl_m": 1.2}
        fn, info = make_sea_level_fn(c, base, 1800.0, 3600.0)
        assert abs(fn(0.0) - 3.8) < 1e-12 and abs(fn(3000.0) - 3.8) < 1e-12 and abs(info["z_msl_m"] - 3.8) < 1e-12   # 5.0 - 1.2
        fn, info = make_sea_level_fn(c, {**base, "surge_peak_m": 0.9, "msl_baseline": 0.2}, 1800.0, 7200.0)
        assert abs(info["peak_level_m"] - (3.8 + 0.2 + 0.9)) < 1e-9 and abs(info["t_peak_s"] - 1800.0) < 60.0
        assert abs(info["head_over_fence_m"] - (info["peak_level_m"] - 5.5)) < 1e-12
        hi = {}
        for mode in ("nearest", "spring", False):
            fn, info = make_sea_level_fn(c, {**base, "tide": "demo", "align_high_tide": mode, "surge_peak_m": 0.5}, 20000.0, 40000.0)
            s = info["series"]
            k = int(np.argmax(s["surge_m"]))
            hi[mode] = float(s["tide_m"][k])
            if mode:
                assert s["tide_m"][k] > 0.999 * s["tide_m"][max(k - 700, 0):k + 700].max(), "a tide crest must coincide with the surge peak"
        assert hi["spring"] >= hi["nearest"] - 1e-6 and hi["spring"] > 0.9 * sum(a for a, _ in TIDE_DEMO["const"].values()) * 0.5
        fn, info = make_sea_level_fn(c, {**base, "tide": "demo", "surge_peak_m": 0.0, "target_peak_stage_m": 0.4}, 20000.0, 40000.0)
        assert abs(info["peak_stage_m"] - 0.4) < 2e-3, info["peak_stage_m"]
        fn, info = make_sea_level_fn(c, {**base, "surge_peak_m": 0.9, "surge_peak_offset_min": 30.0}, 1800.0, 7200.0)
        assert abs(info["t_peak_s"] - 3600.0) < 60.0
        return "z_msl = ground - elevation above MSL; peak = MSL + baseline + tide + surge; tide crest on the surge peak; target stage solved; offset honoured"

    def t_ground():
        cs = ground_elevation_cases(1.0, 0.2)
        assert list(cs.values()) == [1.2, 1.0, 0.8] and list(ground_elevation_cases(1.5, 0.1).values()) == [1.6, 1.5, 1.4]
        c = _stub_campus()
        g = ground_sweep_geometry(c, {"msl_baseline": 0.0, "tide": "none"}, cs, heights=(0.6, 1.0, 1.4), t_ref_s=1800.0, t_end=7200.0)
        for h in (0.6, 1.0, 1.4):
            st = g[g.surge_peak_m == h].set_index("ground_above_msl_m").peak_stage_m
            assert abs(st[0.8] - st[1.0] - 0.2) < 1e-9 and abs(st[1.0] - st[1.2] - 0.2) < 1e-9, "0.2 m of ground = 0.2 m of stage"
            assert abs(st[1.0] - (h - 1.0)) < 1e-9, "stage above the east ground = surge - ground elevation (tide off, MSL baseline 0)"
        hf = g.set_index(["surge_peak_m", "ground_above_msl_m"]).head_over_fence_m
        assert hf[(1.4, 0.8)] > hf[(1.4, 1.0)] > hf[(1.4, 1.2)] and hf[(0.6, 1.2)] < 0
        return "cases 1.2 / 1.0 / 0.8 m; stage above the east ground moves 1:1 with the ground elevation; head over the fence ordered"

    for name, fn in (("ridf_table_and_formula", t_ridf), ("ridf_unit_of_D", t_unit), ("earlier_ABC_equation", t_idf_legacy),
                     ("alternating_block", t_abm), ("rain_fn_and_window", t_rain), ("rlr_to_msl_datum", t_rlr),
                     ("psmsl_loader", t_psmsl), ("tide_fit", t_tide), ("hourly_loader_and_extremes", t_hourly),
                     ("offshore_level_and_sweep", t_offshore), ("sea_level_datum_tie", t_sea), ("ground_elevation_cases", t_ground)):
        case(name, fn)
    bad = [r for r in rows if not r["ok"]]
    if bad and strict:
        raise AssertionError(f"{len(bad)} forcing self-test(s) failed: {[r['test'] for r in bad]}")
    return pd.DataFrame(rows)
# =============================================================================
# Block 5: Main execution - calibration, dual-driver scenarios, self-tests, exporter
# (paste AFTER Blocks 1, 2, 3, 4a, 4b, 4c; the whole model runs from main())
# =============================================================================
"""
Flow of main():
  0  self-tests on tiny synthetic grids  (mass closure, CFL, h >= 0, pump, drain, surge, denormal overflow, CalibrationError)
  1  load the campus and the 1:95 rig record
  2  calibration (strict NSE > 0.85 on EVERY series)  or the frozen calibrated parameters
  3  hydrograph diagnostics + calibration figure
  4  Phase 4 under two drivers, scenarios A Baseline | B Eastern Seawall | C Retention Basins | D Seawall + Pump
        driver 1  rain only                      PAGASA Iba RIDF design storm (Alternating Block)
        driver 2  east-side storm surge z_surge(t) + the same rain      Subic tide + typhoon surge, RLR -> MSL = 0.0 m
     structures are sited ONCE (from the rain-only Baseline), so both drivers test the same physical design
  5  self-tests on every campus run (mass closure < 1e-10 %, CFL <= alpha, h >= 0, bookkeeping)
  6  sensitivity sweeps (optional): ground elevation above MSL 1.2 / 1.0 / 0.8 m, and surge height 0.6 ... 1.4 m
  7  export: scenario_comparison.csv, figures, hydrograph CSVs, ground_sweep.csv, run_manifest.json
"""
import json
import platform
from types import SimpleNamespace

AUTO_RUN = True                       # False: only define everything (import-style use); then call main() yourself

# ----------------------------------------------------------------------------
# RUN PANEL
# ----------------------------------------------------------------------------
RUN = {
    "landuse_csv": "lipay_landuse_60x100.csv",
    "bench_csv": "rig_bench_v2.csv",           # rig record, model-scale units (suffixes _ul_s / _ml_s / _l_s / _m3s, _mm)
    "bench_q_unit_factor": 1.0,
    "slope_w": 0.002,                          # west-ward ground slope used by load_lipay_campus
    "recalibrate": True,                       # True: fit (minutes on Colab); False: use FROZEN_PARAMS below
    "calibration_start": {"horton_scale": 0.15, "canteen_catch_mult": 3.5, "canteen_drain_k_per_h": 2.5},
    "calibration_free": ["n_scale", "horton_scale", "canteen_drain_k_per_h", "canteen_catch_mult"],
    "calibration_maxfev": 30,
    "rain": {"source": "pagasa_ridf",          # "pagasa_ridf" = official PAGASA Iba RIDF table (Block 4c) | "pagasa_idf" = the earlier
                                               #   A/(C+t)^b coefficients | "demo" = the 120 mm/h triangle
             "return_period_yr": 25,           # any value 2 ... 200 (the formula needs no interpolation between tabulated periods)
             "d_unit": "min",                  # unit of D in the table: minutes (the printed formula; "h" gives 2,000+ mm/day and is refused)
             "duration_min": 1440.0, "dt_min": 10.0,   # 24-h storm in 10-min blocks (use 60.0 for a smoother, lower peak)
             "peak_frac": 0.5,                 # where the peak block sits in the storm (0.5 = middle)
             "window_min": 360.0,              # simulate only this window around the peak (None = all 24 h: ~4x the run time)
             "tail_s": 1800.0},                # time after the rain stops for the campus to drain (s)
    "t_end": 3600.0,                           # scenario run length (s, prototype); with a PAGASA rain source it is window + tail_s
    "t_end_diag": 3520.0,                      # diagnostic run length (the rig record ends at 6 rig-min = 3508 s)
    "run_self_tests": True,
    "strict": True,                            # True: a failed self-test or NSE cutoff stops the run
    "out_dir": "flood_outputs/final",
    "show_figures": True,                      # plt.show() after every stage (Colab); False for batch runs
    "surge_sweep_heights_m": None,             # e.g. SURGE_SWEEP_M = (0.6, 0.8, 1.0, 1.2, 1.4): peak storm-surge heights (m) to sweep
    "surge_sweep_scenarios": ("Baseline", "Eastern Seawall"),
    "ground_sweep": {"enabled": True,          # Check 4: ground elevation above MSL, run through the real engine (surge + rain)
                     "elevations_m": None,     # None = GROUND_ELEV_MSL + 0.2 / + 0 / - 0.2 (1.2 / 1.0 / 0.8 m); or a list / {name: m} dict
                     "elevation_step_m": 0.2,
                     "surge_heights_m": None,  # None = the base surge only; e.g. [0.6, 1.0, 1.4] for a ground x surge grid
                     "scenarios": ("Baseline", "Eastern Seawall")},
}

# frozen result of the calibration on rig_bench_v2.csv (all five series NSE > 0.85, mean 0.932, worst 0.877)
FROZEN_PARAMS = {"n_scale": 0.6101151941720032, "horton_scale": 0.1620557491964769, "cw_weir": 1.7,
                 "horton_f0_scale": 1.0, "horton_fc_scale": 1.0, "horton_k_scale": 1.0, "h_wet": 0.002,
                 "canteen_drain_k_per_h": 2.80859293478236, "canteen_catch_mult": 4.936926165577796}

# ----------------------------------------------------------------------------
# SEA PANEL  (Subic tide + storm surge on the east perimeter)   >>> items marked DEMO / SURVEY need your data <<<
# ----------------------------------------------------------------------------
GROUND_ELEV_MSL = 1.0                  # >>> SURVEY <<< mean east-perimeter ground elevation above local mean sea level (m).  PLACEHOLDER:
                                       #   the sweep below tests GROUND_ELEV_MSL + 0.2 (optimistic), + 0 (baseline) and - 0.2 (conservative)

SURGE = {
    "enabled": True,
    "source": "subic",                 # "subic" = sea level from the "sea" panel below | "demo_bell" = the old synthetic cosine bell (keys below)
    "sea": {**SEA_DEFAULTS,            # every key and its meaning: SEA_DEFAULTS in Block 4c
            "ground_above_msl_m": GROUND_ELEV_MSL,   # tie of the sea to the DEM: z_msl = mean east ground - this
            "station_offset_mm": "epoch_mean", # raw RLR -> MSL: subtract the epoch mean ("epoch_mean") | 7000 mm ("rlr") | a number of mm
            "msl_baseline": "mean",            # level of the Subic mean sea level ABOUT MSL: "mean" (0.0 m) | "highest_month" (+0.26 m) |
                                               #   "typhoon_season" | "highest_year" | a number (m)
            "tide": "demo",                    # >>> DEMO <<< "fit" + hourly_file = UHSLC 382 hourly record | "none"
            "align_high_tide": "spring",       # "spring" = the highest tide of a +/-15-day cycle on the surge peak | "nearest" | False
            "surge_peak_m": 1.0,               # >>> peak typhoon surge above the tide (m); sweep 0.6 ... 1.4 with surge_sweep_heights_m
            "surge_peak_offset_min": 0.0},     # surge peak relative to the rain peak (min)
    # --- the old demo bell (source "demo_bell") ---
    "csv": None,                       # optional record: columns  time_min, stage_m   (stage = sea level in metres ABOVE the
                                       #   mean east-perimeter ground; prototype minutes).  None = the synthetic bell below
    "base_stage_m": -1.0,              # sea level before and after the surge (m above the mean east ground; -1 = 1 m below)
    "peak_stage_m": 1.0,               # peak sea level (m above the mean east ground)   fence crest +0.50, seawall crest +0.90
    "t_peak_s": 1500.0,                # time of the peak (s)
    "half_width_s": 900.0,             # the cosine bell rises over this time and falls over the same time
}

TOL_MASS_PCT = 1e-10                   # mass-closure tolerance of the self-tests (percent of the water volume handled)


def make_surge_fn(c, opts=None):
    """z_surge(t): sea level (m, DEM datum) outside the east perimeter.  Returns (fn, info)."""
    o = {**SURGE, **(opts or {})}
    g0 = float(c.z[east_perimeter_cells(c)].mean())                   # mean east-perimeter ground elevation = datum of 'stage'
    if o["csv"]:
        df = pd.read_csv(o["csv"])
        df.columns = [str(k).strip().lower() for k in df.columns]
        t_s = df.iloc[:, 0].to_numpy(float) * (60.0 if df.columns[0].endswith("min") else 1.0)
        lv = g0 + df.iloc[:, 1].to_numpy(float)
        fn = lambda t: float(np.interp(t, t_s, lv))                   # holds the end values outside the record
        peak = float(lv.max()) - g0
    else:
        base, pk, t_pk, hw = o["base_stage_m"], o["peak_stage_m"], o["t_peak_s"], o["half_width_s"]

        def fn(t):
            x = (t - t_pk) / hw
            return g0 + base + (pk - base) * (0.5 * (1.0 + np.cos(np.pi * x)) if abs(x) < 1.0 else 0.0)
        peak = pk
    return fn, {"east_ground_m": g0, "peak_stage_m": peak, "peak_level_m": g0 + peak}


# ----------------------------------------------------------------------------
# Self-tests (every one prints a line; main() stops on a failure when strict)
# ----------------------------------------------------------------------------
class SelfTestError(AssertionError):
    pass


_TESTS = []


def _selftest(fn):
    _TESTS.append(fn)
    return fn


def _box(ny, nx, h0=0.0, crest_E=None):
    z = np.zeros((ny, nx))
    crest = None
    if crest_E is not None:                                           # one open east-perimeter weir on the last cell of row 0
        crest = {d: np.full(z.shape, np.inf) for d in DIRS}
        crest["E"][0, -1] = crest_E
    return z, crest, np.full(z.shape, float(h0))


def _p(**kw):
    return _replace(Params(), **{"dx": 1.0, "dy": 1.0, "record_dt": 1.0, **kw})


def _vol(t, q):
    """Exact volume of an interval-mean discharge series (the value at t[i] is the mean over (t[i-1], t[i]])."""
    return float(np.sum(np.asarray(q)[1:] * np.diff(t)))


@_selftest
def test_mass_closed_box_rain_infiltration():
    z, _, h0 = _box(8, 8, 0.02)
    f0 = np.full(z.shape, 2e-5); fc = np.full(z.shape, 5e-6); kh = np.full(z.shape, 1e-3)
    r = simulate(z, _p(t_end=600.0), rain_fn=lambda t: 5e-5, h0=h0, infil=(f0, fc, kh), gauge=(0, 0))
    assert abs(r.mass_error_pct) < TOL_MASS_PCT, r.mass_error_pct
    assert r.h_final.min() >= 0.0 and r.volumes["infiltrated"] > 0.0
    return f"mass error {r.mass_error_pct:.1e} %, infiltrated {r.volumes['infiltrated']:.3f} m3"


@_selftest
def test_cfl_guard_and_realised_courant():
    z, _, h0 = _box(1, 40)
    h0[0, :20] = 1.0                                                   # dam-break: the deepest possible Courant demand
    r = simulate(z, _p(t_end=60.0), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0))
    assert ENGINE_OPTS["alpha"] <= 0.5, "ENGINE_OPTS alpha must be <= 0.5"
    assert r.cfl_max <= Params().alpha + 1e-9, r.cfl_max
    try:
        simulate(z, _p(t_end=1.0, alpha=0.6), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0))
    except AssertionError:
        return f"alpha {Params().alpha} -> realised Courant {r.cfl_max:.3f}; alpha 0.6 is rejected"
    raise AssertionError("alpha = 0.6 was accepted")


@_selftest
def test_depth_nonnegative_dam_break():
    z, _, h0 = _box(1, 40)
    h0[0, :20] = 1.0
    r = simulate(z, _p(t_end=120.0), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0))
    assert np.isfinite(r.h_final).all() and np.isfinite(r.h_max).all()
    assert r.h_final.min() >= 0.0 and r.h_max.min() >= 0.0 and r.h_min_raw >= -1e-9, r.h_min_raw
    assert abs(r.mass_error_pct) < TOL_MASS_PCT, r.mass_error_pct
    return f"min raw depth {r.h_min_raw:.1e} m, mass error {r.mass_error_pct:.1e} %"


@_selftest
def test_pump_point_sink():
    z, _, h0 = _box(1, 1, 0.5)
    for T, exp in ((3.0, 0.3), (10.0, 0.5 - 0.01)):                    # runs the whole time / runs dry at the suction level
        r = simulate(z, _p(t_end=T), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0), pump_q=np.full((1, 1), 0.1), pump_h_off=0.01)
        assert abs(r.volumes["pumped"] - exp) < 1e-9 and abs(r.volumes["out"] - r.volumes["pumped"]) < 1e-12
        assert abs(_vol(r.t, r.q_pump) - r.volumes["pumped"]) < 1e-9 and abs(r.mass_error_pct) < TOL_MASS_PCT
    z, _, h0 = _box(5, 5, 0.1)
    pq = np.zeros((5, 5)); pq[0, 0] = 0.2
    r = simulate(z, _p(t_end=600.0, record_dt=10.0), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0), pump_q=pq, pump_h_off=0.0)
    assert abs(r.mass_error_pct) < TOL_MASS_PCT and r.volumes["stored"] < 0.05 * r.volumes["initial"]
    return "pumped volume = analytic, booked in out and q_pump, 5x5 box drained"


@_selftest
def test_drain_outlet():
    z, _, h0 = _box(1, 1, 0.5)
    k, T = 1.0 / 200.0, 600.0
    r = simulate(z, _p(t_end=T, record_dt=10.0), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0), drain_k=np.full((1, 1), k))
    exp = 0.5 * (1.0 - np.exp(-k * T))
    assert abs(r.volumes["drained"] - exp) < 1e-9 * exp and abs(r.mass_error_pct) < TOL_MASS_PCT
    return f"drained {r.volumes['drained']:.6f} m3 vs analytic {exp:.6f}"


@_selftest
def test_surge_two_way_weir():
    def go(zs_fn, h0, T, rain=0.0):
        z, crest, hh = _box(1, 6, h0, crest_E=0.5)
        sc = np.zeros(z.shape, bool); sc[0, -1] = True
        return simulate(z, _p(t_end=T), crest=crest, rain_fn=lambda t: rain, h0=hh, gauge=(0, 0), surge_fn=zs_fn, surge_cells=sc)
    r = go(lambda t: 0.3, 0.0, 600.0)                                  # sea below the crest: nothing comes in
    assert r.volumes["surge_in"] == 0.0 and r.h_max.max() == 0.0
    r = go(lambda t: 1.0, 0.0, 1200.0)                                 # sea above the crest: the dry channel fills to the sea level
    assert abs(r.volumes["surge_in"] - r.volumes["stored"]) < 1e-9 and r.h_final.max() <= 1.0 + 1e-9 and r.h_final.min() > 0.99
    assert abs(_vol(r.t, r.q_surge) - r.volumes["surge_in"]) < 1e-9 and abs(r.mass_error_pct) < TOL_MASS_PCT
    r = go(lambda t: 0.2, 1.0, 1200.0)                                 # sea below the crest, interior above it: drains to the crest
    assert r.volumes["surge_in"] == 0.0 and abs(r.h_final.mean() - 0.5) < 1e-3 and abs(r.mass_error_pct) < TOL_MASS_PCT
    for h0, zs in ((0.9, 0.8), (0.6, 1.0)):                            # submerged both ways: the levels equalise
        r = go(lambda t, zs=zs: zs, h0, 1500.0)
        assert abs(r.h_final.mean() - zs) < 0.02 and abs(r.mass_error_pct) < TOL_MASS_PCT
    bell = lambda t: -1.0 + 2.3 * np.exp(-0.5 * ((t - 300.0) / 60.0) ** 2)
    r = go(bell, 0.0, 900.0, rain=2e-5)                                # time-varying sea + rain: closure and bookkeeping
    assert abs(_vol(r.t, r.q_surge) - r.volumes["surge_in"]) < 1e-9 and abs(r.mass_error_pct) < TOL_MASS_PCT
    z = np.zeros((2, 2)); crest = {d: np.full(z.shape, np.inf) for d in DIRS}
    crest["E"][0, 1] = crest["N"][0, 1] = 0.5
    sc = np.zeros(z.shape, bool); sc[0, 1] = True                      # corner cell with two sea faces never overshoots the sea
    r = simulate(z, _p(t_end=900.0), crest=crest, rain_fn=lambda t: 0.0, h0=np.zeros(z.shape), gauge=(0, 0),
                 surge_fn=lambda t: 0.9, surge_cells=sc)
    assert r.h_max.max() <= 0.9 + 1e-9 and abs(r.mass_error_pct) < TOL_MASS_PCT
    return "no inflow below the crest, fills to the sea level, drains out, submerged both ways, corner cap, closure"


@_selftest
def test_surge_off_is_identity():
    z, crest, hh = _box(1, 6, 0.7, crest_E=0.5)
    sc = np.zeros(z.shape, bool); sc[0, -1] = True
    a = simulate(z, _p(t_end=300.0), crest=crest, rain_fn=lambda t: 1e-5, h0=hh, gauge=(0, 0))
    b = simulate(z, _p(t_end=300.0), crest=crest, rain_fn=lambda t: 1e-5, h0=hh, gauge=(0, 0),
                 surge_fn=lambda t: -50.0, surge_cells=sc)                # a sea far below everything must change nothing
    assert np.array_equal(a.h_final, b.h_final) and a.volumes["out"] == b.volumes["out"] and b.volumes["surge_in"] == 0.0
    return "a sea far below the crests reproduces the no-surge run exactly"


@_selftest
def test_sweep_metrics():
    ny, nx = 4, 5
    z0 = np.zeros((ny, nx), bool)
    bld = z0.copy(); bld[0, 0] = True                                  # a building: never counted
    c = SimpleNamespace(dx=2.0, dy=2.0, z=np.zeros((ny, nx)), domain=np.ones((ny, nx), bool), masks={"building": bld})
    scen = {"Baseline": {"levee": z0, "basin": z0, "pump": z0},
            "_opts": {"inundation_depth_m": 0.01, "hazard_level_m2s": 0.01, "hazard_guideline_m2s": 0.5}}
    h = np.zeros((ny, nx)); h[0, 0] = 9.0; h[1, 1:4] = (0.30, 0.10, 0.005); h[2, 2] = 0.20     # 3 cells wet (> 10 mm) besides the building
    hz = np.zeros((ny, nx)); hz[1, 1] = 0.9; hz[2, 2] = 0.2
    r = SimpleNamespace(h_max=h, hazard_max=hz, storage=np.array([0.0, 3.0, 5.0, 4.0]), q_surge=np.array([0.0, 1.5, 0.5]),
                        volumes={"surge_in": 12.0}, mass_error_pct=1e-13)
    m = sweep_metrics(c, r, scen)
    assert abs(m["inundation_volume_m3"] - (0.30 + 0.10 + 0.005 + 0.20) * 4.0) < 1e-12            # the building cell (9 m) is excluded
    assert m["inundated_area_m2"] == 3 * 4.0 and m["hazard_area_m2"] == 1 * 4.0 and m["hazard_area_low_m2"] == 2 * 4.0
    assert m["peak_stored_volume_m3"] == 5.0 and m["overtopping_volume_m3"] == 12.0 and m["peak_overtopping_m3s"] == 1.5
    assert abs(m["peak_depth_m"] - 0.30) < 1e-12 and abs(m["peak_hazard_m2s"] - 0.9) < 1e-12
    return "inundation volume = sum of peak depths x cell area on the evaluation mask; hazard areas above 0.5 and 0.01 m2/s; overtopping volume and peak"


@_selftest
def test_denormal_film_no_overflow():
    z, _, h0 = _box(3, 3, 1e-300)                                      # a denormal film: 1/S used to overflow
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        r = simulate(z, _p(t_end=5.0), rain_fn=lambda t: 0.0, h0=h0, gauge=(0, 0))
    assert np.isfinite(r.h_final).all() and r.h_final.min() >= 0.0
    return "no overflow / invalid / divide-by-zero on a denormal film"


@_selftest
def test_calibration_acceptance_rule():
    t = np.linspace(0.0, 3600.0, 361)
    bell = np.exp(-0.5 * ((t - 1200.0) / 500.0) ** 2)
    res = SimpleNamespace(t=t, q_out=0.30 * bell, h_gauge=0.1 * bell, h_gauges=(0.1 * bell)[:, None],
                          q_gates={"gate1": 0.05 * bell, "gate2": 0.18 * bell, "gateN": 0.07 * bell})
    ser = {"q_total": res.q_out, "depth_canteen": res.h_gauge, "q_gate1": res.q_gates["gate1"],
           "q_gate2": res.q_gates["gate2"], "q_gateN": res.q_gates["gateN"]}
    obs = {k: (t[::6], v[::6]) for k, v in ser.items()}
    obs["q_gate1"] = (t[::6], 0.70 * ser["q_gate1"][::6])              # one series is 30 % off, the other four are exact
    bench = BenchData(obs, gauge_cells={"depth_canteen": (0, 0)})
    stub = lambda t_end=None, gauge=None, **ov: res                    # same result for any parameters: isolates the rule
    per, mean_nse = score_run(res, bench)
    worst = min(v["nse"] for v in per.values())
    assert mean_nse >= 0.85 > worst, (mean_nse, worst)                 # the situation the rule exists for
    spec = {"n_grid": 2, "refine_iter": 1, "ladder": [["n_scale"]]}
    try:
        calibrate_manning(stub, bench, spec={**spec, "require_each": True}, verbose=False)
        raise AssertionError("require_each: a series below the cutoff was accepted")
    except CalibrationError as e:
        assert e.result is not None and not e.result.passed
    ok = calibrate_manning(stub, bench, spec={**spec, "require_each": False}, verbose=False)
    assert ok.passed
    lax = calibrate_manning(stub, bench, nse_min=0.2, spec={**spec, "require_each": True}, verbose=False)
    assert lax.passed
    return f"mean {mean_nse:.3f} / worst {worst:.3f}: refused with require_each, accepted on the mean, CalibrationError carries .result"


def run_unit_self_tests(strict=True):
    rows, failed = [], 0
    for fn in _TESTS:
        t0 = time.time()
        try:
            msg, ok = fn(), True
        except Exception as e:                                         # an assertion, or anything else that breaks a test
            msg, ok, failed = f"{type(e).__name__}: {e}", False, failed + 1
        rows.append({"test": fn.__name__[5:], "ok": ok, "detail": msg, "s": round(time.time() - t0, 1)})
        print(f"   [{'PASS' if ok else 'FAIL'}] {fn.__name__[5:]:34s} {msg}")
    if failed and strict:
        raise SelfTestError(f"{failed} self-test(s) failed")
    return pd.DataFrame(rows)


def check_campus_runs(c, drivers, p, nse_results=None, strict=True):
    """Self-tests on every campus run: drivers = {driver: {scenario: Result}}."""
    alpha = min(ENGINE_OPTS["alpha"], p.alpha)
    rows = []

    def chk(name, ok, detail):
        rows.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"   [{'PASS' if ok else 'FAIL'}] {name:46s} {detail}")

    sea = east_perimeter_cells(c)
    wall = np.zeros(c.z.shape, bool)
    for r0, r1, c0, c1 in LEVEE_SEGMENTS:
        wall[r0:r1, c0:c1] = True
    chk("seawall cells == surge-attacked cells", np.array_equal(sea, wall), f"{int(sea.sum())} cells")
    worst_mass = 0.0
    for dname, res in drivers.items():
        for sname, r in res.items():
            v = r.volumes
            src = v["initial"] + v["rain"] + v["inflow"] + v["surge_in"]
            err = 100.0 * abs(src - v["out"] - v["infiltrated"] - v["drained"] - v["stored"]) / max(src, 1e-12)   # independent re-computation
            worst_mass = max(worst_mass, err, abs(r.mass_error_pct))
            tag = f"{dname} / {sname}"
            ok = (abs(r.mass_error_pct) < TOL_MASS_PCT and err < TOL_MASS_PCT and r.cfl_max <= alpha + 1e-9
                  and np.isfinite(r.h_final).all() and np.isfinite(r.h_max).all() and r.h_final.min() >= 0.0
                  and r.h_max.min() >= 0.0 and r.h_min_raw >= -1e-9)
            chk(f"{tag}: mass, CFL, h >= 0", ok,
                f"mass {r.mass_error_pct:.1e} % (re-computed {err:.1e} %), Courant {r.cfl_max:.3f} <= {alpha}, min raw h {r.h_min_raw:.1e} m")
            gate_vol = sum(_vol(r.t, q) for q in r.q_gates.values())
            pump_vol = _vol(r.t, r.q_pump) if r.q_pump is not None else 0.0
            sg_vol = _vol(r.t, r.q_surge) if r.q_surge is not None else 0.0
            ok = (abs(_vol(r.t, r.q_out) - v["out"]) < 1e-6 * max(1.0, v["out"]) and abs(pump_vol - v["pumped"]) < 1e-6 * max(1.0, v["pumped"])
                  and abs(sg_vol - v["surge_in"]) < 1e-6 * max(1.0, v["surge_in"]) and gate_vol <= v["out"] + 1e-6 and v["out"] >= v["pumped"] - 1e-9)
            chk(f"{tag}: series integrate to the volumes", ok,
                f"out {v['out']:.1f} (gates {gate_vol:.1f}, pump {v['pumped']:.1f}), surge in {v['surge_in']:.1f} m3")
            if dname == "Rain only":
                chk(f"{tag}: no surge water", v["surge_in"] == 0.0, "surge_in = 0")
    if "Surge + rain" in drivers:
        s = drivers["Surge + rain"]
        chk("surge: the seawall never admits more than the fence",
            s["Eastern Seawall"].volumes["surge_in"] <= s["Baseline"].volumes["surge_in"] + 1e-9,
            f"{s['Eastern Seawall'].volumes['surge_in']:.1f} <= {s['Baseline'].volumes['surge_in']:.1f} m3")
    bad = [r for r in rows if not r["ok"]]
    print(f"   worst mass-closure error over all runs: {worst_mass:.2e} %   (limit {TOL_MASS_PCT:g} %)")
    if bad and strict:
        raise SelfTestError(f"{len(bad)} campus check(s) failed: {[r['check'] for r in bad]}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Dual-hazard Phase 4: rain only  |  surge + rain  over scenarios A-D
# ----------------------------------------------------------------------------
def _slug(s):
    return "_".join("".join(ch if ch.isalnum() else " " for ch in s.lower()).split())


def run_dual_hazard(c, run_fn, params, surge_fn, gauge, t_end, out_dir, scen_opts=None, show=False):
    """Rain-only Baseline -> siting (once) -> all four scenarios under each driver -> tables, figures, CSVs."""
    os.makedirs(out_dir, exist_ok=True)
    print("   rain-only Baseline (also used to site the basins and the pump)")
    base = run_fn(gauge=gauge, t_end=t_end, **params)
    scen = build_scenarios(c, base, scen_opts)
    for k, what in (("Eastern Seawall", "segments (r0, r1, c0, c1)"), ("Retention Basins", "sites (r0, r1, c0, c1)"),
                    ("Seawall + Pump", "pump (row, col, Q m3/s)")):
        print(f"   {k}: {what} = {scen[k]['sites']}")
    drivers = {"Rain only": None}
    if surge_fn is not None:
        drivers["Surge + rain"] = surge_fn
    results, tables, matrix = {}, {}, {}
    for dname, fn in drivers.items():
        print(f"\n   --- driver: {dname} ---")
        sub = os.path.join(out_dir, _slug(dname))
        results[dname] = run_scenarios(c, run_fn, scen, gauge=gauge, t_end=t_end, done={"Baseline": base} if fn is None else None,
                                       surge_fn=fn, **params)
        tab = comparison_table(c, results[dname], scen)
        tables[dname] = tab
        print_table(tab)
        plot_maps(c, results[dname], scen, out_dir=sub, label=dname)
        export_outputs(c, results[dname], scen, tab, out_dir=sub)
        if fn is not None:
            t = results[dname]["Baseline"].t
            plot_surge_forcing(c, scen, t, results[dname]["Baseline"].surge_level, out_dir=sub)
        if show:
            plt.show()
        else:
            plt.close("all")
        for col in tab.columns:
            matrix[f"{dname} | {col}"] = tab[col]
    matrix = pd.DataFrame(matrix)
    matrix.to_csv(f"{out_dir}/scenario_comparison.csv")                  # both drivers side by side
    return {"scenarios": scen, "results": results, "tables": tables, "matrix": matrix, "baseline_rain": base}


# ----------------------------------------------------------------------------
# Sensitivity sweeps: metrics of one run, ground-elevation sweep (Check 4), surge-height sweep
# ----------------------------------------------------------------------------
def sweep_metrics(c, r, scen):
    """Flood metrics of one run, judged on the same evaluation mask as the comparison table (domain minus buildings and the
    levee / basin / pump footprints).
      overtopping_volume_m3   surge water that crossed the east perimeter (throughflow of an unlimited sea: read depth and hazard first)
      inundation_volume_m3    sum over the mask of the PEAK depth x cell area (the flood-envelope volume)
      peak_stored_volume_m3   the most water on the campus grid at any one moment
      hazard_area_m2          area with h*|v| above the guideline (0.5 m2/s: people knocked over); hazard_area_low_m2: above 0.01 m2/s"""
    o = scen["_opts"]
    ev = evaluation_mask(c, scen)
    cell = c.dx * c.dy
    return {"overtopping_volume_m3": float(r.volumes.get("surge_in", 0.0)),
            "peak_overtopping_m3s": float(r.q_surge.max()) if r.q_surge is not None else 0.0,
            "peak_stored_volume_m3": float(np.max(r.storage)),
            "inundation_volume_m3": float(r.h_max[ev].sum() * cell),
            "inundated_area_m2": float((r.h_max[ev] > o["inundation_depth_m"]).sum() * cell),
            "peak_depth_m": float(r.h_max[ev].max()),
            "peak_hazard_m2s": float(r.hazard_max[ev].max()),
            "hazard_area_m2": float((r.hazard_max[ev] > o["hazard_guideline_m2s"]).sum() * cell),
            "hazard_area_low_m2": float((r.hazard_max[ev] > o["hazard_level_m2s"]).sum() * cell),
            "mass_error_pct": float(r.mass_error_pct)}


def _ground_cases(spec, base, step):
    """elevations_m: None | list | dict  ->  {case name: ground elevation above MSL (m)}."""
    if spec is None:
        return ground_elevation_cases(base, step)
    if isinstance(spec, dict):
        return {str(k): float(v) for k, v in spec.items()}
    return {f"{float(g):g} m": float(g) for g in spec}


def run_ground_sweep(c, run_fn, params, scen, sea_opts, cases, heights, names, gauge, t_ref, t_end, out_dir,
                     rain_only=None, reuse=None, base_ground=None):
    """
    Check 4: the same surge + rain storm for every ground elevation above MSL in `cases` (and every surge height in `heights`),
    for every scenario in `names`.  Only the sea level changes: z_msl = mean east ground - elevation, so a lower elevation puts the
    sea higher against the same fence / seawall.  rain_only = {scenario: Result} of the rain-only driver (the part of the flooding that
    does not depend on the sea); reuse = {(elevation, height, scenario): Result} of runs that already exist.
    Returns (summary DataFrame, {key: Result}).
    """
    rows, results = [], {}
    for gname, g in cases.items():
        for hgt in heights:
            fn, info = make_sea_level_fn(c, {**sea_opts, "ground_above_msl_m": g, "surge_peak_m": float(hgt), "target_peak_stage_m": None}, t_ref, t_end)
            for n in names:
                key = (round(g, 6), round(float(hgt), 6), n)
                r = (reuse or {}).get(key)
                reused = r is not None
                if r is None:
                    s = scen[n]
                    r = run_fn(z=s["z"], infil=s["infil"], crest=s["crest"], pump_q=s["pump_q"], gauge=gauge, t_end=t_end, surge_fn=fn, **params)
                results[key] = r
                m = sweep_metrics(c, r, scen)
                row = {"case": gname, "ground_above_msl_m": g, "surge_peak_m": float(hgt), "scenario": n,
                       "peak_stage_m": info["peak_stage_m"], "head_over_fence_m": info["head_over_fence_m"],
                       "head_over_seawall_m": info["head_over_seawall_m"], "hours_above_fence": info["hours_above_fence"],
                       "hours_above_seawall": info["hours_above_seawall"], **m}
                if rain_only is not None and n in rain_only:
                    m0 = sweep_metrics(c, rain_only[n], scen)
                    row["inundation_volume_rain_only_m3"] = m0["inundation_volume_m3"]
                    row["added_by_surge_m3"] = m["inundation_volume_m3"] - m0["inundation_volume_m3"]
                rows.append(row)
                print(f"   ground {g:.2f} m  surge {hgt:.2f} m  {n:16s} stage {info['peak_stage_m']:+.2f} m | overtopping {m['overtopping_volume_m3']:9.1f} m3 "
                      f"| inundation {m['inundation_volume_m3']:7.1f} m3 | hazard > guideline {m['hazard_area_m2']:7.1f} m2"
                      f"{'  (reused)' if reused else f'  [{r.runtime_s:.0f} s]'}")
    df = pd.DataFrame(rows)
    b = base_ground if base_ground is not None else cases.get("Baseline")
    if b is not None:                                                    # % change against the baseline elevation (same scenario, same surge)
        for col, name in (("overtopping_volume_m3", "overtopping_change_pct"), ("inundation_volume_m3", "inundation_volume_change_pct"),
                          ("hazard_area_m2", "hazard_area_change_pct"), ("peak_hazard_m2s", "peak_hazard_change_pct")):
            ref = df[np.isclose(df.ground_above_msl_m, b)].set_index(["scenario", "surge_peak_m"])[col]
            base_v = ref.reindex(pd.MultiIndex.from_frame(df[["scenario", "surge_peak_m"]])).to_numpy()
            df[name] = np.where(base_v > 0, 100.0 * (df[col] - base_v) / np.where(base_v > 0, base_v, 1.0), np.nan)
    df.round(4).to_csv(f"{out_dir}/ground_sweep.csv", index=False)
    plot_ground_sweep(df, cases, path=f"{out_dir}/ground_sweep.png")
    return df, results


def plot_ground_sweep(df, cases, path=None):
    """Overtopping volume, flood-envelope volume and hazard area against ground elevation (rows = surge heights)."""
    apply_viz_style()
    hs = sorted(df.surge_peak_m.unique())
    mets = [("overtopping_volume_m3", "surge water over the east edge (m3)"), ("inundation_volume_m3", "inundation volume (m3)"),
            ("hazard_area_m2", "area with h*|v| > 0.5 m2/s (m2)")]
    fig, axs = plt.subplots(len(hs), 3, figsize=(10.2, 2.9 * len(hs)), constrained_layout=True, squeeze=False)
    short = {k: k.split(" ")[0].lower() for k in cases}
    for i, hgt in enumerate(hs):
        for j, (col, lab) in enumerate(mets):
            ax = axs[i, j]
            for n in df.scenario.unique():
                d = df[(df.scenario == n) & (df.surge_peak_m == hgt)].sort_values("ground_above_msl_m")
                ax.plot(d.ground_above_msl_m, d[col], "o-", color=VIZ["scen"].get(n, VIZ["ink2"]), lw=2.0, ms=5, label=n)
            ax.yaxis.grid(True); ax.set_axisbelow(True)
            ax.set_xticks(sorted(df.ground_above_msl_m.unique()))
            ax.set_xticklabels([f"{g:.1f}" for g in sorted(df.ground_above_msl_m.unique())])
            ax.set_ylim(bottom=0)
            if i == len(hs) - 1:
                ax.set_xlabel("ground above MSL (m)")
            ax.set_title(lab if i == 0 else "", loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"surge {hgt:.1f} m" if len(hs) > 1 else "")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def check_sweep_runs(results, p, strict=True):
    """Self-tests on every sweep run (mass, CFL, h >= 0) and the physical ordering: a lower sea never admits more surge."""
    alpha = min(ENGINE_OPTS["alpha"], p.alpha)
    bad = []
    for (g, h, n), r in results.items():
        if not (abs(r.mass_error_pct) < TOL_MASS_PCT and r.cfl_max <= alpha + 1e-9 and np.isfinite(r.h_max).all() and r.h_final.min() >= 0.0
                and r.h_min_raw >= -1e-9):
            bad.append(f"mass/CFL/depth: ground {g}, surge {h}, {n}")
    for n in sorted({k[2] for k in results}):
        for h in sorted({k[1] for k in results}):
            seq = sorted((k[0], r.volumes["surge_in"]) for k, r in results.items() if k[1] == h and k[2] == n)
            for (g0, v0), (g1, v1) in zip(seq[:-1], seq[1:]):            # ground g0 < g1: the higher ground must admit no more
                if v1 > v0 * 1.005 + 1e-6:
                    bad.append(f"ordering: {n}, surge {h}: ground {g1} admits {v1:.1f} m3 > ground {g0} {v0:.1f} m3")
    worst = max((abs(r.mass_error_pct) for r in results.values()), default=0.0)
    print(f"   [{'PASS' if not bad else 'FAIL'}] ground sweep: {len(results)} runs, worst mass error {worst:.2e} %, "
          f"overtopping never increases with higher ground" + ("" if not bad else f" -> {bad}"))
    if bad and strict:
        raise SelfTestError(f"sweep check failed: {bad}")
    return not bad


def run_surge_sweep(c, run_fn, params, scen, heights, names, gauge, t_end, out_dir, fn_factory, thresholds=None,
                    xlabel="peak storm-surge height (m)"):
    """Surge-height stress test (e.g. 0.6 ... 1.4 m): fn_factory(h) -> (z_surge fn, info).  thresholds = {label: x} vertical guide lines."""
    apply_viz_style()
    rows = []
    for h in heights:
        fn, info = fn_factory(h)
        for n in names:
            s = scen[n]
            r = run_fn(z=s["z"], infil=s["infil"], crest=s["crest"], pump_q=s["pump_q"], gauge=gauge, t_end=t_end, surge_fn=fn, **params)
            rows.append({"surge_height_m": h, "peak_stage_m": info["peak_stage_m"], "scenario": n, **sweep_metrics(c, r, scen),
                         "left_on_campus_m3": r.volumes["stored"]})
            print(f"   sweep surge {h:.2f} m (stage {info['peak_stage_m']:+.2f} m)  {n:16s} surge inflow {r.volumes['surge_in']:9.1f} m3")
    df = pd.DataFrame(rows)
    df.round(4).to_csv(f"{out_dir}/surge_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 3.9), constrained_layout=True)
    for n in names:
        d = df[df.scenario == n]
        ax.plot(d.surge_height_m, d.overtopping_volume_m3, "o-", color=VIZ["scen"][n], lw=2.0, ms=5)
        ax.annotate(n, (d.surge_height_m.iloc[-1], d.overtopping_volume_m3.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=VIZ["ink2"], va="center", annotation_clip=False)
    for lab, x in (thresholds or {}).items():
        ax.axvline(x, color=VIZ["axis"], lw=1.0)
        ax.annotate(lab, (x, ax.get_ylim()[1]), xytext=(3, -10), textcoords="offset points", fontsize=8, color=VIZ["muted"])
    ax.set_xlabel(xlabel); ax.set_ylabel("surge water entering the campus (m3)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Stress test: surge inflow against surge height", loc="left")
    fig.savefig(f"{out_dir}/surge_sweep.png", dpi=140, bbox_inches="tight")
    return df


# ----------------------------------------------------------------------------
# main()
# ----------------------------------------------------------------------------
def main(run=None, surge=None, scen_opts=None):
    T0 = time.time()
    cfg = {**RUN, **(run or {})}
    sg = {**SURGE, **(surge or {})}
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    apply_viz_style()
    stamp = lambda s: print(f"\n=== {s}   [{time.time() - T0:5.0f} s]")
    for f in (cfg["landuse_csv"], cfg["bench_csv"]):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found: upload it next to the notebook (Colab: left panel > Files)")
    manifest = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(), "numpy": np.__version__,
                "run": {k: v for k, v in cfg.items()}, "surge": sg, "engine_opts": dict(ENGINE_OPTS), "scenario_opts": dict(SCENARIO_OPTS)}

    # 0 ---- self-tests on synthetic grids
    if cfg["run_self_tests"]:
        stamp("0  self-tests on synthetic grids")
        manifest["unit_tests"] = run_unit_self_tests(cfg["strict"]).to_dict("records")
        print("   forcing code (IDF storm, tide, sea level):")
        manifest["forcing_tests"] = run_forcing_self_tests(cfg["strict"]).to_dict("records")

    # 1 ---- campus and rig record
    stamp("1  campus and rig record")
    c = load_lipay_campus(cfg["landuse_csv"], slope_w=cfg["slope_w"])
    p, storm = Params(), Storm()
    bench = assign_gauges(c, load_bench_csv(cfg["bench_csv"], q_unit_factor=cfg["bench_q_unit_factor"]))
    for w in check_bench(bench, storm):
        print("   WARNING:", w)
    run_cal = make_runner(c, hyetograph_from_inflow(bench, c=c), p)       # rig inflow spread over the site as rain

    # 2 ---- calibration (strict) or frozen parameters
    if cfg["recalibrate"]:
        stamp("2  calibration (strict: every series NSE >= %.2f)" % CALIBRATION["nse_min"])
        ENGINE_OPTS.update(cfg["calibration_start"])
        try:
            cal = calibrate_manning(run_cal, bench, spec={"ladder": [cfg["calibration_free"]], "nm_maxfev": cfg["calibration_maxfev"]})
        except CalibrationError as e:
            print("   CalibrationError:", e)
            if cfg["strict"]:
                raise
            cal = e.result
        params = dict(cal.params)
        cal.table.to_csv(f"{out}/calibration_trials.csv", index=False)
    else:
        stamp("2  frozen calibrated parameters")
        params = dict(FROZEN_PARAMS)
    print("   parameters:", {k: round(v, 4) for k, v in params.items()})
    manifest["params"] = params

    # 3 ---- hydrograph diagnostics on all active series
    stamp("3  hydrograph diagnostics (model vs rig, prototype scale)")
    r = run_cal(t_end=cfg["t_end_diag"], gauge=gauge_list(bench), **params)
    diag = hydrograph_diagnostics(r, bench)
    print(diag.to_string(index=False))
    diag.to_csv(f"{out}/hydrograph_diagnostics.csv", index=False)
    per, m_all = score_run(r, bench)
    worst = min(v["nse"] for v in per.values())
    ok_nse = all(v["nse"] > CALIBRATION["nse_min"] for v in per.values())
    print(f"   mean NSE {m_all:.3f} | worst {worst:.3f} | every series > {CALIBRATION['nse_min']}: {ok_nse}")
    manifest["nse"] = {"mean": m_all, "worst": worst, "per_series": {k: v["nse"] for k, v in per.items()}}
    plot_calibration(bench, CalResult(params, m_all, per, pd.DataFrame(), "all series", ok_nse, 1, r, cfg["t_end_diag"], worst),
                     path=f"{out}/calibration.png", title="Calibrated model vs the balanced rig record (Froude-scaled, 1:95)")
    if cfg["show_figures"]:
        plt.show()
    else:
        plt.close("all")
    if not ok_nse and cfg["strict"]:
        raise CalibrationError(f"NSE cutoff not met: { {k: round(v['nse'], 3) for k, v in per.items()} }", None)

    # 4 ---- Phase 4: rain only | surge + rain
    stamp("4  Phase 4: scenarios A-D under rain only and under surge + rain")
    rc = cfg["rain"]
    if rc["source"] in ("pagasa_ridf", "pagasa_idf"):                   # PAGASA Iba RIDF -> Alternating Block -> central window
        if rc["source"] == "pagasa_ridf":
            ridf_unit_check(verbose=True)                                # the unit of D decides the whole storm: minutes (plausible) vs hours
            compare_rain_sources().to_csv(f"{out}/rain_source_comparison.csv", index=False)
        full, win = design_storm(rc)
        rain_fn, t_end, t_ref = hyetograph_rain_fn(win), win.duration_s + rc["tail_s"], win.peak_time_s
        hyetograph_table(full).to_csv(f"{out}/design_hyetograph_24h.csv", index=False)
        ridf_depth_table(d_unit=rc.get("d_unit")).to_csv(f"{out}/ridf_design_depths_mm.csv")
        plot_hyetograph(full, win, path=f"{out}/design_hyetograph.png")
        if cfg["show_figures"]:
            plt.show()
        else:
            plt.close("all")
    else:                                                               # >>> DEMO <<< triangular placeholder storm
        full = win = None
        rain_fn, t_end, t_ref = triangular_hyetograph(storm), cfg["t_end"], storm.tp
    if not sg["enabled"]:
        surge_fn, info = None, None
    elif sg["source"] == "subic":
        surge_fn, info = make_sea_level_fn(c, sg["sea"], t_ref, t_end)
    else:
        surge_fn, info = make_surge_fn(c, sg)
        e = east_perimeter_cells(c)
        print("   east-side surge: peak sea level %.2f m (%+.2f m above the mean east ground %.2f m); fence crest %+.2f m, seawall crest %+.2f m"
              % (info["peak_level_m"], info["peak_stage_m"], info["east_ground_m"], float(c.crest["E"][e].mean()) - info["east_ground_m"],
                 float(c.crest["E"][e].mean()) - info["east_ground_m"] + SCENARIO_OPTS["levee_height_m"]))
    describe_forcing(full, win, info)
    if info:
        manifest["surge_info"] = {k: v for k, v in info.items() if k != "series"}
        if "series" in info:
            s_ = info["series"]
            pd.DataFrame({"time_min": s_["t_s"] / 60.0, "offshore_level_msl_m": s_["level_msl_m"], "z_sea_m": s_["z_sea_m"],
                          "stage_above_east_ground_m": s_["z_sea_m"] - info["east_ground_m"],
                          "msl_baseline_m": s_["msl_m"], "tide_m": s_["tide_m"], "surge_m": s_["surge_m"]}).round(4).to_csv(
                f"{out}/sea_boundary_components.csv", index=False)
            if sg["source"] == "subic":
                surge_height_sweep(sg["sea"], SURGE_SWEEP_M, t_ref, t_end).to_csv(f"{out}/offshore_levels_by_surge_height.csv", index=False)
                plot_offshore_levels(c, sg["sea"], SURGE_SWEEP_M, _ground_cases(cfg["ground_sweep"]["elevations_m"], sg["sea"]["ground_above_msl_m"],
                                                                                cfg["ground_sweep"]["elevation_step_m"]),
                                     path=f"{out}/offshore_levels_vs_crests.png")
                plt.close("all")
    manifest["rain_storm"] = None if full is None else {"source": full.meta.get("depth_source"), "return_period_yr": full.T_yr,
                                                        "depth_mm_24h": full.depth_mm, "dt_min": full.dt_min,
                                                        "peak_mm_h": float(full.i_mm_h.max()), "window_depth_mm": win.depth_mm, "t_end_s": t_end}
    if full is not None and rc["source"] == "pagasa_ridf":
        manifest["ridf_fit"] = {"a": RIDF_IBA.a, "b": RIDF_IBA.b, "K": RIDF_IBA.K, "N": RIDF_IBA.N, "max_rel_err": RIDF_IBA.max_rel_err,
                                "d_unit": rc["d_unit"]}
    run = make_runner(c, rain_fn, p)
    gauge = pick_gauge(c)
    ph4 = run_dual_hazard(c, run, params, surge_fn, gauge, t_end, out, scen_opts, show=cfg["show_figures"])

    # 5 ---- self-tests on every campus run
    stamp("5  self-tests on every campus run")
    chk = check_campus_runs(c, ph4["results"], p, strict=cfg["strict"])
    manifest["campus_checks"] = chk.to_dict("records")

    # 6 ---- sensitivity sweeps: ground elevation above MSL (Check 4) and surge height
    gs = cfg["ground_sweep"]
    if gs["enabled"] and surge_fn is not None and sg["source"] == "subic":
        stamp("6a ground-elevation sweep: surge + rain at %s m above MSL" % ", ".join(
            f"{g:g}" for g in _ground_cases(gs["elevations_m"], sg["sea"]["ground_above_msl_m"], gs["elevation_step_m"]).values()))
        base_g, base_h = sg["sea"]["ground_above_msl_m"], sg["sea"]["surge_peak_m"]
        cases = _ground_cases(gs["elevations_m"], base_g, gs["elevation_step_m"])
        heights = list(gs["surge_heights_m"]) if gs["surge_heights_m"] else [base_h]
        print("   sea geometry before any flow run (peak stage above the east ground; negative head = below the crest):")
        geo = ground_sweep_geometry(c, sg["sea"], cases, heights, t_ref, t_end)
        print(geo.to_string(index=False))
        geo.to_csv(f"{out}/ground_sweep_geometry.csv", index=False)
        reuse = {}
        if sg["sea"].get("target_peak_stage_m") is None:                 # the base-case runs of Phase 4 are the same runs: do not repeat them
            reuse = {(round(base_g, 6), round(float(base_h), 6), n): ph4["results"]["Surge + rain"][n] for n in gs["scenarios"]}
        gdf, gres = run_ground_sweep(c, run, params, ph4["scenarios"], sg["sea"], cases, heights, gs["scenarios"], gauge, t_ref, t_end, out,
                                     rain_only=ph4["results"]["Rain only"], reuse=reuse, base_ground=base_g)
        check_sweep_runs(gres, p, strict=cfg["strict"])
        manifest["ground_sweep"] = gdf.round(4).to_dict("records")
        show = ["case", "scenario", "surge_peak_m", "peak_stage_m", "overtopping_volume_m3", "inundation_volume_m3", "peak_stored_volume_m3",
                "hazard_area_m2", "peak_hazard_m2s", "inundated_area_m2"]
        print(gdf[show].round(2).to_string(index=False))
        if cfg["show_figures"]:
            plt.show()
        else:
            plt.close("all")
    if cfg["surge_sweep_heights_m"] and surge_fn is not None:
        stamp("6b surge-height sweep")
        if sg["source"] == "subic":
            fac = lambda h: make_sea_level_fn(c, {**sg["sea"], "surge_peak_m": float(h), "target_peak_stage_m": None}, t_ref, t_end)
            _, i0 = fac(0.0)                                             # surge heights at which the sea reaches the crests (tide + baseline alone first)
            thr = {"fence overtopped": -i0["head_over_fence_m"], "seawall overtopped": -i0["head_over_seawall_m"]}
            xl = "peak storm-surge height above the tide (m)"
        else:
            fac, thr, xl = (lambda pk: make_surge_fn(c, {**sg, "peak_stage_m": pk})), None, "peak sea level (m above the mean east ground)"
        run_surge_sweep(c, run, params, ph4["scenarios"], cfg["surge_sweep_heights_m"], cfg["surge_sweep_scenarios"], gauge, t_end, out,
                        fac, thr, xl)
    stamp("7  export")
    np.savez_compressed(f"{out}/scenario_fields_all.npz", **{
        f"{_slug(d)}__{_slug(n)}__{k}": getattr(r_, k) for d, rs in ph4["results"].items() for n, r_ in rs.items()
        for k in ("h_max", "v_max", "hazard_max", "h_final")})
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["elapsed_s"] = round(time.time() - T0)
    with open(f"{out}/run_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("   files in", out + ":")
    for root, _, files in os.walk(out):
        for f in sorted(files):
            print("     ", os.path.join(root, f))
    print(f"\nDONE in {time.time() - T0:.0f} s")
    return {"campus": c, "params": params, "bench": bench, "diagnostics": diag, "phase4": ph4, "checks": chk, "manifest": manifest}


if AUTO_RUN:
    RESULTS = main()
