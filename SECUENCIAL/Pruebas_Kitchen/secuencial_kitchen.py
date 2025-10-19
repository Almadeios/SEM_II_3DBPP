# ------------------------------------------------------------
# 3DBPP - Heurística secuencial con buffer y caída
# Autor: Diego Augusto Villalobos Ruiz
# Curso: Seminario de Investigación II
#
# Origen y atribuciones:
# - Dataset y rutas: basadas en Zhao et al. (2023), que proveen id2shape.pt,
#   test_sequence.pt y mallas con VHACD en 'shape_vhacd'.
# - Colisiones y mallas: se usa la librería trimesh y su CollisionManager.
# - Orientaciones estables: se invoca trimesh.poses.compute_stable_poses;
#   es una función de TRIMESH. El fallback de rotaciones ortogonales es implementación propia.
# - Buffer de candidatos: inspirado en el "candidate buffer K" de Zhao et al. (2023),
#   adaptado aquí como ventana local (BUFFER_SIZE) y selección codiciosa por score (sin RL).
# - Caída por gravedad + heightmap: implementación propia con lz (percentil 90) y
#   verificación geométrica de colisión (sin dinámica).
# - Criterio de score y micro-slide: diseño propio para refinar posición local.
#
# Notas:
# - Este archivo integra librerías de terceros (trimesh, numpy, torch, tqdm)
#   bajo sus respectivas licencias.
#
# Referencias:
# [1] Zhao, et al. (2023). "Learning to Pack by Reasoning About Stability."
# [2] Trimesh library: poses.compute_stable_poses, CollisionManager.
# ------------------------------------------------------------

# secuencial_kitchen.py
import os
import json
import numpy as np
import torch
import trimesh
from trimesh.collision import CollisionManager

# === Barra de progreso ===
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, *a, **k):  # fallback silencioso
        class Dummy:
            def __init__(self, it): self.it=it
            def __iter__(self): return iter(self.it)
            def update(self, *a, **k): pass
            def set_postfix(self, *a, **k): pass
            def close(self): pass
        return Dummy(x)

# -------------------- Rutas --------------------
# Rutas y archivos del dataset de Zhao et al. (2023).
# id2shape.pt y test_sequence.pt provienen de su distribución;
# aquí se consumen para reproducibilidad de secuencias.
BASE_DIR = "dataset/kitchen"
OBJ_DIR = os.path.join(BASE_DIR, "shape_vhacd")
SEQUENCE_PATH = os.path.join(BASE_DIR, "test_sequence.pt")
ID2NAME_PATH = os.path.join(BASE_DIR, "id2shape.pt")
OUTPUT_JSON = "SECUENCIAL/Pruebas_Kitchen/solucion_secuencial_kitchen.json"

# ---------------- Parámetros del contenedor ----------------
CONTAINER_DIMS = np.array([320, 320, 300], dtype=float) / 1000.0  # metros
STEP = 0.01   # 1 cm para curvas/irregularidades finas
EPS  = 1e-6   # tolerancia numérica

# ---------------- Parámetros del buffer ----------------
# BUFFER_SIZE: ventana de candidatos inspirada en el "buffer K" de Zhao et al. (2023).
# Adaptación local: cola fija + selección codiciosa por score.
BUFFER_SIZE = 6
BUFFER_SIZE = max(1, min(10, int(BUFFER_SIZE)))      # rango seguro 1..10

# ---------------- Cargar datos del dataset ----------------
id2name = torch.load(ID2NAME_PATH, map_location="cpu")
sequence_data = torch.load(SEQUENCE_PATH, map_location="cpu", weights_only=False)
secuencia = sequence_data[0]
nombres_shapes = [id2name[int(i)] for i in secuencia]

# ==========================================================
#                     Heightmap helpers
# ==========================================================
# Heightmap 2D: implementación propia (discretización por STEP).
NX = max(1, int(np.floor(CONTAINER_DIMS[0] / STEP)) + 1)
NY = max(1, int(np.floor(CONTAINER_DIMS[1] / STEP)) + 1)

def world_to_idx(x, y):
    ix = int(np.floor(x / STEP))
    iy = int(np.floor(y / STEP))
    ix = max(0, min(NX - 1, ix))
    iy = max(0, min(NY - 1, iy))
    return ix, iy

def rect_to_idrange(xmin, xmax, ymin, ymax):
    ix0, iy0 = world_to_idx(max(0.0, xmin + EPS), max(0.0, ymin + EPS))
    ix1, iy1 = world_to_idx(max(0.0, xmax - EPS), max(0.0, ymax - EPS))
    ix0, ix1 = min(ix0, ix1), max(ix0, ix1)
    iy0, iy1 = min(iy0, iy1), max(iy0, iy1)
    return ix0, ix1, iy0, iy1

# ==========================================================
#                    Utilidades de malla
# ==========================================================
# load_mesh_cached: carga y guarda en caché mallas 3D para evitar lecturas repetidas del disco.
# inside_container_bounds: verifica que el objeto esté completamente dentro del contenedor.
# CollisionManager: módulo de trimesh usado para detectar colisiones entre objetos.
def load_mesh_cached(path, cache):
    if path in cache:
        return cache[path]
    m = trimesh.load(path, force='mesh')
    if not isinstance(m, trimesh.Trimesh):
        m = m.dump().sum()
    mesh = m
    mesh_size = mesh.extents.copy()
    mesh_offset = mesh.bounds[0].copy()
    cache[path] = (mesh, mesh_size, mesh_offset)
    return cache[path]

def inside_container_bounds(mesh_world):
    mins, maxs = mesh_world.bounds
    if np.any(mins < -EPS): return False
    if np.any(maxs - CONTAINER_DIMS > EPS): return False
    return True

# ---------- Poses estables (trimesh) con fallback ----------
# compute_stable_orientations:
# - Usa trimesh.poses.compute_stable_poses (TRIMESH) cuando está disponible (atribución).
# - Fallback ortogonal (Rx/Ry/Rz 90°): implementación propia para cubrir 3–4 poses discretas.
def compute_stable_orientations(mesh, max_poses=4):
    """
    Devuelve lista de pares (mesh_oriented, T_orient) ordenadas por probabilidad.
    T_orient es la 4x4 que orienta el mesh ORIGINAL a esa pose estable.
    Si falla, usa 4 rotaciones ortogonales como backup.
    """
    oriented = []
    try:
        from trimesh.poses import compute_stable_poses
        Ts, probs = compute_stable_poses(mesh, sigma=0.0, n_samples=1)
        order = np.argsort(-probs)[:max_poses]
        for i in order:
            m = mesh.copy()
            m.apply_transform(Ts[i])
            oriented.append((m, Ts[i]))
    except Exception:
        def _Rx90():
            M = np.eye(4); M[1,1]=0.0; M[1,2]=-1.0; M[2,1]=1.0; M[2,2]=0.0; return M
        def _Ry90():
            M = np.eye(4); M[0,0]=0.0; M[0,2]=1.0; M[2,0]=-1.0; M[2,2]=0.0; return M
        def _Rz90():
            M = np.eye(4); M[0,0]=0.0; M[0,1]=-1.0; M[1,0]=1.0; M[1,1]=0.0; return M
        Rs = [np.eye(4), _Rx90(), _Ry90(), _Rz90()]
        for R in Rs[:max_poses]:
            m = mesh.copy()
            m.apply_transform(R)
            oriented.append((m, R))
    return oriented

# ==========================================================
#                Caída (heightmap) + reglas
# ==========================================================
# Reglas de soporte (heurística propia).
MIN_SUPPORT_FRAC = 0.30  # >=30% del footprint debe estar a ~lz
SUPPORT_TOL = 0.5 * STEP # tolerancia alrededor de lz para "soporte"

def compute_lz_and_support(heightmap, xmin, xmax, ymin, ymax):
    ix0, ix1, iy0, iy1 = rect_to_idrange(xmin, xmax, ymin, ymax)
    patch = heightmap[ix0:ix1+1, iy0:iy1+1]
    if patch.size == 0:
        return 0.0, 0.0, 0.0, (ix0, ix1, iy0, iy1)
    # lz robusto: percentil 90 para evitar picos (diseño propio)
    lz = float(np.percentile(patch, 90.0))
    # fracción de celdas "en soporte"
    support_mask = np.abs(patch - lz) <= SUPPORT_TOL
    support_frac = float(np.mean(support_mask))
    return lz, support_frac, patch, (ix0, ix1, iy0, iy1)

def candidate_score(delta_h, patch, lz):
    # Score propio: penaliza elevación y rugosidad local
    if isinstance(patch, float):
        rough = 0.0
    else:
        rough = float(np.mean(np.abs(lz - patch)))
    lam = 0.01
    return (delta_h + lam * rough, )

def best_pos_with_drop_for_oriented(mesh_oriented, T_orient, scene, current_height, heightmap):
    """
    Exploración XY con caída usando lz (percentil 90) + soporte mínimo.
    Aplica micro-slide en vecindad si no incrementa Δh. (implementación propia)
    Devuelve (pos_world, score, mesh_world, used_size, (ix0,ix1,iy0,iy1), T_world) o (None,...)
    """
    best = (None, None, None, None, None, None)

    # Datos de esta orientación
    size = mesh_oriented.extents.copy()
    offset = mesh_oriented.bounds[0].copy()

    limits = np.maximum(CONTAINER_DIMS - size, 0.0)

    for y in np.arange(0, limits[1] + 1e-6, STEP):
        for x in np.arange(0, limits[0] + 1e-6, STEP):
            # Footprint XY en mundo (AABB de esta orientación)
            xmin = x; xmax = x + size[0]
            ymin = y; ymax = y + size[1]

            # Caída + soporte (heurística)
            lz, support_frac, patch, (ix0, ix1, iy0, iy1) = compute_lz_and_support(heightmap, xmin, xmax, ymin, ymax)
            if support_frac < MIN_SUPPORT_FRAC:
                continue

            z = lz + EPS
            tf = np.eye(4); tf[:3, 3] = [x, y, z] - offset
            test = mesh_oriented.copy()
            test.apply_transform(tf)

            if not inside_container_bounds(test): continue
            if scene.in_collision_single(test):   continue

            top_z = float(test.bounds[1][2])
            delta_h = max(0.0, top_z - current_height)
            sc = candidate_score(delta_h, patch, lz)

            pos_world = [x, y, z] - offset
            T_world = tf @ T_orient
            cand = (pos_world, sc, test, size.copy(), (ix0, ix1, iy0, iy1), T_world)
            if (best[1] is None) or (sc < best[1]):
                best = cand

    # Micro-slide (refinamiento local, diseño propio)
    if best[0] is not None:
        base_pos, base_sc, base_mesh, used_size, base_idx, base_T_world = best
        base_top_z = float(base_mesh.bounds[1][2])
        base_delta_h = max(0.0, base_top_z - current_height)
        offset = mesh_oriented.bounds[0].copy()
        x0, y0, z0 = np.array(base_pos) + offset

        neighbors = [(x0 + STEP, y0), (x0 - STEP, y0), (x0, y0 + STEP), (x0, y0 - STEP)]
        for (xn, yn) in neighbors:
            if xn < 0 or yn < 0 or xn > (CONTAINER_DIMS[0] - used_size[0] + 1e-9) or yn > (CONTAINER_DIMS[1] - used_size[1] + 1e-9):
                continue

            xmin = xn; xmax = xn + used_size[0]
            ymin = yn; ymax = yn + used_size[1]
            lz, support_frac, patch, (ix0, ix1, iy0, iy1) = compute_lz_and_support(heightmap, xmin, xmax, ymin, ymax)
            if support_frac < MIN_SUPPORT_FRAC:
                continue

            zn = lz + EPS
            tf = np.eye(4); tf[:3, 3] = [xn, yn, zn] - offset
            test_n = mesh_oriented.copy()
            test_n.apply_transform(tf)

            if not inside_container_bounds(test_n): continue
            if scene.in_collision_single(test_n):   continue

            top_z_n = float(test_n.bounds[1][2])
            delta_h_n = max(0.0, top_z_n - current_height)
            if delta_h_n > base_delta_h + 1e-12:
                continue

            sc_n = candidate_score(delta_h_n, patch, lz)
            if sc_n < base_sc:
                T_world_n = tf @ T_orient
                best = ([xn, yn, zn] - offset, sc_n, test_n, used_size, (ix0, ix1, iy0, iy1), T_world_n)
                base_pos, base_sc, base_mesh, used_size, base_idx, base_T_world = best

    return best

def best_feasible_position_with_drop_and_stableposes(mesh, scene, current_height, heightmap):
    """
    Para la pieza: prueba 3–4 poses estables (o fallback) y elige la mejor.
    Devuelve: (pos_world, score, mesh_world, used_size, idxs, T_world) o (None,...)
    """
    best_global = (None, None, None, None, None, None)
    for (m_oriented, T_orient) in compute_stable_orientations(mesh, max_poses=4):
        cand = best_pos_with_drop_for_oriented(m_oriented, T_orient, scene, current_height, heightmap)
        if cand[0] is not None:
            if (best_global[1] is None) or (cand[1] < best_global[1]):
                best_global = cand
    return best_global

# ==========================================================
#                    Proceso con buffer
# ==========================================================
placed = []
scene = CollisionManager()
mesh_cache = {}
buffer = []
idx = 0
no_fit_rounds = 0

heightmap = np.zeros((NX, NY), dtype=np.float64)

volumen_total = np.prod(CONTAINER_DIMS)
volumen_usado = 0.0
current_height = 0.0

pbar = tqdm(total=len(nombres_shapes), desc="Empaquetando objetos", ncols=90)

while (idx < len(nombres_shapes)) or buffer:
    # Rellenar buffer
    while idx < len(nombres_shapes) and len(buffer) < BUFFER_SIZE:
        name = nombres_shapes[idx]
        path = os.path.join(OBJ_DIR, name)
        mesh, mesh_size, mesh_offset = load_mesh_cached(path, mesh_cache)
        buffer.append({
            "name": name,
            "path": path,
            "mesh": mesh,
            "mesh_size": mesh_size,
            "mesh_offset": mesh_offset
        })
        idx += 1

    if not buffer:
        break

    # Evaluar mejor colocación entre elementos del buffer
    best_choice = None  # (j, pos_w, sc, placed_mesh, used_size, idxs, T_world)
    for j, item in enumerate(buffer):
        pos_w, sc, placed_mesh, used_size, idr, T_world = best_feasible_position_with_drop_and_stableposes(
            item["mesh"], scene, current_height, heightmap
        )
        if pos_w is not None:
            cand = (j, pos_w, sc, placed_mesh, used_size, idr, T_world)
            if (best_choice is None) or (sc < best_choice[2]):
                best_choice = cand

    if best_choice is None:
        no_fit_rounds += 1
        if idx < len(nombres_shapes):
            buffer.pop(0)  # FIFO simple
            continue
        elif no_fit_rounds > 2:
            break
        else:
            buffer = buffer[1:] + buffer[:1]
            continue

    # Colocar la mejor pieza encontrada
    no_fit_rounds = 0
    j, pos_w, sc, placed_mesh, used_size, idr, T_world = best_choice
    item = buffer.pop(j)

    unique_key = f"{item['name']}#{len(placed)}"
    scene.add_object(unique_key, placed_mesh)

    placed.append({
        "id": item["name"],
        "position_m": list(np.round(pos_w, 4)),
        "size_m": list(np.round(used_size, 4)),
        "T_world": np.round(T_world, 6).tolist()  # transformación completa (orientación + traslación)
    })

    volumen_usado += item["mesh"].volume
    top_z = float(placed_mesh.bounds[1][2])
    current_height = max(current_height, top_z)

    ix0, ix1, iy0, iy1 = idr
    heightmap[ix0:ix1+1, iy0:iy1+1] = np.maximum(heightmap[ix0:ix1+1, iy0:iy1+1], top_z)

    pct = 100.0 * (volumen_usado / volumen_total)
    pbar.update(1)
    pbar.set_postfix(vol=f"{pct:5.2f}%", h=f"{current_height:.3f}m")

pbar.close()

# ---------------- Guardar resultado ----------------
os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, 'w') as f:
    json.dump(placed, f, indent=4)
print(f"\nGuardado {len(placed)} objetos en {OUTPUT_JSON}")

# ---------------- Cálculo de volumen (verificación final) ----------------
volumen_usado_chk = 0.0
for p in placed:
    m = trimesh.load(os.path.join(OBJ_DIR, p["id"]), force='mesh')
    if not isinstance(m, trimesh.Trimesh):
        m = m.dump().sum()
    volumen_usado_chk += m.volume

print(f"\n Objetos colocados: {len(placed)}")
print(f"Volumen contenedor: {volumen_total:.6f} m³")
print(f"Volumen usado:     {volumen_usado_chk:.6f} m³")
print(f"Porcentaje lleno:  {(volumen_usado_chk / volumen_total) * 100:.2f}%")