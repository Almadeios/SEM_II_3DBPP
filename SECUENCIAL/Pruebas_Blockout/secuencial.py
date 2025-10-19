# ------------------------------------------------------------
# 3DBPP - Heurística secuencial mejorada con buffer y caída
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
#   adaptado aquí como una ventana local (BUFFER_SIZE) con selección codiciosa por score.
# - Caída por gravedad: implementación propia mediante barrido en Z hasta primera
#   postura no colisionante; aproxima asentamiento sin física dinámica.
# - Heightmap 2D y soporte: heurística propia para estimar apoyo superficial.
# - Criterio de score (z, delta_h, -support_frac, rough): diseño propio.
#
# Notas:
# - Este archivo integra librerías de terceros (trimesh, numpy, torch, tqdm)
#   bajo sus respectivas licencias.
#
# Referencias:
# [1] Zhao, et al. (2023). "Learning to Pack by Reasoning About Stability."
# [2] Trimesh library: poses.compute_stable_poses, CollisionManager.
# ------------------------------------------------------------

import os
import json
import numpy as np
import torch
import trimesh
from trimesh.collision import CollisionManager

# === Barra de progreso ===
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x=None, *a, **k):
        class Dummy:
            def __init__(self, total=None, **kw): self.total = total
            def update(self, *a, **k): pass
            def set_postfix(self, *a, **k): pass
            def close(self): pass
        return Dummy()

# -------------------- Rutas --------------------
# Rutas y archivos del dataset de Zhao et al. (2023).
# id2shape.pt y test_sequence.pt provienen de su distribución;
# aquí solo se consumen para reproducibilidad de secuencias.
BASE_DIR = "dataset/blockout"
OBJ_DIR = os.path.join(BASE_DIR, "shape_vhacd")
SEQUENCE_PATH = os.path.join(BASE_DIR, "test_sequence.pt")
ID2NAME_PATH = os.path.join(BASE_DIR, "id2shape.pt")
OUTPUT_JSON = "SECUENCIAL/Pruebas_Blockout/solucion_secuencial.json"

# ---------------- Parámetros del contenedor ----------------
CONTAINER_DIMS = np.array([320, 320, 300], dtype=float) / 1000.0  # metros
STEP = 0.02  # m - coherente con el script simple
EPS_IN = 1e-5
EPS_NUM = 1e-9

# ---------------- Parámetros del buffer ----------------
# BUFFER_SIZE: ventana de candidatos inspirada en el "buffer K" de Zhao et al. (2023).
# Adaptación: aquí se usa como cola local y selección codiciosa basada en score,
# no como política aprendida (sin RL).
BUFFER_SIZE = 6
BUFFER_SIZE = max(1, min(10, int(BUFFER_SIZE)))

# ---------------- Parámetros de soporte  ----------------
MIN_SUPPORT_FRAC = 0.18
SUPPORT_TOL = STEP

# ---------------- Cargar datos del dataset ----------------
id2name = torch.load(ID2NAME_PATH, map_location="cpu")
sequence_data = torch.load(SEQUENCE_PATH, map_location="cpu", weights_only=False)
secuencia = sequence_data[0]
nombres_shapes = [id2name[int(i)] for i in secuencia]

# ==========================================================
#                       Heightmap
# ==========================================================
# Heightmap 2D:
# Idea general de la literatura de bin packing/stacking para aproximar relieve de apoyo.
# Implementación propia (discretización por STEP y actualización por AABB superior).
NX = max(1, int(np.floor(CONTAINER_DIMS[0] / STEP)) + 1)
NY = max(1, int(np.floor(CONTAINER_DIMS[1] / STEP)) + 1)

def world_to_idx(x, y):
    ix = int(np.floor(x / STEP))
    iy = int(np.floor(y / STEP))
    ix = max(0, min(NX - 1, ix))
    iy = max(0, min(NY - 1, iy))
    return ix, iy

def rect_to_idrange(xmin, xmax, ymin, ymax):
    ix0, iy0 = world_to_idx(max(0.0, xmin), max(0.0, ymin))
    ix1, iy1 = world_to_idx(max(0.0, xmax), max(0.0, ymax))
    ix0, ix1 = min(ix0, ix1), max(ix0, ix1)
    iy0, iy1 = min(iy0, iy1), max(iy0, iy1)
    return ix0, ix1, iy0, iy1

# ==========================================================
#                    Utilidades de malla
# ==========================================================
# load_mesh_cached: carga y guarda en caché las mallas 3D para evitar lecturas repetidas del disco.  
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
    if np.any(mins < -EPS_IN): return False
    if np.any(maxs - CONTAINER_DIMS > EPS_IN): return False
    return True

# ---------- Poses estables (trimesh) con fallback ----------
# compute_stable_orientations:
# - Invoca trimesh.poses.compute_stable_poses (TRIMESH) cuando está disponible.
#   Esa función y su lógica son de TRIMESH (citado como dependencia).
# - Fallback (Rx/Ry/Rz a 90°): implementación propia para cubrir ~6 poses discretas.
def compute_stable_orientations(mesh, max_poses=6):
    oriented = []
    try:
        from trimesh.poses import compute_stable_poses
        Ts, probs = compute_stable_poses(mesh, sigma=0.0, n_samples=1)
        order = np.argsort(-probs)[:max_poses]
        for i in order:
            m = mesh.copy()
            m.apply_transform(Ts[i])
            oriented.append((m, Ts[i]))
        if len(oriented) >= max_poses:
            return oriented[:max_poses]
    except Exception:
        pass

    def Rx(k):
        a = np.deg2rad(90 * k)
        M = np.eye(4)
        c, s = np.cos(a), np.sin(a)
        M[1,1], M[1,2], M[2,1], M[2,2] = c, -s, s, c
        return M
    def Ry(k):
        a = np.deg2rad(90 * k)
        M = np.eye(4)
        c, s = np.cos(a), np.sin(a)
        M[0,0], M[0,2], M[2,0], M[2,2] = c, s, -s, c
        return M
    def Rz(k):
        a = np.deg2rad(90 * k)
        M = np.eye(4)
        c, s = np.cos(a), np.sin(a)
        M[0,0], M[0,1], M[1,0], M[1,1] = c, -s, s, c
        return M

    Rs = [np.eye(4), Rx(1), Rx(2), Rx(3), Ry(1), Rz(1)]
    for R in Rs[:max_poses]:
        m = mesh.copy()
        m.apply_transform(R)
        oriented.append((m, R))
    return oriented[:max_poses]

# ==========================================================
#         Aterrizaje por colisión: barrido en Z real
# ==========================================================
# land_by_collision_sweep:
# Implementación propia de "caída por gravedad" mediante barrido incremental en Z.
# Aproxima el asentamiento físico hasta la mínima cota libre de colisión
# (no integra un motor de dinámica; solo verificación geométrica con CollisionManager).
def land_by_collision_sweep(mesh_oriented, scene, x, y, offset, z_max, step):
    tf = np.eye(4)
    z = 0.0
    while z <= z_max + EPS_NUM:
        tf[:3, 3] = [x, y, z] - offset
        test = mesh_oriented.copy()
        test.apply_transform(tf)
        if inside_container_bounds(test) and (not scene.in_collision_single(test)):
            return z, test
        z += step
    return None, None

# ==========================================================
#         Búsqueda XY + aterrizaje + score + soporte
# ==========================================================
# best_pos_with_collision_landing:
# Exploración propia en grilla XY (STEP) + aterrizaje por colisión (Z).
# Score diseñado ad hoc: (z + penalización por bajo soporte, delta_h, -support_frac, rough).
# El soporte se estima con el heightmap, no es chequear equilibrio estático.
def best_pos_with_collision_landing(mesh_oriented, T_orient, scene, current_height, heightmap):
    """
    Explora XY con paso STEP. Para cada XY, aterriza por barrido Z (colisiones).
    Score: (z, delta_h, -support_frac, rough).
    Devuelve: (pos_world, score, mesh_world, used_size, idxs, T_world) o (None,...)
    """
    best = (None, None, None, None, None, None)
    size   = mesh_oriented.extents.copy()
    offset = mesh_oriented.bounds[0].copy()
    limits = np.maximum(CONTAINER_DIMS - size, 0.0)

    for y in np.arange(0.0, limits[1] + EPS_NUM, STEP):
        for x in np.arange(0.0, limits[0] + EPS_NUM, STEP):
            z, test = land_by_collision_sweep(mesh_oriented, scene, x, y, offset, limits[2], STEP)
            if z is None:
                continue

            # Soporte : usa heightmap como pista (no para fijar z)
            ix0, ix1, iy0, iy1 = rect_to_idrange(x, x + size[0], y, y + size[1])
            patch = heightmap[ix0:ix1+1, iy0:iy1+1]
            if patch.size > 0:
                lz = float(np.median(patch))
                support_mask = np.abs(patch - lz) <= SUPPORT_TOL
                support_frac = float(np.mean(support_mask))
                rough = float(np.mean(np.abs(patch - np.median(patch))))
            else:
                lz = 0.0
                support_frac = 1.0
                rough = 0.0

            top_z = float(test.bounds[1][2])
            delta_h = max(0.0, top_z - current_height)

            # Filtrado de soporte (evita superficies tipo "puntilla")
            if support_frac < MIN_SUPPORT_FRAC:
                # Penaliza fuerte en el score en vez de descartar por completo:
                support_penalty = (MIN_SUPPORT_FRAC - support_frac) * 10.0
            else:
                support_penalty = 0.0

            sc = (z + support_penalty, delta_h, -support_frac, rough)

            T_world = np.eye(4)
            T_world[:3, 3] = [x, y, z] - offset
            T_world = T_world @ T_orient

            cand = ([x, y, z] - offset, sc, test, size.copy(), (ix0, ix1, iy0, iy1), T_world)
            if (best[1] is None) or (sc < best[1]):
                best = cand

    return best

def best_feasible_position_with_drop_and_stableposes(mesh, scene, current_height, heightmap):
    """
    Prueba varias poses estables (o fallback) y elige la mejor con aterrizaje por colisión.
    """
    best_global = (None, None, None, None, None, None)
    for (m_oriented, T_orient) in compute_stable_orientations(mesh, max_poses=6):
        cand = best_pos_with_collision_landing(m_oriented, T_orient, scene, current_height, heightmap)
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
            # FIFO simple: saca el primero del buffer para intentar con la siguiente pieza
            buffer.pop(0)
            continue
        elif no_fit_rounds > 2:
            break
        else:
            # rotar buffer y reintentar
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
        "T_world": np.round(T_world, 6).tolist()
    })

    volumen_usado += item["mesh"].volume
    top_z = float(placed_mesh.bounds[1][2])
    current_height = max(current_height, top_z)

    # Actualización simple del heightmap (aprox): pinta a top_z el footprint del AABB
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
