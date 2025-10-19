# vista_secuencial_kitchen.py
import os
import json
import random
import numpy as np
import trimesh
import pyrender

# ====== RUTAS ======
OBJ_DIR   = "dataset/kitchen/shape_vhacd"
INPUT_JSON = "SECUENCIAL/Pruebas_Kitchen/solucion_secuencial_kitchen.json"
CONTAINER_DIMS_MM = [320, 320, 300]   # X Y Z en mm

# ====== Cargar solución ======
with open(INPUT_JSON, "r") as f:
    placed = json.load(f)

# ====== Escena ======
scene = pyrender.Scene()

# ----- Contenedor en rango [0..dims] -----
container_dims = np.array(CONTAINER_DIMS_MM, dtype=float) / 1000.0
box = trimesh.creation.box(extents=container_dims)
box.visual.face_colors = [150, 200, 255, 40]
T_box = np.eye(4)
T_box[:3, 3] = container_dims / 2.0
scene.add(pyrender.Mesh.from_trimesh(box, smooth=False), pose=T_box)

# ----- Objetos -----
for item in placed:
    obj_path = os.path.join(OBJ_DIR, item["id"])
    mesh = trimesh.load(obj_path, force='mesh')
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump().sum()

    # color agradable aleatorio
    color = [random.randint(150, 255) for _ in range(3)] + [255]
    mesh.visual.face_colors = np.tile(color, (len(mesh.faces), 1))

    # usar T_world si está; si no, caer a position_m
    if "T_world" in item:
        pose = np.array(item["T_world"], dtype=float)
    else:
        pose = np.eye(4)
        pose[:3, 3] = np.array(item["position_m"], dtype=float)

    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=pose)

# ----- Métricas (opcional) -----
vol_total = float(np.prod(container_dims))
vol_ocup = 0.0
for item in placed:
    m = trimesh.load(os.path.join(OBJ_DIR, item["id"]), force='mesh')
    if not isinstance(m, trimesh.Trimesh):
        m = m.dump().sum()
    vol_ocup += m.volume

print(f"\n Objetos colocados: {len(placed)}")
print(f"Volumen contenedor: {vol_total:.6f} m³")
print(f"Volumen usado:     {vol_ocup:.6f} m³")
print(f"Porcentaje lleno:  {(vol_ocup/vol_total)*100:.2f}%")

# ----- Mostrar -----
pyrender.Viewer(scene, use_raymond_lighting=True, point_size=2)
