import open3d as o3d
import numpy as np
import logging
from pathlib import Path
import sys

# Intento de importar Scipy con aviso de error claro
try:
    from scipy.spatial import cKDTree
except ImportError:
    print("❌ ERROR FATAL: Falta la librería 'scipy'.")
    print("   Instálala ejecutando: pip install scipy")
    sys.exit(1)

# Configuración de Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [COLOR] - %(message)s')
logger = logging.getLogger(__name__)

class ColorTransferPipeline:
    def __init__(self, project_root):
        self.root = Path(project_root)
        self.source_cloud_path = self.root / "dense" / "filtered.ply"
        self.target_mesh_path = self.root / "mesh" / "reconstructed_mesh.ply"
        self.output_path = self.root / "textured" / "final_model.ply"
        
        (self.root / "textured").mkdir(parents=True, exist_ok=True)

    def run(self):
        logger.info("--- Iniciando Transferencia de Color Robusta ---")
        
        # 1. Cargar Nube (Fuente)
        if not self.source_cloud_path.exists():
            logger.error(f"No existe: {self.source_cloud_path}")
            return
            
        pcd = o3d.io.read_point_cloud(str(self.source_cloud_path))
        pcd_points = np.asarray(pcd.points)
        pcd_colors = np.asarray(pcd.colors)

        # Verificación de datos
        if len(pcd_colors) == 0:
            logger.error("❌ LA NUBE NO TIENE COLORES. No se puede texturizar.")
            logger.error("   Solución: Revisa el paso de filtrado o usa fused.ply original.")
            return

        # Normalización automática de colores (Fix 0-255 a 0-1)
        if np.max(pcd_colors) > 1.1:
            logger.warning("⚠️ Colores detectados en rango 0-255. Normalizando a 0-1...")
            pcd_colors = pcd_colors / 255.0

        # 2. Cargar Malla (Destino)
        if not self.target_mesh_path.exists():
            logger.error(f"No existe: {self.target_mesh_path}")
            return
            
        mesh = o3d.io.read_triangle_mesh(str(self.target_mesh_path))
        mesh_vertices = np.asarray(mesh.vertices)
        
        logger.info(f"Transfiriendo color de {len(pcd_points)} puntos a {len(mesh_vertices)} vértices...")

        # 3. Transferencia KDTree
        try:
            tree = cKDTree(pcd_points)
            # workers=-1 usa todos los núcleos. Si falla, cambia a workers=1
            dists, indices = tree.query(mesh_vertices, k=1, workers=-1)
            
            assigned_colors = pcd_colors[indices]
            
            # Asignar a la malla
            mesh.vertex_colors = o3d.utility.Vector3dVector(assigned_colors)
            
        except Exception as e:
            logger.error(f"❌ Error durante el cálculo matemático: {e}")
            return

        # 4. Guardar
        logger.info(f"Guardando en: {self.output_path}")
        o3d.io.write_triangle_mesh(str(self.output_path), mesh)
        logger.info("✅ ¡Modelo coloreado guardado con éxito!")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    try:
        painter = ColorTransferPipeline(PROJECT_DIR)
        painter.run()
    except Exception as e:
        logger.error(f"Error inesperado: {e}")