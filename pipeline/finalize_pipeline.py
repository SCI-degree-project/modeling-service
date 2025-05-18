import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree
import logging
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [FINAL] - %(message)s')
logger = logging.getLogger(__name__)

class FinalizePipeline:
    def __init__(self, project_root):
        self.root = Path(project_root)
        self.source_cloud = self.root / "dense" / "filtered.ply"
        self.target_mesh = self.root / "mesh" / "reconstructed_mesh.ply"
        
        self.output_ply = self.root / "textured" / "final_model_colored.ply"
        self.output_glb = self.root / "textured" / "final_model.glb"
        
        (self.root / "textured").mkdir(parents=True, exist_ok=True)

    def run(self):
        logger.info("--- PASO FINAL: Coloreado y Exportación GLB ---")

        if not self.source_cloud.exists():
            logger.error("Falta nube filtrada.")
            return
        
        pcd = o3d.io.read_point_cloud(str(self.source_cloud))
        if len(pcd.colors) == 0:
            logger.error("La nube no tiene colores. Imposible continuar.")
            return
        
        mesh = o3d.io.read_triangle_mesh(str(self.target_mesh))
        
        logger.info("Transfiriendo colores...")
        pcd_points = np.asarray(pcd.points)
        pcd_colors = np.asarray(pcd.colors)
        mesh_vertices = np.asarray(mesh.vertices)
        
        tree = cKDTree(pcd_points)
        dists, indices = tree.query(mesh_vertices, k=1, workers=-1)
        
        assigned_colors = pcd_colors[indices]
        mesh.vertex_colors = o3d.utility.Vector3dVector(assigned_colors)
        
        logger.info("Colores asignados a la geometría.")

        logger.info(f"Guardando como GLB (Recomendado): {self.output_glb}")
        o3d.io.write_triangle_mesh(str(self.output_glb), mesh)
        
        logger.info("--- PROCESO COMPLETADO ---")
        logger.info("Busca el archivo 'final_model.glb' y ábrelo.")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    try:
        finalizer = FinalizePipeline(PROJECT_DIR)
        finalizer.run()
    except Exception as e:
        logger.error(f"Error: {e}")