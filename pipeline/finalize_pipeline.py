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
        """
        Initializes the final stage of the pipeline: Colorizing the mesh 
        and exporting the final model to the .glb format.
        
        Args:
            project_root (str): The root folder for input and output files.
        """
        self.root = Path(project_root)
        self.source_cloud = self.root / "dense" / "filtered.ply"
        self.target_mesh = self.root / "mesh" / "reconstructed_mesh.ply"
        
        self.output_ply = self.root / "textured" / "final_model_colored.ply"
        self.output_glb = self.root / "textured" / "final_model.glb"
        
        (self.root / "textured").mkdir(parents=True, exist_ok=True)

    def run(self):
        logger.info("--- FINAL STEP: Coloring and GLB Export ---")

        if not self.source_cloud.exists():
            logger.error("Missing filtered cloud.")
            return
        
        pcd = o3d.io.read_point_cloud(str(self.source_cloud))
        if len(pcd.colors) == 0:
            logger.error("The cloud has no colors. Cannot continue.")
            return
        
        mesh = o3d.io.read_triangle_mesh(str(self.target_mesh))
        
        logger.info("Transferring colors...")
        pcd_points = np.asarray(pcd.points)
        pcd_colors = np.asarray(pcd.colors)
        mesh_vertices = np.asarray(mesh.vertices)
        
        tree = cKDTree(pcd_points)
        dists, indices = tree.query(mesh_vertices, k=1, workers=-1)
        
        assigned_colors = pcd_colors[indices]
        mesh.vertex_colors = o3d.utility.Vector3dVector(assigned_colors)
        
        logger.info("Colors assigned to geometry.")

        logger.info(f"Saving as GLB (Recommended for 3D platforms): {self.output_glb}")
        o3d.io.write_triangle_mesh(str(self.output_glb), mesh)
        
        logger.info("--- PROCESS COMPLETED ---")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    try:
        finalizer = FinalizePipeline(PROJECT_DIR)
        finalizer.run()
    except Exception as e:
        logger.error(f"Error: {e}")