import open3d as o3d
import numpy as np
import logging
from pathlib import Path
import sys

try:
    from scipy.spatial import cKDTree
except ImportError:
    print("FATAL ERROR: Missing 'scipy' library.")
    print("Install it by running: pip install scipy")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [COLOR] - %(message)s')
logger = logging.getLogger(__name__)

class ColorTransferPipeline:
    def __init__(self, project_root):
        """
        Initializes the pipeline to transfer color data from the dense point cloud 
        to the vertices of the reconstructed mesh.
        
        Args:
            project_root (str): The root folder containing the filtered cloud and mesh files.
        """
        self.root = Path(project_root)
        self.source_cloud_path = self.root / "dense" / "filtered.ply"
        self.target_mesh_path = self.root / "mesh" / "reconstructed_mesh.ply"
        self.output_path = self.root / "textured" / "final_model.ply"
        
        (self.root / "textured").mkdir(parents=True, exist_ok=True)

    def run(self):
        """Executes the robust nearest-neighbor color transfer process."""
        logger.info("--- Starting Robust Color Transfer ---")
        
        if not self.source_cloud_path.exists():
            logger.error(f"File not found: {self.source_cloud_path}")
            return
            
        pcd = o3d.io.read_point_cloud(str(self.source_cloud_path))
        pcd_points = np.asarray(pcd.points)
        pcd_colors = np.asarray(pcd.colors)

        if len(pcd_colors) == 0:
            logger.error("THE POINT CLOUD HAS NO COLORS. Cannot texture the mesh.")
            logger.error("Review the filtering step or use the original fused.ply.")
            return

        if np.max(pcd_colors) > 1.1:
            logger.warning("Colors detected in 0-255 range. Normalizing to 0-1...")
            pcd_colors = pcd_colors / 255.0

        if not self.target_mesh_path.exists():
            logger.error(f"File not found: {self.target_mesh_path}")
            return
            
        mesh = o3d.io.read_triangle_mesh(str(self.target_mesh_path))
        mesh_vertices = np.asarray(mesh.vertices)
        
        logger.info(f"Transferring color from {len(pcd_points)} points to {len(mesh_vertices)} vertices...")

        # KDTree Nearest Neighbor Transfer
        # This step finds the nearest point in the cloud for every vertex in the mesh.
        # The vertex then inherits the color of that closest point.
        try:
            # Build the KD-Tree structure from the point cloud coordinates
            tree = cKDTree(pcd_points) 
            
            # Query the KD-Tree for the nearest neighbor (k=1) for each mesh vertex
            # workers=-1 uses all available CPU cores. If it fails, change to workers=1
            dists, indices = tree.query(mesh_vertices, k=1, workers=-1)
            
            # Use the indices found to lookup the corresponding color in the point cloud
            assigned_colors = pcd_colors[indices]
            
            # Assign colors to the mesh
            mesh.vertex_colors = o3d.utility.Vector3dVector(assigned_colors)
            
        except Exception as e:
            logger.error(f"Error during nearest-neighbor calculation: {e}")
            return

        logger.info(f"Saving to: {self.output_path}")
        o3d.io.write_triangle_mesh(str(self.output_path), mesh)
        logger.info("Colored model saved successfully!")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    try:
        painter = ColorTransferPipeline(PROJECT_DIR)
        painter.run()
    except Exception as e:
        logger.error(f"Unexpected error: {e}")