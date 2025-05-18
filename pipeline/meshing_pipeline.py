import open3d as o3d
import trimesh
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MESH] - %(message)s')
logger = logging.getLogger(__name__)

class Open3DMeshingPipeline:
    def __init__(self, project_root):
        """
        Initializes the meshing pipeline using Open3D for reconstruction
        and Trimesh for hole filling/repair.
        
        Args:
            project_root (str): The root folder containing the 'dense' directory.
        """
        self.root = Path(project_root)
        self.input_path = self.root / "dense" / "filtered.ply"
        self.mesh_output_path = self.root / "mesh" / "reconstructed_mesh.ply"
        
        (self.root / "mesh").mkdir(parents=True, exist_ok=True)

        if not self.input_path.exists():
            raise FileNotFoundError(f"Filtered cloud not found at {self.input_path}")

    def load_point_cloud(self):
        logger.info(f"Loading filtered cloud: {self.input_path}...")
        pcd = o3d.io.read_point_cloud(str(self.input_path))
        return pcd

    def reconstruct_mesh_poisson(self, pcd, depth=9, trim_threshold=0.01):
        """
        Generates the surface mesh using the Poisson Reconstruction algorithm.
        This method is based on fitting an implicit function
        to the point cloud. 
        
        Args:
            depth (int): Tree depth for the Poisson solver. Higher depth means higher resolution.
            trim_threshold (float): Quantile of density below which faces are removed (e.g., 0.01 removes the lowest 1%).
        """
        logger.info(f"--- Poisson Reconstruction (Depth={depth}) ---")
        
        # 1. Estimate and Orient Normals
        if not pcd.has_normals():
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
            pcd.orient_normals_consistent_tangent_plane(100)

        # 2. Perform Poisson Reconstruction
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, width=0, scale=1.1, linear_fit=False
        )
        
        # 3. Gentle Density Trimming
        logger.info(f"Trimming regions of VERY low density (Threshold={trim_threshold})...")
        densities = np.asarray(densities)
        density_threshold = np.quantile(densities, trim_threshold)
        vertices_to_remove = densities < density_threshold
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        return mesh

    def force_close_holes(self, o3d_mesh):
        """
        Converts the Open3D mesh to Trimesh and attempts to force the closure of holes 
        by detecting and sealing open boundaries. 
        """
        logger.info("--- Initiating forced hole sealing (Trimesh) ---")

        # Open3D -> Trimesh Bridge (via temporary PLY file)
        temp_path = self.root / "mesh" / "temp_mesh.ply"
        o3d.io.write_triangle_mesh(str(temp_path), o3d_mesh)
        
        mesh = trimesh.load(str(temp_path), process=True) 
        
        if mesh.is_watertight:
            logger.info("Mesh is already watertight.")
            return o3d.io.read_triangle_mesh(str(temp_path))

        logger.info(f"Initial holes detected. Euler: {mesh.euler_number}")
        
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.broken_faces(mesh)
        
        mesh.export(str(temp_path))
        
        repaired_mesh = o3d.io.read_triangle_mesh(str(temp_path))
        
        if temp_path.exists():
            temp_path.unlink()
            
        return repaired_mesh

    def clean_mesh_topology(self, mesh):
        """Final topological cleanup using Open3D functions."""
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
        return mesh

    def run(self):
        pcd = self.load_point_cloud()

        mesh = self.reconstruct_mesh_poisson(pcd, depth=9, trim_threshold=0.01)
        mesh = self.force_close_holes(mesh)
        mesh = self.clean_mesh_topology(mesh)
        
        o3d.io.write_triangle_mesh(str(self.mesh_output_path), mesh)
        logger.info(f"--- MESHING COMPLETED ---")
        logger.info(f"Saved to: {self.mesh_output_path}")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    try:
        mesher = Open3DMeshingPipeline(PROJECT_DIR)
        mesher.run()
    except Exception as e:
        logger.error(f"Critical meshing error: {e}")