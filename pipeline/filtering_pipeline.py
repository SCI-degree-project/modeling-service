import open3d as o3d
import numpy as np
import logging
from pathlib import Path
import copy

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [FILTER] - %(message)s')
logger = logging.getLogger(__name__)

class CloudFilteringPipeline:
    def __init__(self, project_root):
        """
        Initializes the point cloud filtering pipeline using Open3D.
        
        Args:
            project_root (str): The root folder containing the 'dense' directory.
        """
        self.root = Path(project_root)
        
        self.input_path = self.root / "dense" / "fused.ply"
        
        self.output_path = self.root / "dense" / "filtered.ply"

        if not self.input_path.exists():
            raise FileNotFoundError(f"Dense cloud not found at: {self.input_path}")

    def load_cloud(self):
        """Loads the raw point cloud from the input path."""
        logger.info(f"Loading original cloud: {self.input_path}...")
        pcd = o3d.io.read_point_cloud(str(self.input_path))
        logger.info(f"Original points: {len(pcd.points)}")
        return pcd

    def apply_statistical_outlier_removal(self, pcd, nb_neighbors=50, std_ratio=1.5):
        """
        Statistical Outlier Removal (SOR).
        Removes points that deviate significantly from the average distance of their neighbors. 
        It primarily cleans general noise. 
        
        Args:
            nb_neighbors (int): Number of neighbors to analyze for each point.
            std_ratio (float): Standard deviation ratio threshold. Lower ratio means more aggressive filtering.
        """
        logger.info(f"Applying SOR (Neighbors={nb_neighbors}, Ratio={std_ratio})...")
        pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        
        removed_count = len(pcd.points) - len(pcd_clean.points)
        logger.info(f"SOR finished. Removed points: {removed_count}")
        return pcd_clean

    def apply_radius_outlier_removal(self, pcd, min_points=16, radius=0.05):
        """
        Radius Outlier Removal (ROR).
        Removes isolated points that do not have 'X' neighbors within a 'Y' radius. 
        Excellent for removing isolated 'floating' noise clusters. 
        
        Args:
            min_points (int): Minimum number of neighbors required within the radius.
            radius (float): The spherical radius defining the search area. Must be scaled to the model.
        """
        logger.info(f"Applying ROR (MinPoints={min_points}, Radius={radius})...")
        pcd_clean, ind = pcd.remove_radius_outlier(nb_points=min_points, radius=radius)
        
        removed_count = len(pcd.points) - len(pcd_clean.points)
        logger.info(f"ROR finished. Removed points: {removed_count}")
        return pcd_clean

    def auto_calculate_radius(self, pcd):
        """
        Calculates a reasonable search radius for ROR based on the average nearest neighbor distance.
        This helps in dynamically setting the 'radius' parameter regardless of model scale.
        """
        dists = pcd.compute_nearest_neighbor_distance()
        avg_dist = np.mean(dists)
        # Use 5 times the average distance as the search radius
        suggested_radius = avg_dist * 5 
        logger.info(f"Suggested radius automatically calculated: {suggested_radius:.4f}")
        return suggested_radius

    def run(self):
        pcd = self.load_cloud()

        pcd_sor = self.apply_statistical_outlier_removal(pcd, nb_neighbors=50, std_ratio=1.5)

        radius = self.auto_calculate_radius(pcd_sor)

        # min_points=16 means if a point doesn't have 16 neighbors nearby, it's removed.
        pcd_final = self.apply_radius_outlier_removal(pcd_sor, min_points=16, radius=radius)

        o3d.io.write_point_cloud(str(self.output_path), pcd_final)
        
        logger.info("--- FILTERING FINISHED ---")
        logger.info(f"Final points: {len(pcd_final.points)}")
        logger.info(f"Filtered cloud saved to: {self.output_path}")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    
    try:
        filter_pipe = CloudFilteringPipeline(PROJECT_DIR)
        filter_pipe.run()
    except Exception as e:
        logger.error(f"Filtering error: {e}")