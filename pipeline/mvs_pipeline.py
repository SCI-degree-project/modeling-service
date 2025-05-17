import os
import subprocess
import logging
from pathlib import Path
import shutil
from .config import COLMAP_BIN

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MVS] - %(message)s')
logger = logging.getLogger(__name__)

class ColmapMVSPipeline:
    def __init__(self, project_root):
        """
        Initializes the Multi-View Stereo (MVS) pipeline for dense reconstruction.
        
        Args:
            project_root (str): The root folder containing the 'images' and 'sparse' directories 
                                (output from the SfM step).
        """
        self.root = Path(project_root)
        self.images_dir = self.root / "images"
        self.sparse_dir = self.root / "sparse" / "0"
        
        # Output directory for MVS
        self.dense_dir = self.root / "dense"
        
        if not self.sparse_dir.exists():
            raise FileNotFoundError(f"Sparse model not found at {self.sparse_dir}. Run SfM (Step 1) first.")

    def run_colmap_command(self, command_args):
        """Executes a COLMAP command and handles errors."""
        cmd = [COLMAP_BIN] + command_args
        cmd = [str(arg) for arg in cmd]
        
        logger.info(f"Executing: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, shell=True) 
            logger.info("Command finished successfully.")
        except subprocess.CalledProcessError as e:
            logger.error(f"Error executing COLMAP: {e}")
            raise

    def step_1_undistortion(self):
        """
        Prepares images for MVS by removing lens distortion 
        based on the camera calibration from the SfM step.
        """
        logger.info("--- STEP 2.1: Image Undistortion (Preparing MVS) ---")
        
        self.dense_dir.mkdir(parents=True, exist_ok=True)

        args = [
            "image_undistorter",
            "--image_path", self.images_dir,
            "--input_path", self.sparse_dir,
            "--output_path", self.dense_dir,
            "--output_type", "COLMAP",
            "--max_image_size", "2000"
        ]
        self.run_colmap_command(args)

    def step_2_patch_match_stereo(self):
        """
        Calculates Depth and Normal Maps using the PatchMatch Stereo algorithm.
        This step is highly computationally intensive and utilizes the GPU. 
        """
        logger.info("--- STEP 2.2: Patch Match Stereo (Calculating Depth) ---")
        
        args = [
            "patch_match_stereo",
            "--workspace_path", self.dense_dir,
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.gpu_index", "0", # Use first GPU
            "--PatchMatchStereo.geom_consistency", "true", # Improves quality by filtering noise
            "--PatchMatchStereo.window_radius", "5",
            "--PatchMatchStereo.num_iterations", "5"
        ]
        self.run_colmap_command(args)

    def step_3_stereo_fusion(self):
        """
        Fuses the calculated depth and normal maps into a single Dense Point Cloud.
        Output: fused.ply
        """
        logger.info("--- STEP 2.3: Stereo Fusion, Generating Dense Cloud ---")
        
        output_ply = self.dense_dir / "fused.ply"
        
        args = [
            "stereo_fusion",
            "--workspace_path", self.dense_dir,
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", output_ply,
            "--StereoFusion.check_num_images", "3"
        ]
        self.run_colmap_command(args)

    def run(self):
        """Executes the sequential COLMAP MVS steps."""
        self.step_1_undistortion()
        self.step_2_patch_match_stereo()
        self.step_3_stereo_fusion()
        logger.info(f"--- MVS Finished ---")
        logger.info(f"Your Dense Point Cloud is located at: {self.dense_dir / 'fused.ply'}")

if __name__ == "__main__":
    PROJECT_DIR = "pipeline_output"
    
    try:
        mvs = ColmapMVSPipeline(PROJECT_DIR)
        mvs.run()
    except Exception as e:
        logger.error(f"MVS failed: {e}")