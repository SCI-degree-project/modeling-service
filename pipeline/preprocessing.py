import os
import cv2
import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove
from pathlib import Path
import logging
import shutil
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[
        logging.FileHandler("pipeline_preprocessing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PhotogrammetryPreprocessor:
    def __init__(self, input_dir, output_dir, blur_threshold=100.0, mask_dilation_iter=2):
        """
        Initializes the pre-processor for photogrammetry images.
        
        Args:
            input_dir (str): Folder containing the raw mobile photos.
            output_dir (str): Root output folder for the COLMAP structure.
            blur_threshold (float): Laplacian variance value. Images below this are considered blurry.
            mask_dilation_iter (int): Dilation iterations for the mask to ensure object edges are included.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.blur_threshold = blur_threshold
        self.dilation_iter = mask_dilation_iter
        
        self.images_out = self.output_dir / "images"
        self.masks_out = self.output_dir / "masks"
        self.discarded_out = self.output_dir / "discarded"
        
        try:
            logger.info("Initializing AI model on GPU (if available)...")
            self.rembg_session = new_session("u2net") 
        except Exception as e:
            logger.error(f"Error initializing AI: {e}")
            raise

    def setup_directories(self):
        """Creates the necessary output folder structure."""
        for path in [self.images_out, self.masks_out, self.discarded_out]:
            path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directories prepared at: {self.output_dir}")

    def is_blurry(self, cv_image):
        """
        Detects if an image is blurry using the Laplacian Variance method.
        Returns: (bool, score)
        """
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return score < self.blur_threshold, score

    def fix_orientation(self, source_path):
        """
        Reads EXIF metadata and correctly rotates the image.
        Returns: PIL Image object.
        """
        try:
            image = Image.open(source_path)
            image = ImageOps.exif_transpose(image)
            return image
        except Exception as e:
            logger.warning(f"Could not process EXIF for {source_path}: {e}")
            return Image.open(source_path)

    def create_mask(self, pil_image):
        """
        Generates a binary mask using AI segmentation and applies morphological post-processing (Dilation).
        Returns: Binary mask (numpy array, 0=Background, 255=Object)
        """
        result_rgba = remove(pil_image, session=self.rembg_session)
        
        img_np = np.array(result_rgba)
        
        if img_np.shape[2] == 4:
            alpha = img_np[:, :, 3]
        else:
            logger.warning("AI did not return alpha channel. Using grayscale.")
            alpha = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        _, binary_mask = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)

        # Morphological Refinement (Dilation) to ensure no useful object edges are cropped.
        kernel = np.ones((3, 3), np.uint8)
        dilated_mask = cv2.dilate(binary_mask, kernel, iterations=self.dilation_iter)

        return dilated_mask

    def process_pipeline(self):
        """Executes the complete pre-processing pipeline: Orientation -> Quality Filter -> Segmentation -> Save."""
        self.setup_directories()
        
        valid_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.heic', '.HEIC'}
        # Ensure the input directory exists
        if not self.input_dir.exists():
            logger.error(f"Input directory does not exist: {self.input_dir}")
            return 0

        image_files = [f for f in self.input_dir.iterdir() if f.suffix.lower() in valid_extensions]
        
        logger.info(f"Found {len(image_files)} images to process.")
        
        valid_count = 0 # Counter for valid photos

        for img_path in tqdm(image_files, desc="Processing Pipeline"):
            filename = img_path.name
            
            try:
                # STEP 1: Orientation Correction
                pil_img = self.fix_orientation(img_path)
                open_cv_image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                # STEP 2: Quality Filter (Blur check)
                is_blur, blur_score = self.is_blurry(open_cv_image)
                
                if is_blur:
                    logger.warning(f"Discarded (Blurry - Score: {blur_score:.2f}): {filename}")
                    pil_img.save(self.discarded_out / filename)
                    continue

                # STEP 3: Segmentation (Mask creation)
                mask = self.create_mask(pil_img)

                # STEP 4: Saving
                output_image_name = f"{img_path.stem}.png"
                save_img_path = self.images_out / output_image_name
                pil_img.save(save_img_path, format="PNG")

                save_mask_path = self.masks_out / f"{output_image_name}.png" 
                cv2.imwrite(str(save_mask_path), mask)
                
                valid_count += 1 # Increment valid photo count

            except Exception as e:
                logger.error(f"Critical error processing {filename}: {e}")

        logger.info("--- Pre-processing Finished ---")
        logger.info(f"Valid images: {valid_count} / {len(image_files)}")
        
        return valid_count 
        
if __name__ == "__main__":
    INPUT_FOLDER = "raw_input" 
    OUTPUT_FOLDER = "pipeline_output" 
    
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        print(f"Empty folder")
    else:
        try:
            processor = PhotogrammetryPreprocessor(
                input_dir=INPUT_FOLDER,
                output_dir=OUTPUT_FOLDER,
                blur_threshold=80.0, # Adjustable based on the camera quality
                mask_dilation_iter=10  # Expand the mask 10 iterations
            )
            processor.process_pipeline()
        except Exception as e:
            print(f"Fatal error: {e}")