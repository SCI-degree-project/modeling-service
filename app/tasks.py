import sys
import os
from pathlib import Path
from .worker import celery_app

sys.path.append(str(Path(__file__).parent.parent)) 
from pipeline.preprocessing import PhotogrammetryPreprocessor
from pipeline.sfm_pipeline import ColmapSfMPipeline
from pipeline.mvs_pipeline import ColmapMVSPipeline
from pipeline.filtering_pipeline import CloudFilteringPipeline
from pipeline.meshing_pipeline import Open3DMeshingPipeline
from pipeline.finalize_pipeline import FinalizePipeline

@celery_app.task(bind=True)
def run_photogrammetry_pipeline(self, job_id, input_dir, output_dir):
    try:
        self.update_state(state='PROCESSING', meta={'step': 'Starting...'})
        
        self.update_state(state='PROCESSING', meta={'step': '1/6: Pre-processing & Masks'})
        pre = PhotogrammetryPreprocessor(input_dir, output_dir)
        num_photos = pre.process_pipeline()

        if num_photos < 20:
            raise ValueError(f"Calidad insuficiente: Solo {num_photos} imágenes válidas. Se necesitan mínimo 20.")
        
        self.update_state(state='PROCESSING', meta={'step': '2/6: SfM'})
        sfm = ColmapSfMPipeline(output_dir)
        sfm.run()
        
        self.update_state(state='PROCESSING', meta={'step': '3/6: MVS'})
        mvs = ColmapMVSPipeline(output_dir)
        mvs.run()
        
        self.update_state(state='PROCESSING', meta={'step': '4/6: Filtering'})
        filt = CloudFilteringPipeline(output_dir)
        filt.run()
        
        self.update_state(state='PROCESSING', meta={'step': '5/6: Meshing'})
        mesh = Open3DMeshingPipeline(output_dir)
        mesh.run()
        
        self.update_state(state='PROCESSING', meta={'step': '6/6: Texturing'})
        fin = FinalizePipeline(output_dir)
        fin.run()
        
        return {"status": "completed", "result_path": f"{output_dir}/textured/final_model.glb"}

    except Exception as e:
        return {"status": "failed", "error": str(e)}