import sys
import shutil
from pathlib import Path
from .worker import celery_app

sys.path.append(str(Path(__file__).parent.parent)) 
from pipeline.preprocessing import PhotogrammetryPreprocessor
from pipeline.sfm_pipeline import ColmapSfMPipeline
from pipeline.mvs_pipeline import ColmapMVSPipeline
from pipeline.filtering_pipeline import CloudFilteringPipeline
from pipeline.meshing_pipeline import Open3DMeshingPipeline
from pipeline.finalize_pipeline import FinalizePipeline

PROGRESS_WEIGHTS = {
    'START': 0,
    'PREPROCESS': 5,
    'SFM': 20,
    'MVS': 75,
    'FILTER': 80,
    'MESH': 90,
    'TEXTURE': 95,
    'DONE': 100
}

def update_job_progress(task_instance, step_key, custom_message=None):
    """
    Función auxiliar para actualizar estado en Redis de forma estructurada.
    """
    percent = PROGRESS_WEIGHTS.get(step_key, 0)
    
    messages = {
        'START': "Iniciando pipeline...",
        'PREPROCESS': "Analizando imágenes y generando máscaras...",
        'SFM': "Calculando posiciones de cámara (SfM)...",
        'MVS': "Generando nube densa (Esto puede tardar)...",
        'FILTER': "Limpiando ruido y cortando suelo...",
        'MESH': "Construyendo superficie 3D...",
        'TEXTURE': "Aplicando color y generando GLB...",
        'DONE': "Proceso finalizado."
    }
    msg = custom_message or messages.get(step_key, "Procesando...")

    task_instance.update_state(
        state='PROCESSING', 
        meta={
            'current': percent, 
            'total': 100, 
            'status': msg,
            'step_code': step_key
        }
    )

@celery_app.task(bind=True)
def run_photogrammetry_pipeline(self, job_id, input_dir, output_dir):
    try:
        update_job_progress(self, 'START')
        
        pre = PhotogrammetryPreprocessor(input_dir, output_dir)
        pre.process_pipeline()
        update_job_progress(self, 'PREPROCESS')
        
        update_job_progress(self, 'PREPROCESS', "Starting SfM...") 
        sfm = ColmapSfMPipeline(output_dir)
        sfm.run()
        update_job_progress(self, 'SFM')
        
        update_job_progress(self, 'SFM', "Starting MVS...")
        mvs = ColmapMVSPipeline(output_dir)
        mvs.run()
        update_job_progress(self, 'MVS')
        
        filt = CloudFilteringPipeline(output_dir)
        filt.run()
        update_job_progress(self, 'FILTER')
        
        mesh = Open3DMeshingPipeline(output_dir)
        mesh.run()
        update_job_progress(self, 'MESH')
        
        fin = FinalizePipeline(output_dir)
        fin.run()
        update_job_progress(self, 'TEXTURE')
        
        result_file = Path(output_dir) / "textured" / "final_model.glb"
        final_storage = Path(input_dir).parent / "results"
        final_storage.mkdir(exist_ok=True)
        
        if result_file.exists():
            shutil.copy(result_file, final_storage / "model.glb")
        
        shutil.rmtree(Path(input_dir), ignore_errors=True)
        shutil.rmtree(Path(output_dir), ignore_errors=True)
        
        return {
            "status": "completed", 
            "progress": 100,
            "download_url": f"/jobs/{job_id}/results/model.glb"
        }

    except Exception as e:
        self.update_state(
            state='FAILURE', 
            meta={
                'current': 0, 
                'status': f"Error crítico: {str(e)}",
                'error': str(e)
            }
        )
        raise e 