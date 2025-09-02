from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from typing import List
import shutil
import uuid
import os
from pathlib import Path
from .tasks import run_photogrammetry_pipeline
from celery.result import AsyncResult

app = FastAPI(title="Photogrammetry API")

STORAGE_BASE = Path("storage_jobs")
STORAGE_BASE.mkdir(exist_ok=True)

@app.post("/jobs/upload")
async def create_job(files: List[UploadFile] = File(...)):
    job_id = str(uuid.uuid4())
    job_dir = STORAGE_BASE / job_id
    raw_input_dir = job_dir / "raw_input"
    pipeline_output_dir = job_dir / "pipeline_output"
    
    raw_input_dir.mkdir(parents=True, exist_ok=True)
    
    for file in files:
        file_location = raw_input_dir / file.filename
        with open(file_location, "wb+") as file_object:
            shutil.copyfileobj(file.file, file_object)
            
    task = run_photogrammetry_pipeline.delay(job_id, str(raw_input_dir.resolve()), str(pipeline_output_dir.resolve()))
    
    return {
        "job_id": job_id, 
        "task_id": task.id, 
        "status": "queued",
        "message": "Imágenes recibidas. Procesamiento iniciado."
    }

@app.get("/jobs/{task_id}/status")
async def get_status(task_id: str):
    task_result = AsyncResult(task_id)
    
    response = {
        "task_id": task_id,
        "state": task_result.state,
        "progress": 0,
        "message": "En cola...",
    }
    
    if task_result.state == 'PROCESSING':
        info = task_result.info
        if info:
            response["progress"] = info.get('current', 0)
            response["message"] = info.get('status', 'Procesando...')
            
    elif task_result.state == 'SUCCESS':
        response["progress"] = 100
        response["message"] = "¡Completado!"
        result_data = task_result.result
        if isinstance(result_data, dict):
             response["download_url"] = result_data.get("download_url")
             
    elif task_result.state == 'FAILURE':
        response["progress"] = 0
        response["message"] = "Falló el procesamiento"
        response["error"] = str(task_result.info)
        
    return response

@app.get("/jobs/{job_id}/download")
async def download_model(job_id: str):
    """Descarga el GLB final"""
    file_path = STORAGE_BASE / job_id / "pipeline_output" / "textured" / "final_model.glb"
    if file_path.exists():
        return FileResponse(file_path, media_type="model/gltf-binary", filename="model.glb")
    return {"error": "Archivo no encontrado o procesamiento no terminado"}