"""
document_routes.py
-------------------
FastAPI route definitions for document upload and analysis.

Endpoints:
  POST /documents/analyze   → upload a file and get full analysis
  GET  /documents/charts/{analysis_id} → retrieve charts for a past analysis

FastAPI concepts used:
  - UploadFile  : handles multipart file upload from frontend
  - File(...)   : FastAPI dependency for file upload
  - HTTPException: returns proper HTTP error codes
  - BackgroundTasks: runs file cleanup after response is sent
"""

from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from app.services.document_analysis_service import (
    save_uploaded_file,
    analyze_document,
    get_serializable_result,
    cleanup_file,
)

# APIRouter groups related routes together
# prefix="/documents" means all routes here start with /documents
router = APIRouter(prefix="/documents", tags=["Document Analysis"])

# Allowed file extensions for security — reject anything else
# No file type restriction — accept any file
ALLOWED_EXTENSIONS = None


@router.post("/analyze")
async def analyze_uploaded_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    run_risk: bool = True,
    run_optimization: bool = False,
):
    """
    POST /documents/analyze

    Accepts a file upload and runs the full Document Intelligence pipeline.

    Request:
        multipart/form-data with:
          - file:             the uploaded file (any type)
          - run_risk:         bool, whether to auto-run Risk Agent (default True)
          - run_optimization: bool, whether to auto-run Portfolio Agent (default False)

    Response:
        JSON with full analysis including:
          - holdings list
          - charts (as Plotly JSON)
          - AI interpretation
          - risk report (if run_risk=True)
          - optimization suggestions (if run_optimization=True)

    Args:
        background_tasks: FastAPI dependency for post-response cleanup
        file:             uploaded file from Streamlit/frontend
        run_risk:         trigger Risk Agent automatically
        run_optimization: trigger Portfolio Agent automatically
    """
    # Validate file extension
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    # Validate file size — reject files over 50MB
    MAX_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
    file_bytes = await file.read()

    if len(file_bytes) > MAX_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum size is 50MB."
        )

    # Save file to disk temporarily
    file_path = save_uploaded_file(file_bytes, filename)

    # Schedule cleanup to run AFTER we send the response
    # background_tasks ensures the file is deleted even if analysis fails
    background_tasks.add_task(cleanup_file, file_path)

    # Run the full analysis pipeline
    try:
        result = analyze_document(
            file_path=file_path,
            run_risk_analysis=run_risk,
            run_portfolio_optimization=run_optimization,
        )
    except ValueError as e:
        # ValueError means bad input (unsupported format, no data found)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        # Unexpected error — log and return 500
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    # Convert Plotly figures to JSON-serializable format
    serializable = get_serializable_result(result)

    return JSONResponse(content=serializable)