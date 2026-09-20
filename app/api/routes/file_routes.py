"""
file_routes.py
--------------
File upload/download/listing API routes.
Files are stored in MongoDB GridFS so any file type and size is handled.
Each file is associated with a user_id for per-user isolation.
"""

import logging
from datetime import datetime, timezone
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorDatabase, AsyncIOMotorGridFSBucket
from bson import ObjectId
from app.database.db import get_db
from app.utils.jwt_handler import get_current_user

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB


def _get_gridfs(db: AsyncIOMotorDatabase) -> AsyncIOMotorGridFSBucket:
    """Return a GridFS bucket for the given database."""
    return AsyncIOMotorGridFSBucket(db)


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Upload any file type. Stored in MongoDB GridFS with user metadata.
    Requires a valid JWT Bearer token.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    # Read file bytes
    file_bytes = await file.read()

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 100MB.")

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file.")

    # Determine file extension
    ext = ""
    if "." in file.filename:
        ext = file.filename.rsplit(".", 1)[-1].lower()

    # Store in GridFS with metadata
    fs = _get_gridfs(db)
    metadata = {
        "user_id": current_user["user_id"],
        "original_filename": file.filename,
        "content_type": file.content_type or "application/octet-stream",
        "extension": ext,
        "size_bytes": len(file_bytes),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }

    grid_id = await fs.upload_from_stream(
        file.filename,
        file_bytes,
        metadata=metadata,
    )

    # Also store a record in the files collection for easy listing
    file_record = {
        "grid_id": str(grid_id),
        "user_id": current_user["user_id"],
        "filename": file.filename,
        "content_type": file.content_type or "application/octet-stream",
        "extension": ext,
        "size_bytes": len(file_bytes),
        "uploaded_at": datetime.now(timezone.utc),
    }
    result = await db.uploaded_files.insert_one(file_record)

    return {
        "id": str(result.inserted_id),
        "grid_id": str(grid_id),
        "filename": file.filename,
        "size_bytes": len(file_bytes),
        "content_type": file.content_type,
        "message": "File uploaded successfully",
    }


@router.get("/list")
async def list_files(
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
):
    """
    List all files uploaded by the current user.
    Supports pagination via page & limit query parameters.
    """
    skip = (page - 1) * limit

    cursor = db.uploaded_files.find(
        {"user_id": current_user["user_id"]}
    ).sort("uploaded_at", -1).skip(skip).limit(limit)

    files = []
    async for doc in cursor:
        files.append({
            "id": str(doc["_id"]),
            "grid_id": doc.get("grid_id", ""),
            "filename": doc.get("filename", ""),
            "content_type": doc.get("content_type", ""),
            "extension": doc.get("extension", ""),
            "size_bytes": doc.get("size_bytes", 0),
            "uploaded_at": doc.get("uploaded_at", "").isoformat() if doc.get("uploaded_at") else "",
        })

    total = await db.uploaded_files.count_documents({"user_id": current_user["user_id"]})

    return {
        "files": files,
        "total": total,
        "page": page,
        "limit": limit,
    }


@router.get("/download/{file_id}")
async def download_file(
    file_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Download a file by its record ID. Only the owner can download."""
    try:
        doc = await db.uploaded_files.find_one({
            "_id": ObjectId(file_id),
            "user_id": current_user["user_id"],
        })
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid file ID.")

    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")

    grid_id = doc.get("grid_id")
    if not grid_id:
        raise HTTPException(status_code=404, detail="File data not found.")

    fs = _get_gridfs(db)

    try:
        grid_out = await fs.open_download_stream(ObjectId(grid_id))
    except Exception:
        raise HTTPException(status_code=404, detail="File data not found in storage.")

    async def stream_file():
        while True:
            chunk = await grid_out.read(1024 * 64)  # 64KB chunks
            if not chunk:
                break
            yield chunk

    return StreamingResponse(
        stream_file(),
        media_type=doc.get("content_type", "application/octet-stream"),
        headers={
            "Content-Disposition": f'attachment; filename="{doc.get("filename", "download")}"',
            "Content-Length": str(doc.get("size_bytes", 0)),
        },
    )


@router.delete("/{file_id}")
async def delete_file(
    file_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Delete a file. Removes from the records collection, GridFS, and the FAISS vector store."""
    try:
        doc = await db.uploaded_files.find_one({
            "_id": ObjectId(file_id),
            "user_id": current_user["user_id"],
        })
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid file ID.")

    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")

    filename = doc.get("filename", "")

    # Remove from GridFS
    grid_id = doc.get("grid_id")
    if grid_id:
        fs = _get_gridfs(db)
        try:
            await fs.delete(ObjectId(grid_id))
        except Exception as e:
            logger.warning(f"GridFS delete failed for {grid_id}: {e}")

    # Remove from FAISS vector store (so deleted docs don't appear in RAG queries)
    if filename:
        try:
            from app.rag.rag_pipeline import delete_document
            result = await delete_document(filename)
            logger.info(f"Removed {result.get('chunks_removed', 0)} chunks from vector store for '{filename}'")
        except Exception as e:
            logger.warning(f"Vector store cleanup failed for '{filename}': {e}")

    # Remove from records
    await db.uploaded_files.delete_one({"_id": ObjectId(file_id)})

    return {"message": "File deleted successfully", "id": file_id}
