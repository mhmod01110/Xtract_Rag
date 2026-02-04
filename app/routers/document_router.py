"""
Document API router.

Thin router that delegates to DocumentController.
"""
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, BackgroundTasks
from typing import List, Optional
import uuid
from pathlib import Path

from app.core.dependencies import get_document_controller, container
from app.controllers import DocumentController
from app.schemas import DocumentMetadata, DocumentUploadResponse

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/upload/{category_id}", response_model=DocumentUploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    category_id: str,
    file: UploadFile = File(...),
    controller: DocumentController = Depends(get_document_controller)
):
    """Upload a PDF document for processing."""
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    settings = container.settings
    
    # Save file
    file_path = settings.upload_dir / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Upload and schedule processing
    response = await controller.upload_document(
        category_id=category_id,
        filename=file.filename,
        file_path=file_path,
        file_size=len(content)
    )
    
    # Process in background
    background_tasks.add_task(controller.process_document, response.document_id)
    
    return response


@router.get("", response_model=List[DocumentMetadata])
async def list_documents(
    category_id: Optional[str] = None,
    controller: DocumentController = Depends(get_document_controller)
):
    """List all documents."""
    return await controller.list_documents(category_id)


@router.get("/{document_id}", response_model=DocumentMetadata)
async def get_document(
    document_id: str,
    controller: DocumentController = Depends(get_document_controller)
):
    """Get document metadata."""
    return await controller.get_document(document_id)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    controller: DocumentController = Depends(get_document_controller)
):
    """Delete a document."""
    await controller.delete_document(document_id)
    return {"message": f"Document {document_id} deleted"}
