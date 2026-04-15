from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/v1/models")
def list_models() -> JSONResponse:
    """Return the static model list required by OpenWebUI to populate the model selector."""
    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "id": "debate-coach",
                    "object": "model",
                    "created": 1776196306,
                    "owned_by": "local",
                }
            ],
        }
    )