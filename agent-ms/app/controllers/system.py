from fastapi import APIRouter

router = APIRouter()


@router.get(
    path="/health",
    summary="Health check endpoint",
    tags=["system"],
)
async def healthcheck():
    """
    Used by k8s readiness and liveness probe for health check
    """
    return {"message": "ok"}
