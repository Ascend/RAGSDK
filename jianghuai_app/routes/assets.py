"""多模态资产播放接口。"""

from fastapi import APIRouter

from ..multimodal_rag import serve_multimodal_asset

router = APIRouter()


@router.get("/multimodal_asset/{knowledge_name}/{ref_id}")
async def multimodal_asset(knowledge_name: str, ref_id: str):
    return await serve_multimodal_asset(knowledge_name, ref_id)
