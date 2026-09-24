"""需要与文件入库互斥的路由装饰器。"""

from functools import wraps

from ..ingestion_service import _ingest_lock


def with_ingest_lock(handler):
    @wraps(handler)
    async def wrapped(*args, **kwargs):
        async with _ingest_lock:
            return await handler(*args, **kwargs)
    return wrapped
