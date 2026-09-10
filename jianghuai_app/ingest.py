"""两阶段上传的入库辅助逻辑。"""

import os
from typing import List


def _partition_pending_files(
        all_results: List[dict],
        all_files: List[dict],
        file_names: List[str],
) -> tuple:
    """按文件名划分选中的解析结果、剩余结果和剩余文件预览。"""
    target_set = {
        os.path.basename(name.strip())
        for name in file_names
        if name.strip()
    }
    selected = [
        result for result in all_results
        if os.path.basename(result.get("filename", "")) in target_set
    ]
    remaining = [
        result for result in all_results
        if os.path.basename(result.get("filename", "")) not in target_set
    ]
    remaining_files_preview = [
        item for item in all_files
        if os.path.basename(item.get("filename", "")) not in target_set
    ]
    return selected, remaining, remaining_files_preview
