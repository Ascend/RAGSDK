"""Streamlit panel for persisted MinerU ZIP results."""

from datetime import datetime, timezone
from functools import partial

import requests
import streamlit as st


def _to_local_text(value):
    """把 UTC ISO8601 时间戳转为本地时区 `YYYY-MM-DD HH:MM:SS`；非法值返回空串。"""
    if not value or not isinstance(value, str):
        return ""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return ""
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _format_duration(archive_item):
    """生成「耗时时长(分钟):x.xx  开始~结束」文本；无时间信息时返回空串。

    旧记录（本次改动前保存）没有起止时间，此时不展示该行，避免出现空值或 0。
    """
    started = _to_local_text(archive_item.get("parse_started_at"))
    finished = _to_local_text(archive_item.get("parse_finished_at"))
    seconds = archive_item.get("parse_duration_seconds")
    if not started and not finished and seconds is None:
        return ""
    if isinstance(seconds, (int, float)) and seconds >= 0:
        duration_text = f"{seconds / 60:.2f}"
    else:
        duration_text = "未知"
    line = f"耗时时长(分钟):{duration_text}"
    if started or finished:
        line += f"  {started or '未知'}~{finished or '解析未完成'}"
    return line


def _download_zip(base_url, record_id):
    # Deferred downloads run outside the Streamlit script thread. Capture the URL
    # when rendering; do not access session_state or the UI request wrapper here.
    with requests.get(f"{base_url}/mineru_results/{record_id}/download", timeout=300) as response:
        response.raise_for_status()
        return response.content


def render_mineru_results(request, api_base):
    base_url = api_base().rstrip("/")

    def refresh():
        query = st.session_state.mineru_archive_query
        page = st.session_state.mineru_archive_page
        response = request("GET", "/mineru_results", params={
            "query": query, "offset": (page - 1) * 20, "limit": 20,
        })
        st.session_state.pop("mineru_archive_data", None)
        if response is not None:
            if response.ok:
                st.session_state["mineru_archive_data"] = response.json()
                st.session_state["mineru_archive_context"] = (base_url, query, page)
            else:
                st.error(f"获取解析记录失败（HTTP {response.status_code}）")

    def delete_record(record_id):
        response = request("DELETE", f"/mineru_results/{record_id}")
        if response is None:
            return
        if response.ok or response.status_code == 404:
            # Callbacks run before widgets render, so the page can be adjusted
            # when deletion removes the last record on the final page.
            data = st.session_state.get("mineru_archive_data", {})
            remaining = max(0, data.get("total", 1) - 1)
            st.session_state.mineru_archive_page = min(
                st.session_state.mineru_archive_page, max(1, (remaining + 19) // 20))
            refresh()
            st.success("解析记录已删除。" if response.ok else "该记录已不存在，列表已刷新。")
        else:
            st.error(f"删除失败（HTTP {response.status_code}），请稍后重试。")

    st.caption("展示当前保存目录中的全部记录，包括未入库和解析异常的结果。状态仅表示 MinerU 解析情况。")
    archive_query = st.text_input("按原文件名搜索", key="mineru_archive_query")
    archive_page = st.number_input("页码（每页 20 条）", min_value=1, value=1, step=1,
                                   key="mineru_archive_page")
    if st.button("加载 / 刷新解析记录", key="mineru_archive_refresh"):
        refresh()
    archive_data = st.session_state.get("mineru_archive_data")
    if st.session_state.get("mineru_archive_context") != (base_url, archive_query, archive_page):
        archive_data = None
    if archive_data is not None:
        st.caption(f"共 {archive_data['total']} 条记录；第 {archive_page} 页")
        if not archive_data["items"]:
            st.info("当前页没有解析记录。历史解析不会自动补存，请检查保存开关或页码。")
        for archive_item in archive_data["items"]:
            archive_id = archive_item["record_id"]
            with st.expander(f"{archive_item['file_name']} · {archive_item['created_at']}"):
                archive_status = {"downloaded": "已下载（解压尚未完成或进程中断）",
                                  "parsed": "解析成功", "error": "解析异常"}.get(
                                      archive_item["status"], archive_item["status"])
                st.write(f"状态：{archive_status}；大小：{archive_item['size']:,} 字节")
                st.text(f"任务 ID：{archive_item['task_id']}\n服务：{archive_item['server']}\n记录 ID：{archive_id}")
                duration_line = _format_duration(archive_item)
                if duration_line:
                    st.text(duration_line)
                if archive_item.get("error"):
                    st.warning(archive_item["error"])
                download_column, delete_column = st.columns(2)
                with download_column:
                    st.download_button(
                        "下载原始 ZIP", data=partial(_download_zip, base_url, archive_id),
                        mime="application/zip",
                        file_name=f"{archive_item['file_name']}.{archive_id[:8]}.mineru.zip",
                        key=f"mineru_download_{archive_id}", on_click="ignore")
                with delete_column:
                    st.button("删除记录", key=f"mineru_delete_{archive_id}",
                              help="永久删除该记录的原始 ZIP 和元数据，不影响已入库文档。",
                              on_click=delete_record, args=(archive_id,))
