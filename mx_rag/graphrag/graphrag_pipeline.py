#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""
import copy
import json
import os
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional, Callable, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_opengauss import openGaussAGEGraph
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict

from mx_rag.storage.document_store.base_storage import StorageError, MxDocument
from mx_rag.storage.vectorstore import VectorStorageFactory
from mx_rag.storage.vectorstore.vectorstore import VectorStore
from mx_rag.utils import Lang
from mx_rag.graphrag.relation_extraction import LLMRelationExtractor
from mx_rag.graphrag.extraction_checkpoint import ExtractionCheckpoint
from mx_rag.graphrag.graph_merger import GraphMerger
from mx_rag.graphrag.concept_graph_merger import ConceptGraphMerger
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph
from mx_rag.graphrag.graphs.opengauss_graph import OpenGaussGraph
from mx_rag.graphrag.graph_conceptualizer import GraphConceptualizer
from mx_rag.graphrag.concept_clustering import ConceptCluster
from mx_rag.graphrag.concept_embedding import ConceptEmbedding
from mx_rag.graphrag.graph_rag_model import (
    GraphRAGModel,
    atomic_write_json,
    compute_triples_signature,
    get_triple_manifest_lock,
    triple_index_state_path,
    write_triple_index_state,
)
from mx_rag.graphrag.vector_stores.vector_store_wrapper import VectorStoreWrapper
from mx_rag.document import LoaderMng
from mx_rag.llm import Text2TextLLM
from mx_rag.utils.common import validate_params, FileCheck, TEXT_MAX_LEN, GRAPH_FILE_LIMIT, write_to_json
from mx_rag.reranker.reranker import Reranker
from mx_rag.utils.file_check import check_disk_free_space, FileCheckError, SecFileCheck
from mx_rag.utils.file_operate import write_jsonl_to_file


class GraphRAGError(Exception):
    pass


class GraphRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    graph_rag_model: GraphRAGModel

    @validate_params(
        query=dict(validator=lambda x: isinstance(x, str) and 0 < len(x) <= TEXT_MAX_LEN,
                   message=f"query must be a str and length range (0, {TEXT_MAX_LEN}]")
    )
    def _get_relevant_documents(self, query: str, *,
                                run_manager: Optional[CallbackManagerForRetrieverRun] = None) -> str:
        return self.graph_rag_model.generate([query])[0]


def _report_progress(callback, *args):
    """上报进度；观察者异常只记录日志，不影响图谱构建。"""
    if callback is None:
        return
    try:
        callback(*args)
    except Exception as exc:
        logger.warning("Graph progress callback failed, graph building continues: {}", exc)


def _validate_devs_int(devs):
    if not isinstance(devs, list):
        raise ValueError("devs must be list[int]")
    if not (len(devs) == 1 and isinstance(devs[0], int)):
        raise ValueError("devs must be a list and contain one int.")


class GraphRAGPipeline:
    FREE_SPACE_LIMIT = 5 * 1024 * 1024 * 1024  # 5GB

    @validate_params(
        llm=dict(validator=lambda x: isinstance(x, Text2TextLLM) or isinstance(x, list),
                 message="llm must be an instance of Text2TextLLM or list of Text2TextLLM"),
        embedding_model=dict(validator=lambda x: isinstance(x, Embeddings),
                             message="embedding_model must be an instance of Embeddings"),
        rerank_model=dict(validator=lambda x: isinstance(x, Reranker) or (x is None),
                          message="rerank_model must be an instance of Reranker or None"),
        dim=dict(validator=lambda x: isinstance(x, int) and 0 < x <= 1024 * 1024,
                 message="dim must be an integer, value range [1, 1024 * 1024]"),
        graph_name=dict(validator=lambda x: isinstance(x, str) and 0 < len(x) < 256 and x.isidentifier(),
                        message="graph_name must be a str and length range [1, 255]"),
        graph_type=dict(validator=lambda x: isinstance(x, str) and x in ["networkx", "opengauss"],
                        message="graph_type must be 'networkx' or 'opengauss'"),
        encrypt_fn=dict(validator=lambda x: x is None or isinstance(x, Callable),
                        message="encrypt_fn must be None or callable function"),
        decrypt_fn=dict(validator=lambda x: x is None or isinstance(x, Callable),
                        message="decrypt_fn must be None or callable function")
    )
    def __init__(self, work_dir: str, llm: Union[Text2TextLLM, List[Text2TextLLM]], embedding_model, dim: int, rerank_model: Reranker = None,
                 graph_type="networkx", graph_name: str = "graph", encrypt_fn=None,
                 decrypt_fn=None, **kwargs):
        FileCheck.check_input_path_valid(work_dir, check_blacklist=True)
        FileCheck.check_filename_valid(work_dir)
        if check_disk_free_space(work_dir, self.FREE_SPACE_LIMIT):
            raise StorageError("Insufficient remaining space, please clear disk space")
        self.work_dir = work_dir
        self.graph_name = graph_name
        self.age_graph = None
        self._setup_save_path(self.graph_name)
        self.graph_type = graph_type
        self.encrypt_fn = encrypt_fn
        self.decrypt_fn = decrypt_fn
        self._setup_graph(**kwargs)
        self.llm = llm
        self.embedding_model = embedding_model
        self.rerank_model = rerank_model
        self.concept_embedding = None
        self.docs = []
        self.dim = dim
        self.conceptualize = kwargs.pop("conceptualize", False)
        self.triple_instructions: Optional[dict] = None
        self.conceptualizer_prompts: Optional[dict] = None
        self.concept_vector_store = None
        self.node_vector_store = None
        self.triples_vector_store = None
        self.triples_chunks_store = None
        self.devs: List[int] = kwargs.pop("devs", [0])
        self._rag_model_cache: Dict[Tuple, GraphRAGModel] = {}
        _validate_devs_int(self.devs)
        self._init_vector_store(**kwargs)

    @property
    def primary_llm(self):
        """返回第一个（主）LLM 实例，兼容 self.llm 为单个 Text2TextLLM 或 list 的情况。"""
        if isinstance(self.llm, list):
            if not self.llm:
                raise ValueError("llm list must not be empty")
            return self.llm[0]
        return self.llm

    @property
    def primary_llm_config(self):
        """返回主 LLM 的 llm_config 配置。"""
        return self.primary_llm.llm_config

    @validate_params(
        file_list=dict(validator=lambda x: isinstance(x, list) and 0 < len(x) <= 100,
                       message="file_list must be list, and length range [1, 100]"),
        loader_mng=dict(validator=lambda x: isinstance(x, LoaderMng), message="param must be instance of LoaderMng")
    )
    def upload_files(self, file_list: list, loader_mng: LoaderMng):
        failed_files = []
        for file in file_list:
            try:
                SecFileCheck(file, GRAPH_FILE_LIMIT).check()
                if not os.path.isfile(file):
                    failed_files.append(file)
                    continue
            except FileCheckError:
                failed_files.append(file)
                continue
            file_obj = Path(file)
            loader_info = loader_mng.get_loader(file_obj.suffix)
            loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
            splitter_info = loader_mng.get_splitter(file_obj.suffix)
            splitter = splitter_info.splitter_class(**splitter_info.splitter_params)
            docs = loader.load_and_split(splitter)
            self.docs.extend(docs)
            write_jsonl_to_file([{"chunk": doc.page_content} for doc in self.docs],
                                os.path.join(self.work_dir, f"{file_obj.stem}.jsonl"))

        if failed_files:
            logger.warning(f"{len(failed_files)} files failed to upload, please check: {','.join(failed_files)}")

    @validate_params(
        docs=dict(
            validator=lambda x: isinstance(x, list) and 0 < len(x) <= 1024,
            message="docs must be list, and length range [1, 1024]",
        )
    )
    def set_docs(self, docs: list[Document]):
        self.docs = docs

    def clear_docs(self):
        self.docs = []

    @staticmethod
    def _file_id_matches(file_id: str, file_name: str) -> bool:
        """Match a stored file_id against a bare filename or an exact path."""
        return file_id == file_name or os.path.basename(file_id) == file_name

    def delete_file(self, file_name: str, save_graph: bool = True):
        """Remove one file's graph/vector/manifest data without touching other files."""
        self._clear_rag_model_cache()
        removed_triple_names = set()
        removed_triple_names_tmp = set()
        edge_updates = []
        edge_removals = []

        for u, v, data in self.graph.get_edges():
            file_ids = [item.strip() for item in str(data.get("file_id", "")).split(",") if item.strip()]
            if not any(self._file_id_matches(item, file_name) for item in file_ids):
                continue
            remaining = [item for item in file_ids if not self._file_id_matches(item, file_name)]
            if remaining:
                edge_updates.append((u, v, ",".join(remaining)))
                continue
            if data.get("relation") != "text_conclude":
                relation = data.get("relation")
                removed_triple_names.add(f"{u} {relation} {v}")
                removed_triple_names_tmp.add(f"{u}->&{relation}->&{v}")
            edge_removals.append((u, v))

        node_updates = []
        removed_node_names = []
        for node, attrs in self.graph.get_nodes():
            file_ids = [item.strip() for item in str(attrs.get("file_id", "")).split(",") if item.strip()]
            if not any(self._file_id_matches(item, file_name) for item in file_ids):
                continue
            remaining = [item for item in file_ids if not self._file_id_matches(item, file_name)]
            if remaining:
                node_updates.append((node, ",".join(remaining)))
            else:
                node_updates.append((node, ""))
                removed_node_names.append(str(node))

        removed_edges = set(edge_removals)
        remaining_in_degree = defaultdict(int)
        remaining_out_degree = defaultdict(int)
        for u, v, _data in self.graph.get_edges():
            if (u, v) in removed_edges:
                continue
            remaining_out_degree[str(u)] += 1
            remaining_in_degree[str(v)] += 1
        nodes_to_remove = [
            node for node in removed_node_names
            if remaining_in_degree.get(node, 0) == 0 and remaining_out_degree.get(node, 0) == 0
        ]

        # Delete vectors before mutating the graph or manifests. If a vector
        # deletion fails, the graph and manifest remain retryable on the next
        # delete_file() call.
        if nodes_to_remove and os.path.exists(self.node_manifest_path):
            node_manifest = self._load_manifest(self.node_manifest_path)
            removed_node_ids = []
            for node in nodes_to_remove:
                vector_id = node_manifest.get(str(node))
                if vector_id is not None:
                    removed_node_ids.append(vector_id)
            if removed_node_ids:
                self.node_vector_store.delete(removed_node_ids)
                for node in nodes_to_remove:
                    node_manifest.pop(str(node), None)
                self._save_manifest(self.node_manifest_path, node_manifest)

        if removed_triple_names:
            if os.path.exists(self.triples_manifest_path):
                triples_manifest = self._load_manifest(self.triples_manifest_path)
                removed_triple_ids = []
                for triple in removed_triple_names:
                    vector_id = triples_manifest.get(triple)
                    if vector_id is not None:
                        removed_triple_ids.append(vector_id)
                if removed_triple_ids:
                    self.triples_vector_store.delete(removed_triple_ids)
                    for triple in removed_triple_names:
                        triples_manifest.pop(triple, None)
                    self._save_manifest(self.triples_manifest_path, triples_manifest)

            if os.path.exists(self.triples_chunks_manifest_path):
                chunks_manifest = self._load_manifest(self.triples_chunks_manifest_path)
                removed_chunk_ids = []
                for triple in removed_triple_names_tmp:
                    chunk_id = chunks_manifest.get(triple)
                    if chunk_id is not None:
                        removed_chunk_ids.append(chunk_id)
                if removed_chunk_ids:
                    self.triples_chunks_store.delete_by_ids(removed_chunk_ids)
                    for triple in removed_triple_names_tmp:
                        chunks_manifest.pop(triple, None)
                    self._save_manifest(self.triples_chunks_manifest_path, chunks_manifest)

        for u, v, file_id_value in edge_updates:
            self.graph.update_edge_attribute(u, v, "file_id", file_id_value)
        for u, v in edge_removals:
            self.graph.remove_edge(u, v)
        for node, file_id_value in node_updates:
            self.graph.update_node_attribute(node, "file_id", file_id_value)
        for node in nodes_to_remove:
            self.graph.remove_node(node)

        if save_graph:
            self.graph.save(self.graph_save_path)

        logger.info(
            f"Removed file data for {file_name}: "
            f"nodes={len(nodes_to_remove)}, triples={len(removed_triple_names)}"
        )

    @validate_params(
        lang=dict(
            validator=lambda x: isinstance(x, Lang),
            message="param must be a Lang instance",
        ),
        pad_token=dict(
            validator=lambda x: isinstance(x, str) and len(x) < 256,
            message="param must be a string, range [0, 255]",
        )
    )
    def build_graph(
            self,
            lang: Lang = Lang.EN,
            pad_token: str = "",
            **kwargs,
    ) -> list[Document]:
        graph_started = time.perf_counter()
        on_stage_progress = kwargs.pop("on_stage_progress", None)
        perf_metrics = kwargs.pop("perf_metrics", None)
        joint_extraction = kwargs.pop("joint_extraction", False)
        table_extraction = kwargs.pop("table_extraction", False)
        if perf_metrics is not None:
            perf_metrics["input_chunk_count"] = len(self.docs)
            perf_metrics["joint_extraction"] = joint_extraction
            perf_metrics["table_extraction"] = table_extraction
        # Opt in so existing callers retain the current extraction behavior.
        resume_checkpoint = kwargs.pop("resume_checkpoint", False)
        checkpoint_interval = kwargs.pop("checkpoint_interval", 32)
        checkpoint_namespace = kwargs.pop("checkpoint_namespace", "")
        checkpoint = None
        max_workers = kwargs.pop("max_workers", 5)
        top_k = kwargs.pop("top_k", 5)
        batch_size = kwargs.pop("batch_size", 32)
        threshold = kwargs.pop("threshold", 0.5)
        self.triple_instructions = kwargs.pop("triple_instructions", None)
        self.conceptualizer_prompts = kwargs.pop("conceptualizer_prompts", self.conceptualizer_prompts)

        if not self.docs:
            raise GraphRAGError("Empty documents, please first run upload_files")
        try:
            extractor = LLMRelationExtractor(
                llm=self.llm,
                pad_token=pad_token,
                language=lang,
                max_workers=max_workers,
                triple_instructions=self.triple_instructions,
                joint_extraction=joint_extraction,
                table_extraction=table_extraction,
            )
            stage_started = time.perf_counter()
            settled_count = 0

            def on_document_settled():
                nonlocal settled_count
                settled_count += 1
                _report_progress(on_stage_progress, "relation_extraction", settled_count, len(self.docs))

            if resume_checkpoint:
                checkpoint = ExtractionCheckpoint(
                    self.relations_save_path + ".checkpoint",
                    context={"prompts": extractor.user_prompts, "language": str(lang),
                             "namespace": checkpoint_namespace,
                             "joint_extraction": joint_extraction,
                             "table_extraction": table_extraction},
                    interval=checkpoint_interval,
                    encrypt_fn=self.encrypt_fn, decrypt_fn=self.decrypt_fn,
                )
                pending_docs = [doc for doc in self.docs if not checkpoint.contains(doc)]
                if perf_metrics is not None:
                    perf_metrics["checkpoint_reused_chunk_count"] = len(self.docs) - len(pending_docs)
                logger.info("Graph extraction checkpoint: reused {} records, pending {}/{} documents",
                            len(self.docs) - len(pending_docs), len(pending_docs), len(self.docs))
                failed_docs = []
                settled_count = len(self.docs) - len(pending_docs)
                if on_stage_progress is not None:
                    _report_progress(on_stage_progress, "relation_extraction", settled_count, len(self.docs))
                if pending_docs:
                    try:
                        if on_stage_progress is None:
                            _, failed_docs = extractor.query(
                                pending_docs, on_document_complete=checkpoint.add,
                            )
                        else:
                            _, failed_docs = extractor.query(
                                pending_docs, on_document_complete=checkpoint.add,
                                on_document_settled=on_document_settled,
                            )
                    finally:
                        checkpoint.flush()
                relations = checkpoint.results(self.docs)
            else:
                if on_stage_progress is None:
                    relations, failed_docs = extractor.query(self.docs)
                else:
                    _report_progress(on_stage_progress, "relation_extraction", 0, len(self.docs))
                    relations, failed_docs = extractor.query(
                        self.docs, on_document_settled=on_document_settled,
                    )
            if perf_metrics is not None:
                perf_metrics["relation_extraction_seconds"] = round(time.perf_counter() - stage_started, 3)
                perf_metrics["relation_extraction"] = dict(extractor.metrics)
                perf_metrics["relation_result_count"] = len(relations)
                perf_metrics["failed_chunk_count"] = len(failed_docs)
            self.docs = []
            if on_stage_progress is not None:
                _report_progress(on_stage_progress, "graph_materialized", 0, 1)
            stage_started = time.perf_counter()
            write_to_json(self.relations_save_path, relations, self.encrypt_fn)
            if perf_metrics is not None:
                perf_metrics["relations_save_seconds"] = round(time.perf_counter() - stage_started, 3)
            logger.info(f"Relations saved: {self.relations_save_path}")

            self.clear_docs()
            # 构建每文件子知识图谱（失败不中断主图构建）
            stage_started = time.perf_counter()
            try:
                self.build_subgraphs(relations, lang)
            except Exception as e:
                logger.warning(f"子图谱构建异常（不影响主图）: {e}")
            if perf_metrics is not None:
                perf_metrics["subgraph_build_seconds"] = round(time.perf_counter() - stage_started, 3)

            stage_started = time.perf_counter()
            merger = GraphMerger(self.graph)
            merger.merge(relations, lang)
            if perf_metrics is not None:
                perf_metrics["main_graph_merge_seconds"] = round(time.perf_counter() - stage_started, 3)
            stage_started = time.perf_counter()
            merger.save_graph(self.graph_save_path, self.encrypt_fn)
            if perf_metrics is not None:
                perf_metrics["main_graph_save_seconds"] = round(time.perf_counter() - stage_started, 3)

            stage_started = time.perf_counter()
            self._setup_save_path(self.graph_name)
            self._setup_graph()
            if perf_metrics is not None:
                perf_metrics["main_graph_reload_seconds"] = round(time.perf_counter() - stage_started, 3)
            if on_stage_progress is not None:
                _report_progress(on_stage_progress, "graph_materialized", 1, 1)

            if self.conceptualize:
                stage_started = time.perf_counter()
                self._process_concepts_and_clusters(lang, top_k, threshold, max_workers, batch_size)
                if perf_metrics is not None:
                    perf_metrics["conceptualize_seconds"] = round(time.perf_counter() - stage_started, 3)
            logger.info("Graph built successfully")

            stage_started = time.perf_counter()
            if on_stage_progress is None:
                self._init_vector_db(batch_size)
            else:
                self._init_vector_db(batch_size, on_stage_progress)
            if perf_metrics is not None:
                perf_metrics["graph_vector_index_seconds"] = round(time.perf_counter() - stage_started, 3)
            self._clear_rag_model_cache()
            if checkpoint is not None and not failed_docs:
                checkpoint.clear()

        except ConnectionError as e:
            logger.error(f"Connection error: {e}")
            raise GraphRAGError("Graph building failed due to connection issue") from e
        except TimeoutError as e:
            logger.error(f"Timeout error: {e}")
            raise GraphRAGError("Graph building failed due to timeout") from e
        except Exception as e:
            raise GraphRAGError("Graph building failed") from e

        if perf_metrics is not None:
            perf_metrics["graph_build_total_seconds"] = round(time.perf_counter() - graph_started, 3)
            perf_metrics["final_graph_node_count"] = self.graph.number_of_nodes()
            perf_metrics["final_graph_edge_count"] = self.graph.number_of_edges()
            logger.info("[PERF] graph_build metrics={}", perf_metrics)
        return failed_docs

    def build_subgraphs(self, relations: List[dict], lang: Lang = Lang.CH) -> dict:
        """按 file_id 分组构建每文件子知识图谱并独立持久化。

        每个 file_id 对应一个独立的子图谱，实现「单个文件 ↔ 一个子知识图谱」的一一映射。
        子图谱保存到 {work_dir}/subgraphs/{safe_filename}_subgraph.json。
        返回 {file_id: subgraph_path} 映射。
        """
        file_groups = defaultdict(list)
        for rel in relations:
            fid = str(rel.get("file_id", ""))
            if fid:
                file_groups[fid].append(rel)

        subgraph_dir = os.path.join(self.work_dir, "subgraphs", self.graph_name)
        os.makedirs(subgraph_dir, exist_ok=True)

        result = {}
        for file_id, file_rels in file_groups.items():
            sub_graph = NetworkxGraph(is_digraph=True)
            merger = GraphMerger(sub_graph)
            merger.merge(file_rels, lang)
            safe_name = self._safe_filename(file_id)
            sub_path = os.path.join(subgraph_dir, f"{safe_name}_subgraph.json")
            merger.save_graph(sub_path, self.encrypt_fn)
            result[file_id] = sub_path
            logger.info(f"子图谱构建: {file_id} -> {sub_path} "
                        f"(nodes={sub_graph.number_of_nodes()}, edges={sub_graph.number_of_edges()})")
        return result

    @staticmethod
    def _safe_filename(file_id: str) -> str:
        """将文件路径/名称转换为安全的文件名（去除路径分隔符与特殊字符）。"""
        base = os.path.basename(file_id)
        name, ext = os.path.splitext(base)
        safe = re.sub(r'[^\w\-]', '_', f"{name}{ext}")
        return safe

    def _save_manifest(self, path, manifest):
        atomic_write_json(path, manifest)

    def _load_manifest(self, path):
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}

    def _disable_auto_save(self, vector_store):
        try:
            from mx_rag.storage.vectorstore.faiss_npu import MindFAISS
            if isinstance(vector_store, MindFAISS):
                vector_store.auto_save = False
                return True
        except ImportError:
            pass
        return False

    def _enable_auto_save_and_flush(self, vector_store, was_disabled):
        if was_disabled:
            try:
                from mx_rag.storage.vectorstore.faiss_npu import MindFAISS
                if isinstance(vector_store, MindFAISS):
                    vector_store.auto_save = True
                    vector_store.save_local()
                    return
            except ImportError:
                pass
        try:
            vector_store.save_local()
        except (AttributeError, Exception):
            pass

    def _sync_vector_store_incremental(self, current_texts, vector_store, manifest_path, batch_size, store_name,
                                       event_name=None, on_stage_progress=None):
        with get_triple_manifest_lock(manifest_path):
            manifest = self._load_manifest(manifest_path)

            # 只对清单中不存在的文本做增量向量化，避免全量重建和删除存量数据
            new_texts = [t for t in current_texts if t not in manifest]
            if not new_texts:
                logger.info(f"{store_name}: no new texts to embed, skipping.")
                if on_stage_progress is not None:
                    _report_progress(on_stage_progress, event_name, 0, 0)
                self._write_triple_index_state_if_needed(
                    manifest_path, vector_store, manifest, current_texts
                )
                return
            if on_stage_progress is not None:
                _report_progress(on_stage_progress, event_name, 0, len(new_texts))

            was_disabled = self._disable_auto_save(vector_store)

            max_existing_id = max(manifest.values()) if manifest else -1
            new_ids = list(range(max_existing_id + 1, max_existing_id + 1 + len(new_texts)))
            successful_texts = []
            successful_ids = []
            failure = None

            for start_index in range(0, len(new_texts), batch_size):
                batch_texts = new_texts[start_index: start_index + batch_size]
                batch_ids = new_ids[start_index: start_index + batch_size]
                try:
                    embeddings = self.embedding_model.embed_documents(
                        batch_texts, batch_size=batch_size
                    )
                    vector_store.add(batch_ids, np.asarray(embeddings))
                except Exception as e:
                    logger.error(
                        f"{store_name}: failed to embed/add vectors for batch "
                        f"starting at {start_index}: {e}"
                    )
                    failure = e
                    break
                successful_texts.extend(batch_texts)
                successful_ids.extend(batch_ids)
                _report_progress(on_stage_progress, event_name, len(successful_texts), len(new_texts))

            for text, vid in zip(successful_texts, successful_ids):
                manifest[text] = vid

            self._enable_auto_save_and_flush(vector_store, was_disabled)
            self._save_manifest(manifest_path, manifest)
            self._write_triple_index_state_if_needed(
                manifest_path, vector_store, manifest, current_texts
            )

            if failure is not None:
                raise RuntimeError(
                    f"{store_name}: vector sync failed after "
                    f"{len(successful_texts)} successful entries"
                ) from failure
            logger.info(f"{store_name}: embedded {len(new_texts)} new texts.")

    def _write_triple_index_state_if_needed(self, manifest_path, vector_store, manifest, current_texts):
        triple_manifest_path = getattr(self, "triples_manifest_path", None)
        if not manifest_path or manifest_path != triple_manifest_path:
            return
        total = None
        for attr_name in ("ntotal", "get_ntotal"):
            attr = getattr(vector_store, attr_name, None)
            if callable(attr):
                try:
                    total = int(attr())
                    break
                except Exception:
                    total = None
            elif isinstance(attr, int):
                total = attr
                break
        if total is None:
            total = len(manifest)
        write_triple_index_state(
            manifest_path,
            len(manifest),
            total,
            compute_triples_signature(current_texts),
        )

    def _sync_triples_chunks_store_incremental(self, triple_names_tmp):
        # 通过 manifest 跟踪已入库的 triple，只对库中不包含的元素做增量入库
        manifest = self._load_manifest(self.triples_chunks_manifest_path)

        new_texts = [t for t in triple_names_tmp if t not in manifest]
        if not new_texts:
            logger.info("Triple chunks store: no new elements to add, skipping.")
            return

        new_docs = [MxDocument(page_content=triple_name, document_name="triple_name")
                    for triple_name in new_texts]
        try:
            inserted_ids = self.triples_chunks_store.add(new_docs, document_id=0)
            logger.info(f"Triple chunks store: incrementally added {len(new_texts)} new documents.")
        except Exception as e:
            logger.error(f"Triple chunks store: failed to add documents: {e}")
            raise RuntimeError("Triple chunks store sync failed") from e

        for t, cid in zip(new_texts, inserted_ids):
            manifest[t] = cid
        self._save_manifest(self.triples_chunks_manifest_path, manifest)

    def _init_vector_db(self, batch_size, on_stage_progress=None):
        # 图谱或 manifest 变化后必须让 GraphRAGModel 重新收集三元组/加载映射，
        # 不能继续复用旧的稀疏 id 下标缓存。
        self._clear_rag_model_cache()
        node_names = []
        for node, data in self.graph.get_nodes():
            if not str(node).strip():
                continue
            node_names.append(str(node))

        logger.info("Building node embedding database (incremental)...")
        node_progress = ("node_vector", on_stage_progress) if on_stage_progress is not None else ()
        self._sync_vector_store_incremental(
            node_names, self.node_vector_store, self.node_manifest_path, batch_size, "Node embedding",
            *node_progress,
        )

        edges = self.graph.get_edges()
        triple_names = []
        triple_names_tmp = []
        for u, v, data in edges:
            if data['relation'] != 'text_conclude':
                triple_names.append(str(u) + " " + str(data['relation']) + " " + str(v))
                triple_names_tmp.append(str(u) + "->&" + str(data['relation']) + "->&" + str(v))

        logger.info(f"Building triple chunk to database (incremental)...: {len(triple_names_tmp)}")
        self._sync_triples_chunks_store_incremental(triple_names_tmp)

        logger.info("Building triple embedding database (incremental)...")
        triple_progress = ("triple_vector", on_stage_progress) if on_stage_progress is not None else ()
        self._sync_vector_store_incremental(
            triple_names, self.triples_vector_store, self.triples_manifest_path, batch_size, "Triple embedding",
            *triple_progress,
        )


    def delete_graph(
            self,
            **kwargs,
    ):
        self._clear_rag_model_cache()
        self.graph.delete_graph()

        self.node_vector_store.drop_collection()
        if self.concept_vector_store is not None:
            self.concept_vector_store.drop_collection()

        if self.triples_vector_store is not None:
            self.triples_vector_store.drop_collection()

        for manifest_path in (self.node_manifest_path, self.triples_manifest_path, self.triples_chunks_manifest_path):
            if manifest_path and os.path.exists(manifest_path):
                os.remove(manifest_path)
        if self.triples_manifest_path:
            state_path = triple_index_state_path(self.triples_manifest_path)
            if os.path.exists(state_path):
                os.remove(state_path)

    @validate_params(
        question=dict(validator=lambda x: isinstance(x, str) and 0 < len(x) <= TEXT_MAX_LEN,
                      message=f"param must be a str and its length meets (0, {TEXT_MAX_LEN}]"))
    def retrieve_graph(self, question: str, **kwargs):
        if self.graph.number_of_nodes() == 0:
            raise GraphRAGError("Empty graph, first build the graph")

        use_text = kwargs.pop("use_text", True)
        batch_size = kwargs.pop("batch_size", 4)
        similarity_tail_threshold = kwargs.pop("similarity_tail_threshold", 0.0)
        retrieval_top_k = kwargs.pop("retrieval_top_k", 40)
        reranker_top_k = kwargs.pop("reranker_top_k", 20)
        subgraph_depth = kwargs.pop("subgraph_depth", 2)
        entity_extract_prompt = kwargs.pop("entity_extract_prompt", "")
        use_semantic_triples = kwargs.pop("use_semantic_triples", True)

        node_vector_store_wrapper = VectorStoreWrapper(vector_store=self.node_vector_store)
        if self.conceptualize:
            concept_vector_store_wrapper = VectorStoreWrapper(vector_store=self.concept_vector_store)
        else:
            concept_vector_store_wrapper = None

        triples_vector_store_wrapper = VectorStoreWrapper(vector_store=self.triples_vector_store)

        rag_model = self._get_rag_model(
            node_vector_store_wrapper,
            triples_vector_store_wrapper,
            concept_vector_store_wrapper,
            use_text,
            batch_size,
            similarity_tail_threshold,
            retrieval_top_k,
            reranker_top_k,
            subgraph_depth,
            entity_extract_prompt,
        )

        def get_node_raw_text_nodes(node: str) -> List[str]:
            attributes = self.graph.get_node_attributes(node)
            if "raw_text" in attributes.get("type", []):
                return [node]

            raw_text_nodes = []
            neighbors = self.graph.neighbors(u)
            for neighbor in neighbors:
                neighbor_attributes = self.graph.get_node_attributes(neighbor)
                if "raw_text" in neighbor_attributes.get("type", []):
                    raw_text_nodes.append(neighbor)

            return raw_text_nodes

        all_raw_text_nodes = []
        _, _, triples = rag_model.generate_new([question])
        for triple in triples:
            u, _, v = triple
            all_raw_text_nodes.extend(get_node_raw_text_nodes(u))
            all_raw_text_nodes.extend(get_node_raw_text_nodes(v))

        return list(set(all_raw_text_nodes))

    def retrieve_graph_with_ppr(self, question: str, **kwargs):
        if self.graph.number_of_nodes() == 0:
            raise GraphRAGError("Empty graph, first build the graph")

        use_text = kwargs.pop("use_text", True)
        batch_size = kwargs.pop("batch_size", 4)
        use_semantic_triples = kwargs.pop("use_semantic_triples", True)
        similarity_tail_threshold = kwargs.pop("similarity_tail_threshold", 0.0)
        retrieval_top_k = kwargs.pop("retrieval_top_k", 40)
        reranker_top_k = kwargs.pop("reranker_top_k", 20)
        subgraph_depth = kwargs.pop("subgraph_depth", 2)
        entity_extract_prompt = kwargs.pop("entity_extract_prompt", "")

        node_vector_store_wrapper = VectorStoreWrapper(vector_store=self.node_vector_store)
        if self.conceptualize:
            concept_vector_store_wrapper = VectorStoreWrapper(vector_store=self.concept_vector_store)
        else:
            concept_vector_store_wrapper = None

        triples_vector_store_wrapper = VectorStoreWrapper(vector_store=self.triples_vector_store)

        rag_model = self._get_rag_model(
            node_vector_store_wrapper,
            triples_vector_store_wrapper,
            concept_vector_store_wrapper,
            use_text,
            batch_size,
            similarity_tail_threshold,
            retrieval_top_k,
            reranker_top_k,
            subgraph_depth,
            entity_extract_prompt,
        )

        # generate_retrieval_no_ppr generate_retrieval_normalize_ppr generate_retrieval_bm25_pass_ppr generate_retrieval
        chunks, filed_ids, top_k_triple_elements = rag_model.generate_retrieval_normalize_ppr(
            question,
            retrieval_top_k,
            use_semantic_triples=use_semantic_triples,
        )

        head_nodes, relations, tail_nodes = top_k_triple_elements
        links = []
        nodes = []
        for head_node, relation, tail_node in zip(head_nodes, relations, tail_nodes):
            link = {"source": head_node, "target": tail_node, "relation": relation}
            links.append(link)
            nodes.append({"name": head_node, "attributes": self.graph.get_node_attributes(head_node)})
            nodes.append({"name": tail_node, "attributes": self.graph.get_node_attributes(tail_node)})

        chunks_info = [ {'content':chunk, 'file_id':file_id} for chunk, file_id in zip(chunks, filed_ids)]

        return {"nodes": nodes, "links": links, 'chunks': chunks_info }

    def as_retriever(self, **kwargs):
        self._setup_save_path(self.graph_name)
        self._setup_graph()

        use_text = kwargs.pop("use_text", True)
        batch_size = kwargs.pop("batch_size", 4)
        similarity_tail_threshold = kwargs.pop("similarity_tail_threshold", 0.0)
        retrieval_top_k = kwargs.pop("retrieval_top_k", 40)
        reranker_top_k = kwargs.pop("reranker_top_k", 20)
        subgraph_depth = kwargs.pop("subgraph_depth", 2)
        node_vector_store_wrapper = VectorStoreWrapper(vector_store=self.node_vector_store)
        if self.conceptualize:
            concept_vector_store_wrapper = VectorStoreWrapper(vector_store=self.concept_vector_store)
        else:
            concept_vector_store_wrapper = None

        triples_vector_store_wrapper = VectorStoreWrapper(vector_store=self.triples_vector_store)

        rag_model = self._get_rag_model(
            node_vector_store_wrapper,
            triples_vector_store_wrapper,
            concept_vector_store_wrapper,
            use_text,
            batch_size,
            similarity_tail_threshold,
            retrieval_top_k,
            reranker_top_k,
            subgraph_depth,
            "",
        )
        return GraphRetriever(graph_rag_model=rag_model)

    def _clear_rag_model_cache(self):
        self._rag_model_cache.clear()

    def _graph_cache_version(self) -> Tuple[int, int]:
        return self.graph.number_of_nodes(), self.graph.number_of_edges()

    def _get_rag_model(
        self,
        node_vector_store_wrapper: VectorStoreWrapper,
        triples_vector_store_wrapper: VectorStoreWrapper,
        concept_vector_store_wrapper: Optional[VectorStoreWrapper],
        use_text: bool,
        batch_size: int,
        similarity_tail_threshold: float,
        retrieval_top_k: int,
        reranker_top_k: int,
        subgraph_depth: int,
        entity_extract_prompt: str,
    ) -> GraphRAGModel:
        cache_key = (
            self._graph_cache_version(),
            use_text,
            batch_size,
            similarity_tail_threshold,
            retrieval_top_k,
            reranker_top_k,
            subgraph_depth,
            entity_extract_prompt,
        )
        rag_model = self._rag_model_cache.get(cache_key)
        if rag_model is not None:
            return rag_model

        rag_model = GraphRAGModel(
            llm=self.primary_llm, llm_config=self.primary_llm_config,
            embed_func=self.embedding_model.embed_documents,
            graph_store=self.graph,
            vector_store=node_vector_store_wrapper,
            triples_vector_store=triples_vector_store_wrapper,
            vector_store_concept=concept_vector_store_wrapper,
            triples_chunks_store=self.triples_chunks_store,
            reranker=self.rerank_model,
            use_text=use_text,
            batch_size=batch_size,
            similarity_tail_threshold=similarity_tail_threshold,
            retrieval_top_k=retrieval_top_k,
            reranker_top_k=reranker_top_k,
            subgraph_depth=subgraph_depth,
            entity_extract_prompt=entity_extract_prompt,
            triples_manifest_path=self.triples_manifest_path,
        )
        self._rag_model_cache = {cache_key: rag_model}
        return rag_model

    def _init_vector_store(self, **kwargs):
        self.node_vector_store = kwargs.pop("node_vector_store", None)
        self.concept_vector_store = kwargs.pop("concept_vector_store", None)
        self.triples_vector_store = kwargs.pop("triples_vector_store", None)
        self.triples_chunks_store = kwargs.pop("triples_chunks_store", None)

        if self.node_vector_store is None:
            self.node_vector_store = VectorStorageFactory.create_storage(
                vector_type="npu_faiss_db",
                x_dim=self.dim,
                load_local_index=self.node_vectors_path,
                devs=self.devs
            )
        elif not isinstance(self.node_vector_store, VectorStore):
            raise GraphRAGError("node_vector_store must be an instance of VectorStore")
        if self.conceptualize:
            if self.concept_vector_store is None:
                self.concept_vector_store = VectorStorageFactory.create_storage(
                    vector_type="npu_faiss_db",
                    x_dim=self.dim,
                    load_local_index=self.concept_vectors_path,
                    devs=self.devs
                )
            elif not isinstance(self.concept_vector_store, VectorStore):
                raise GraphRAGError("concept_vector_store must be an instance of VectorStore")

    def _setup_graph(self, **kwargs):
        if self.graph_type == "networkx":
            self.graph = NetworkxGraph(path=self.graph_save_path, decrypt_fn=self.decrypt_fn)
        else:
            if self.age_graph is None:
                if "age_graph" not in kwargs:
                    raise GraphRAGError("graph_conf must be specified in case of opengauss graph")
                self.age_graph = kwargs.pop("age_graph")
            if not isinstance(self.age_graph, openGaussAGEGraph):
                raise GraphRAGError("graph_conf must be an instance of OpenGaussSettings")
            self.graph = OpenGaussGraph(self.age_graph.graph_name, self.age_graph)

    def _setup_save_path(self, graph_name):
        self.graph_save_path = os.path.join(self.work_dir, f"{graph_name}.json")
        self.relations_save_path = os.path.join(self.work_dir, f"{graph_name}_relations.json")
        self.concepts_save_path = os.path.join(self.work_dir, f"{graph_name}_concepts.json")
        self.synset_save_path = os.path.join(self.work_dir, f"{graph_name}_synset.json")
        self.node_vectors_path = os.path.join(self.work_dir, f"{graph_name}_node_vectors.index")
        self.concept_vectors_path = os.path.join(self.work_dir, f"{graph_name}_concept_vectors.index")
        self.node_manifest_path = os.path.join(self.work_dir, f"{graph_name}_node_manifest.json")
        self.triples_manifest_path = os.path.join(self.work_dir, f"{graph_name}_triples_manifest.json")
        self.triples_chunks_manifest_path = os.path.join(self.work_dir, f"{graph_name}_triples_chunks_manifest.json")

    def _process_concepts_and_clusters(self, lang, top_k, threshold, max_workers, batch_size):
        if self.concept_embedding is None:
            self.concept_embedding = ConceptEmbedding(
                self.embedding_model.embed_documents
            )
        concepts = GraphConceptualizer(
            self.primary_llm,
            self.graph,
            lang=lang,
            prompts=self.conceptualizer_prompts,
            max_workers=max_workers,
        ).conceptualize()
        write_to_json(self.concepts_save_path, concepts, self.encrypt_fn)
        logger.info(f"Concepts saved: {self.concepts_save_path}")

        embeddings = self.concept_embedding.embed(concepts, batch_size)
        vector_store_wrapper = VectorStoreWrapper(self.concept_vector_store)
        graph = NetworkxGraph(is_digraph=False)
        cluster = ConceptCluster(vector_store=vector_store_wrapper, graph=graph)
        clusters = cluster.find_clusters(embeddings, top_k=top_k, threshold=threshold, batch_size=batch_size)
        write_to_json(self.synset_save_path, [list(c) for c in clusters], self.encrypt_fn)
        logger.info(f"Clusters saved: {self.synset_save_path}")

        merger = ConceptGraphMerger(self.graph, batch_size)
        merger.merge_concepts_and_synset(concepts, clusters)
        merger.save_graph(self.graph_save_path, self.encrypt_fn)
