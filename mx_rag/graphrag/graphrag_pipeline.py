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
from collections import defaultdict
from typing import Dict, List, Optional, Callable, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger
from langchain_core.embeddings import Embeddings
from langchain_opengauss import openGaussAGEGraph
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict

from mx_rag.storage.document_store.base_storage import StorageError, MxDocument
from mx_rag.storage.vectorstore import VectorStorageFactory
from mx_rag.storage.vectorstore.vectorstore import VectorStore
from mx_rag.utils import Lang
from mx_rag.graphrag.relation_extraction import LLMRelationExtractor
from mx_rag.graphrag.graph_merger import GraphMerger
from mx_rag.graphrag.concept_graph_merger import ConceptGraphMerger
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph
from mx_rag.graphrag.graphs.opengauss_graph import OpenGaussGraph
from mx_rag.graphrag.graph_conceptualizer import GraphConceptualizer
from mx_rag.graphrag.concept_clustering import ConceptCluster
from mx_rag.graphrag.concept_embedding import ConceptEmbedding
from mx_rag.graphrag.graph_rag_model import GraphRAGModel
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

    def delete_file(self, file_name: str, save_graph: bool = True):
        self._clear_rag_model_cache()
        # delete edges
        all_edges = self.graph.get_edges()
        remove_list = []

        logger.info(f"edges count is {len(all_edges)} before delete")
        for edge in all_edges:
            if 'file_id' in edge[2] and file_name in edge[2]['file_id']:
                if file_name == edge[2]['file_id']:
                    remove_list.append([edge[0], edge[1]])
                else:
                    new_file_id_list = edge[2]['file_id'].split(',')
                    new_file_id_list = [file for file in new_file_id_list if file != file_name]
                    new_file_id = ','.join(new_file_id_list)
                    self.graph.edit_edge(edge[0], edge[1], 'file_id', new_file_id, "")

        for edge in remove_list:
            self.graph.remove_edge(edge[0], edge[1])

        new_all_edges = self.graph.get_edges()
        logger.info(f"edges count is {len(new_all_edges)} after delete")

        logger.info(f"node count is {len(list(self.graph.get_nodes()))} before delete")
        nodes_to_remove = [node for node in self.graph.get_nodes()
                           if self.graph.in_degree(node) == 0 and self.graph.out_degree(node) == 0]
        node_list = self.graph.get_nodes()

        for node in node_list:
            if 'file_id' in node and file_name in node['file_id']:
                new_file_id_list = node['file_id'].split(',')
                new_file_id_list = [file for file in new_file_id_list if file != file_name]
                new_file_id = ','.join(new_file_id_list)
                self.graph.edit_edge(node, 'file_id', new_file_id, "")

        for i in nodes_to_remove:
            self.graph.remove_node(i)

        if save_graph:
            self.graph.save(self.graph_save_path)

        logger.info(f"node count is {len(list(self.graph.get_nodes()))} after delete")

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
    ):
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
            )
            relations = extractor.query(self.docs)
            self.docs = []
            write_to_json(self.relations_save_path, relations, self.encrypt_fn)
            logger.info(f"Relations saved: {self.relations_save_path}")

            # 构建每文件子知识图谱（失败不中断主图构建）
            try:
                self.build_subgraphs(relations, lang)
            except Exception as e:
                logger.warning(f"子图谱构建异常（不影响主图）: {e}")

            merger = GraphMerger(self.graph)
            merger.merge(relations, lang)
            merger.save_graph(self.graph_save_path, self.encrypt_fn)

            self._setup_save_path(self.graph_name)
            self._setup_graph()

            if self.conceptualize:
                self._process_concepts_and_clusters(lang, top_k, threshold, max_workers, batch_size)
            logger.info("Graph built successfully")

            self._init_vector_db(batch_size)
            self._clear_rag_model_cache()

        except ConnectionError as e:
            logger.error(f"Connection error: {e}")
            raise GraphRAGError("Graph building failed due to connection issue") from e
        except TimeoutError as e:
            logger.error(f"Timeout error: {e}")
            raise GraphRAGError("Graph building failed due to timeout") from e
        except Exception as e:
            raise GraphRAGError("Graph building failed") from e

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

    def _init_vector_db(self, batch_size):
        def embed_to_vector_db(texts, vector_store_wrapper):
            vector_store_wrapper.clear()
            for start_index in range(0, len(texts), batch_size):
                batch_texts = texts[start_index: start_index + batch_size]
                # Batch embedding for efficiency
                embeddings = self.embedding_model.embed_documents(batch_texts, batch_size=batch_size)
                actual_count = len(batch_texts)
                vector_store_wrapper.add(
                    np.asarray(embeddings), np.arange(start_index, start_index + actual_count).tolist()
                )
            vector_store_wrapper.save()

        chunks = set()
        node_names=[]
        for node, data in self.graph.get_nodes():
            if not str(node).strip():
                continue
            if "raw_text" in data["type"]:
                chunks.add(str(node))
            node_names.append(str(node))

        logger.info("Building node embedding database...")
        node_vector_store_wrapper = VectorStoreWrapper(vector_store=self.node_vector_store)
        embed_to_vector_db(node_names, node_vector_store_wrapper)

        edges = self.graph.get_edges()
        triple_names = []
        triple_names_tmp = []
        for u, v, data in edges:
            if data['relation'] != 'text_conclude':
                triple_names.append(str(u) + " " + str(data['relation']) + " " + str(v))
                triple_names_tmp.append(str(u) + "->&" + str(data['relation']) + "->&" + str(v))

        logger.info(f"Building triple chunk to database...: {len(triple_names_tmp)}")
        self.triples_chunks_store.add([MxDocument(page_content=triple_name, document_name="triple_name") for triple_name in triple_names_tmp], document_id=0)
        logger.info("Building triple embedding database...")
        triples_vector_store_wrapper = VectorStoreWrapper(vector_store=self.triples_vector_store)
        embed_to_vector_db(triple_names, triples_vector_store_wrapper)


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

    def retrieve_graph_new(self, question: str, **kwargs):
        if self.graph.number_of_nodes() == 0:
            raise GraphRAGError("Empty graph, first build the graph")

        use_text = kwargs.pop("use_text", True)
        batch_size = kwargs.pop("batch_size", 4)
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
        chunks_vector_store_wrapper = VectorStoreWrapper(vector_store=self.chunks_vector_store)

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
        rag_model.chunks_vector_store = chunks_vector_store_wrapper

        entities_list, entity_to_nodes, triples = rag_model.generate_new([question])
        links = []
        nodes = []
        raw_text_nodes = set()
        nodes_index = {}
        index = 0
        for triple in triples:
            u, r, v = triple

            u_attributes = self.graph.get_node_attributes(u)
            v_attributes = self.graph.get_node_attributes(v)
            u_raw_text_nodes = []
            v_raw_text_nodes =[]
            if "raw_text" in u_attributes.get("type", []):
                u_raw_text_nodes = [u]
            else:
                for _u, _v, _attributes in self.graph.get_node_edges(u):
                    if 'text_conclude' in _attributes['relation']:
                        u_raw_text_nodes.append(_v)

            if "raw_text" in v_attributes.get("type", []):
                v_raw_text_nodes = [v]
            else:
                for _u, _v, _attributes in self.graph.get_node_edges(v):
                    if 'text_conclude' in _attributes['relation']:
                        v_raw_text_nodes.append(_v)


            link = {"source": u, "target": v, "relation": r, }
            links.append(link)

            for u_raw_text_node in u_raw_text_nodes:
                if nodes_index.get(u, -1) == -1:
                    nodes_index[u] = index
                    index = index + 1
                    nodes.append({"name": u, "attributes":u_attributes})

                    raw_text_nodes.add(u_raw_text_node)
                    link = {"source": u, "target": u_raw_text_node, "relation": "text_from"}
                    links.append(link)

            for v_raw_text_node in v_raw_text_nodes:
                if nodes_index.get(v, -1) == -1:
                    nodes_index[v] = index
                    index = index + 1
                    nodes.append({"name": v, "attributes": v_attributes})

                raw_text_nodes.add(v_raw_text_node)
                link = {"source": v, "target": v_raw_text_node, "relation": "text_from"}
                links.append(link)


        for entity in set(entities_list[0]):
            nodes.append({"name": f"子问题：{entity}", "attributes": {"type": "sub_question"}})
            # nodes_index[entity] = index
            # index = index + 1

            nodes_retrieved_by_entity = entity_to_nodes[entity]
            for i, node in enumerate(nodes_retrieved_by_entity):
                link = {"source": f"子问题：{entity}", "target": node, "relation": "direct_connect", }
                links.append(link)

                index = nodes_index.get(node, -1)
                if index != -1:
                    attributes = nodes[index]["attributes"]
                    attributes = {**attributes, "number_id": i + 1}
                    nodes[index] = {"name": node, "attributes": attributes}

        for node in raw_text_nodes:
            attributes = self.graph.get_node_attributes(node)
            nodes.append({"name": node, "attributes": attributes})

        tmp_node_names = set()
        tmp_nodes = []
        tmp_links = []
        for node in nodes:
            if node["name"] not in tmp_node_names:
                tmp_nodes.append(node)
                tmp_node_names.add(node["name"])
        for link in links:
            if link["source"] in tmp_node_names and link["target"] in tmp_node_names:
                tmp_links.append(link)
        return {"nodes": tmp_nodes, "links": tmp_links}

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
            entity_extract_prompt=entity_extract_prompt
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
