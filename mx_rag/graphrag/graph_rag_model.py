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

import concurrent.futures
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import Counter
from typing import Any, Callable, List, Optional, Set, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm

from mx_rag.graphrag.graphs.graph_store import GraphStore
from mx_rag.graphrag.graphs.opengauss_graph import OpenGaussGraph
from mx_rag.graphrag.prompts.evaluate_qa import TEXT_RAG_TEMPLATE
from mx_rag.graphrag.qa_base_model import QABaseModel
from mx_rag.graphrag.vector_stores.vector_store_wrapper import VectorStoreWrapper
from mx_rag.llm import LLMParameterConfig, Text2TextLLM
from mx_rag.reranker.reranker import Reranker
from mx_rag.retrievers import FullTextRetriever
from mx_rag.storage.document_store import Docstore, MxDocument
from mx_rag.utils.common import validate_params


_TRIPLE_MANIFEST_LOCKS = {}
_TRIPLE_MANIFEST_LOCKS_GUARD = threading.Lock()


def get_triple_manifest_lock(manifest_path: str) -> threading.RLock:
    """Return a process-wide reentrant lock for a manifest path."""
    key = os.path.abspath(manifest_path) if manifest_path else "__default_triple_manifest__"
    with _TRIPLE_MANIFEST_LOCKS_GUARD:
        lock = _TRIPLE_MANIFEST_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _TRIPLE_MANIFEST_LOCKS[key] = lock
        return lock


def atomic_write_json(path: str, payload) -> None:
    """Atomically replace a JSON file via a sibling temporary file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
        dir=directory,
    )
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.warning("failed to remove temporary manifest {}: {}", tmp_path, exc)


def triple_index_state_path(manifest_path: str) -> str:
    return f"{manifest_path}.state.json"


def _manifest_file_signature(manifest_path: str):
    try:
        stat = os.stat(manifest_path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def compute_triples_signature(triple_names) -> str:
    """Order-independent digest of the current triple texts."""
    digest = hashlib.sha256()
    for name in sorted(str(name) for name in triple_names):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def write_triple_index_state(manifest_path: str, manifest_count: int,
                             index_total: int, triples_signature: str) -> None:
    """Write a lightweight consistency sentinel for a triple manifest."""
    if not manifest_path:
        return
    signature = _manifest_file_signature(manifest_path)
    if signature is None:
        return
    state = {
        "version": 1,
        "manifest_signature": list(signature),
        "manifest_count": int(manifest_count),
        "index_total": int(index_total),
        "triples_signature": triples_signature,
    }
    try:
        atomic_write_json(triple_index_state_path(manifest_path), state)
    except OSError as exc:
        logger.warning("failed to write triple index state {}: {}", manifest_path, exc)


class GraphRAGModel(QABaseModel):
    """
    GraphRAGModel integrates graph-based retrieval-augmented generation with LLMs.
    It manages embedding databases, retrieves relevant nodes, and generates answers using graph context.
    """

    @validate_params(
        reranker_top_k=dict(
            validator=lambda x: isinstance(x, int) and 0 < x <= 1000, 
            message="param must be an integer, value range [1, 1000]"
        ),
        retrieval_top_k=dict(
            validator=lambda x: isinstance(x, int) and 0 < x <= 1000,
            message="param must be an integer, value range [1, 1000]"
        ),
        subgraph_depth=dict(
            validator=lambda x: isinstance(x, int) and 1 <= x < 6, 
            message="param must be an integer, value range [1, 5]"
        ),
        similarity_tail_threshold=dict(
            validator=lambda x: isinstance(x, (float, int)) and 0.0 <= x <= 1.0, 
            message="param must be float or int and value range [0.0, 1.0]"
        ),
        use_text=dict(validator=lambda x: isinstance(x, bool), message="param must be a boolean")
    )
    def __init__(
        self,
        llm: Text2TextLLM,
        llm_config: LLMParameterConfig,
        embed_func: Callable[[List[str], int], List[Any]],
        graph_store: GraphStore,
        vector_store: VectorStoreWrapper,
        triples_vector_store: VectorStoreWrapper,
        triples_chunks_store: Docstore,
        metric: str = "generation",
        vector_store_concept: Optional[VectorStoreWrapper] = None,
        reranker: Optional[Reranker] = None,
        retrieval_top_k: int = 10,
        reranker_top_k: int = 10,
        subgraph_depth: int = 1,
        use_text: bool = False,
        batch_size=4,
        similarity_tail_threshold=0.3,
        min_number_texts=3,
        entity_extract_prompt: str = "",
        triples_manifest_path: str = "",
    ):
        """
        Initialize the GraphRAGModel with required components and configuration.
        """
        super().__init__(llm, llm_config, metric)
        self.embed_func = embed_func
        self.graph = graph_store
        self.vector_store = vector_store
        self.triples_vector_store = triples_vector_store
        self.vector_store_concept = vector_store_concept
        self.triples_chunks_store = triples_chunks_store
        self.triples_manifest_path = triples_manifest_path

        self.reranker = reranker
        self.subgraph = None
        self.retrieval_top_k = retrieval_top_k
        self.reranker_top_k = reranker_top_k
        self.subgraph_depth = subgraph_depth
        self.use_text = use_text
        self.batch_size = batch_size
        self.similarity_tail_threshold = similarity_tail_threshold
        self.min_number_text = min_number_texts
        self.entity_extract_prompt = entity_extract_prompt
        self.node_names: List[str] = []
        self.chunks = set()
        self.concepts: List[str] = []
        self.edges = []
        self.triple_names = []
        self.head_nodes = []
        self.tail_nodes = []
        self.relations = []
        self._triple_database_initialized = False
        self._triple_database_manifest_signature = None
        self._triple_manifest_cache = {}
        self._triple_manifest_cache_signature = None
        self._triple_parts_cache = {}
        self._triple_parts_cache_signature = None
        self._triple_names_digest = None
        self._triple_names_digest_key = None
        self._initialize_databases()

    @staticmethod
    def _gather_nodes_for_question(entities: List[str], entity_to_nodes: dict) -> List[str]:
        """Gather and deduplicate nodes for a single question."""
        retrieved_nodes = []
        seen_nodes = set()

        for entity in entities:
            for node in entity_to_nodes.get(entity, []):
                if node not in seen_nodes:
                    seen_nodes.add(node)
                    retrieved_nodes.append(node)

        return retrieved_nodes

    def _safe_embed_func(self, *args, **kwargs):
        embeddings = self.embed_func(*args, **kwargs)
        if not (isinstance(embeddings, (List, np.ndarray)) and len(embeddings) > 0):
            raise ValueError(f"callback function {self.embed_func.__name__}"
                             f" returned invalid result, should be List[Any]")
        return embeddings

    def search_index(self, query, top_k) -> List[str]:
        try:

            query_embedding = np.asarray(self._safe_embed_func([query]))
            _, idx = self.vector_store.search(query_embedding, top_k)
            idx = idx[0] if idx is not None and len(idx) > 0 else []
            
            text_nodes_set = set(self.chunk_node)
            retrieved = [self.node_names[i] for i in idx if self.node_names[i] in text_nodes_set]
            return retrieved
        except TypeError as e:
            logger.error(f"Type error in search_index: {e}")
            raise
        except ValueError as e:
            logger.error(f"Value error in search_index: {e}")
            raise
        except Exception as e:
            logger.error(f"search_index error: {e}")
            raise
    
    @validate_params(top_k=dict(validator=lambda x: isinstance(x, int) and 0 < x <= 1000,
                                message="top_k must be an integer, value range in [1, 1000]"))
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        Retrieves top-k relevant node names for a given query using node and concept embeddings.

        Args:
            query: The input query string.
            top_k: Number of top nodes to retrieve.

        Returns:
            List of retrieved node names.
        """
        try:
            query_embedding = np.asarray(self._safe_embed_func([query]))
            _, idx = self.vector_store.search(query_embedding, top_k)
            retrieved = [self.node_names[i] for i in idx[0] if i != -1] if idx and len(idx[0]) > 0 else []

            if self.vector_store_concept is not None:
                _, idx_concept = self.vector_store_concept.search(query_embedding, top_k)
                concept_nodes = (
                    [self.node_names[i] for i in idx_concept[0] if i != -1] 
                    if idx_concept and len(idx_concept[0]) > 0 else []
                )
                # Merge and deduplicate, preserving order and prioritizing most frequent
                all_nodes = retrieved + concept_nodes
                return [item for item, _ in Counter(all_nodes).most_common(top_k)]

            return retrieved
        except TypeError as e:
            logger.error(f"Type error in retrieve: {e}")
            return []
        except ValueError as e:
            logger.error(f"Value error in retrieve: {e}")
            return []
        except Exception as e:
            logger.error(f"Error: {e}")
            return []

    def get_bm25_params(self, query: str, *, lemmatized: Optional[str] = None) -> tuple:
        """Get BM25 sigmoid parameters based on query length.

        Longer queries tend to have higher raw BM25 scores, so we adjust
        the sigmoid midpoint and steepness accordingly.

        Returns:
            (midpoint, steepness) for sigmoid normalization.
        """
        # if lemmatized is None:
        #     from mem0.utils.lemmatization import lemmatize_for_bm25
        #
        #     lemmatized = lemmatize_for_bm25(query)
        prompt = """你是专业关键词提取器。从以下文本提取核心关键词/关键短语：
- 优先名词/名词短语、专业术语
- 不要泛义词（如“系统、方法、技术”）、不要虚词
- 直接输出逗号分隔列表，不要解释、不要多余文字

文本：
{text}"""

        query_terms = self._plain_generate([prompt.format(text=query)])[0].strip()
        num_terms = len(query_terms.split(","))
        if num_terms <= 3:
            return 5.0, 0.7
        elif num_terms <= 6:
            return 7.0, 0.6
        elif num_terms <= 9:
            return 9.0, 0.5
        elif num_terms <= 15:
            return 10.0, 0.5
        else:
            return 12.0, 0.5

    def normalize_bm25(self, raw_score: float, midpoint: float, steepness: float) -> float:
        """Normalize BM25 score to [0, 1] using logistic sigmoid.

        Args:
            raw_score: Raw BM25 score (unbounded, typically 0-20+).
            midpoint: Score at which sigmoid outputs 0.5.
            steepness: Controls how quickly sigmoid transitions.

        Returns:
            Normalized score in range [0, 1].
        """
        if raw_score <=0:
            return raw_score

        return 1.0 / (1.0 + math.exp(-steepness * (raw_score - midpoint)))

    def query_to_triples_by_semantic(self, query, top_k=5):
        self._build_triple_embedding_database(allow_rebuild=False)
        if not self.triple_names:
            return [[], [], []], []
        query_embedding = np.asarray(self._safe_embed_func([query]))
        scores, idx = self.triples_vector_store.search(query_embedding, top_k)
        raw_scores = list(scores[0]) if scores is not None and len(scores) else []
        ids_row = list(idx[0]) if idx is not None and len(idx) else []

        # Keep ids and scores paired from the start: filtering -1 from ids only
        # would shift scores and associate a hit with another triple.
        pairs = []
        if len(ids_row) != len(raw_scores):
            logger.warning(
                "triple vector search returned {} ids but {} scores; missing scores default to 0.0",
                len(ids_row), len(raw_scores),
            )
        for position, raw_id in enumerate(ids_row):
            try:
                vector_id = int(raw_id)
            except (TypeError, ValueError):
                logger.warning("triple vector search returned non-integer id {!r}", raw_id)
                continue
            if vector_id == -1:
                continue
            if position < len(raw_scores):
                try:
                    score = float(raw_scores[position])
                except (TypeError, ValueError):
                    logger.warning("triple vector search returned non-numeric score {!r}", raw_scores[position])
                    score = 0.0
            else:
                score = 0.0
            pairs.append((vector_id, score))

        # 向量 id 由 manifest 分配，可能是删除/重建后的稀疏值；不能再直接当作
        # head_nodes/relations/tail_nodes 的列表下标使用。
        parts_by_id = self._triple_parts_by_vector_id()
        if parts_by_id is None:
            logger.warning("triple manifest is unreadable; skip semantic triple mapping")
            return [[], [], []], []
        head_nodes = []
        relations = []
        tail_nodes = []
        selected_scores = []

        if parts_by_id:
            for vector_id, score in pairs:
                parts = parts_by_id.get(vector_id)
                if parts is None:
                    continue
                head, relation, tail = parts
                head_nodes.append(head)
                relations.append(relation)
                tail_nodes.append(tail)
                selected_scores.append(score)
            if len(selected_scores) != len(pairs):
                logger.warning(
                    "triple index/graph drift: kept {}/{} semantic ids",
                    len(selected_scores), len(pairs),
                )
        else:
            # 兼容未传 triples_manifest_path 的旧 SDK 调用；三个列表必须同时
            # 可索引，任一列表偏短都不能按下标取值，否则仍会抛 IndexError。
            size = min(len(self.head_nodes), len(self.relations), len(self.tail_nodes))
            for vector_id, score in pairs:
                if not 0 <= vector_id < size:
                    logger.warning(
                        "triple index/graph drift: ignore out-of-range id {} (size={})",
                        vector_id, size,
                    )
                    continue
                head_nodes.append(self.head_nodes[vector_id])
                relations.append(self.relations[vector_id])
                tail_nodes.append(self.tail_nodes[vector_id])
                selected_scores.append(score)

        return [head_nodes, relations, tail_nodes], selected_scores

    def query_to_triples_by_bm25(self, query, top_k=5):
        self._build_triple_chunk_database()
        if not self.triple_names:
            return [[], [], []], []
        head_nodes = []
        relations = []
        tail_nodes = []

        docs_scores = []
        docs = self.triples_chunks_store.full_text_search(query, top_k)
        for doc in docs:
            items = doc.page_content.split("->&")
            if len(items) !=3:
                logger.warning(f"doc {doc.page_content} not triple format")
                continue
            head_nodes.append(items[0])
            relations.append(items[1])
            tail_nodes.append(items[2])
            docs_scores.append(doc.metadata['score'])

        return  [head_nodes, relations, tail_nodes], docs_scores

    def get_triples_for_nodes(self, nodes: List[str], n: int) -> List[str]:
        if isinstance(self.graph, OpenGaussGraph):
            triples = self.graph.subgraph(nodes, n)
        else:
            self._build_neighbor_subgraph(nodes, n)
            triples = self._extract_edges_with_attributes()

        return triples

    def construct_context_from_triples(self, triples: List[str]) -> List[str]:
        if not self.use_text:
            return [f"{u} {r} {v}" for u, r, v in triples]

        text_nodes = []
        seen = set()
        for _, r, v in triples:
            if r == 'text_conclude' and v not in seen:
                seen.add(v)
                text_nodes.append(v)

        if not text_nodes:
            return []

        return text_nodes

    @validate_params(nodes=dict(validator=lambda x: isinstance(x, list) and len(x) < 100000,
                                message="nodes must be a list and its length less than 100000"),
                     n=dict(validator=lambda x: isinstance(x, int) and 0 < x <= 5,
                            message="n must be an integer between 1 and 5"))
    def get_contexts_for_nodes(self, nodes: List[str], n: int) -> List[str]:
        """
        Extracts contexts for the given nodes up to n-order neighbors.

        Args:
            nodes: List of node names to extract contexts from.
            n: The neighbor depth (order) to traverse for subgraph extraction.

        Returns:
            contexts: List of contexts.
        """
        if isinstance(self.graph, OpenGaussGraph):
            triples = self.graph.subgraph(nodes, n)
        else:
            self._build_neighbor_subgraph(nodes, n)
            triples = self._extract_edges_with_attributes()
        if not self.use_text:
            # return [f"{u} {r} {v}" for u, r, v in triples]
            return triples
        text_nodes = []
        seen = set()
        for _, r, v in triples:
            if r == 'text_conclude' and v not in seen:
                seen.add(v)
                text_nodes.append(v)

        if not text_nodes:
            return []

        return text_nodes

    def reset_subgraph(self) -> None:
        """
        Resets the current subgraph.
        """
        del self.subgraph
        self.subgraph = None

    @validate_params(questions=dict(validator=lambda x: isinstance(x, list) and len(x) < 10000,
                                    message="questions must be a list and its length less than 10000"))
    def generate(self, questions: List[str], max_triples: int = 150, retrieve_only: bool = True) -> List[str]:
        """
        Generates answers for a list of questions using graph-based retrieval and LLM.

        Args:
            questions: List of question strings.
            max_triples: Maximum number of triples to include in the prompt.

        Returns:
            List of generated responses.
        """
        logger.info("Generating using graph...")

        # Step 1: Extract entities from all questions
        entities_list = self._extract_entities_batch(questions)

        # Step 2: Retrieve nodes for all unique entities
        entity_to_nodes = self._retrieve_nodes_batch(entities_list)

        # Step 3: Prepare prompts for all questions
        prompts, all_contexts = self._prepare_prompts_batch(questions, entities_list, entity_to_nodes, max_triples)

        # Step 4: Generate answers in parallel
        return all_contexts if retrieve_only else self._generate_answers_batch(prompts)

    @validate_params(questions=dict(validator=lambda x: isinstance(x, list) and len(x) < 10000,
                                    message="questions must be a list and its length less than 10000"))
    def generate_new(self, questions: List[str], max_triples: int = 150):
        """
        Generates answers for a list of questions using graph-based retrieval and LLM.

        Args:
            questions: List of question strings.
            max_triples: Maximum number of triples to include in the prompt.

        Returns:
            List of generated responses.
        """
        logger.info("Generating using graph...")

        # Step 1: Extract entities from all questions
        entities_list = self._extract_entities_batch(questions)

        # Step 2: Retrieve nodes for all unique entities
        entity_to_nodes = self._retrieve_nodes_batch(entities_list)

        retrieved_nodes = self._gather_nodes_for_question(entities_list[0], entity_to_nodes)

        triples = self.get_triples_for_nodes(retrieved_nodes, self.subgraph_depth)[:max_triples]
        # Step 3: get all subgraph
        # prompts, all_contexts = self._prepare_prompts_batch(questions, entities_list, entity_to_nodes, max_triples)

        # Step 4: Generate answers in parallel
        return entities_list, entity_to_nodes, triples

    def count_edges_with_attribute(self, graph, node, attr):
        if not graph.has_node(node):
            logger.error(f"error: node:{node} is not included in the graph")
            return 0
        count = 0

        # handel the out edges
        for u, v, attributes in graph.get_node_edges(node):
            if attr in attributes['relation']:
                count += 1

        # handel the out edges
        if graph.is_digraph:
            for u, v, attributes in graph.get_node_in_edges(node):
                # avoid self_loop
                if u == node:
                    continue

                if attr in attributes['relation']:
                    count += 1

        return count

    def get_ppr_initial_weights(self, distance, triple_elements):
        personalization_weights = {}
        for i, (head_node, _, tail_node) in  enumerate(zip(*triple_elements)):
            fact_score = distance[i]
            for node in [head_node, tail_node]:
                count = self.count_edges_with_attribute(self.graph, node, 'text_conclude')
                if count == 0:
                    continue

                fact_score = fact_score / count
                if node in personalization_weights:
                    existing_scores = personalization_weights[node]
                    if isinstance(existing_scores, list):
                        existing_scores.append(fact_score)
                    else:
                        personalization_weights[node] = [existing_scores, fact_score]
                else:
                    personalization_weights[node] = fact_score

        # calculate the average score for every node
        for node in list(personalization_weights.keys()):
            score = personalization_weights[node]
            if isinstance(score, list):
                if score:
                    average_score =sum(score) / len(score)
                    personalization_weights[node] = average_score
                else:
                    personalization_weights[node] = 0

        return personalization_weights

    def get_neighbor(self, current_node, visited, queue, current_distance):
        for neighbor in self.graph.successors(current_node):
            if neighbor not in visited:
                node_type = not self.graph.graph[neighbor].get('type')
                self.subgraph.add_node(neighbor,type=node_type)
                self.subgraph.add_edge(current_node,neighbor, **self.graph.get_edge(current_node, neighbor))
                visited.add(neighbor)
                queue.append((neighbor, current_distance + 1))

        for predecessor in self.graph.predecessors(current_node):
            if predecessor not in visited:
                node_type = not self.graph.graph[neighbor].get('type')
                self.subgraph.add_node(predecessor, type=node_type)
                self.subgraph.add_edge(predecessor, current_node, **self.graph.get_edge(predecessor, current_node))
                visited.add(predecessor)
                queue.append((predecessor, current_distance + 1))

    def find_n_order_neighbor_subgraph(self, node_names, n=2):
        for node in node_names:
            node_type = self.graph.graph[node].get('type')
            self.subgraph.add_node(node, type=node_type)
            # 使用BFS遍历目标节点的n阶邻居
            queue = [(node, 0)] # 初始节点
            visited = set(node)
            while queue:
                current_node, current_distance = queue.pop(0)
                #如果当前节点距离超过n, 跳出循环
                if current_distance >= n:
                    continue
                #遍历当前节点的出边和入边
                self.get_neighbor(current_node, visited, queue, current_distance)

    def run_ppr(self, graph, weights):
        ppr_scores =graph.ppr(weights)

        text_scores_dict = {
            node: ppr_scores[node]
            # for node in self.chunks if node in ppr_scores
            for node in ppr_scores if node in self.chunks
        }
        sorted_chunk = sorted(
            text_scores_dict.items(),
            key=lambda item:item[1],
            reverse=True
        )
        return sorted_chunk

    def get_chunks_by_ppr(self, top_k, triple_elements, distance, n):
        head_nodes, _, tail_nodes = triple_elements
        node_names = list(set(head_nodes + tail_nodes))
        if not node_names:
            # 没有可用三元组时无需构建空子图、写 ppr_subgraph.json 或执行 PPR。
            return [], []

        self._build_neighbor_subgraph(node_names, n)
        node_weights = self.get_ppr_initial_weights(distance, triple_elements)
        subgraph_file ="./ppr_subgraph.json"
        logger.warning(f"save subgraph to file: {subgraph_file}")
        self.subgraph.save(subgraph_file)
        sorted_chunks = self.run_ppr(self.subgraph, node_weights)
        logger.warning("print ranked chunks")
        for item in sorted_chunks:
            logger.warning(f"--node: {item[0]}, --score: {item[1]}")
        top_k_chunks = [item[0] for item in sorted_chunks[:top_k]]
        file_id = [self.graph.get_node_attributes(item, 'file_id') for item in top_k_chunks]
        return top_k_chunks, file_id

    # 标量检索+向量检索后直接PPR， 标量未做归一化
    def generate_retrieval(self, question: str, top_k = 10):
        # PPR
        semantic_triple_elements, semantic_distance = self.query_to_triples_by_semantic(question, top_k =top_k)
        bm25_triple_elements, bm25_distance = self.query_to_triples_by_bm25(question, top_k=top_k)

        top_k_triple_elements = [
            semantic_triple_elements[0] + bm25_triple_elements[0],
            semantic_triple_elements[1] + bm25_triple_elements[1],
            semantic_triple_elements[2] + bm25_triple_elements[2],
        ]

        distance = semantic_distance + bm25_distance

        head_nodes, relations, tail_nodes = semantic_triple_elements
        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, semantic_distance):
            logger.info(f"semantic_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        head_nodes, relations, tail_nodes=bm25_triple_elements

        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, bm25_distance):
            logger.info(f"bm25_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        retrieved_chunks, filed_ids = self.get_chunks_by_ppr(top_k, top_k_triple_elements, distance, self.subgraph_depth)
        return retrieved_chunks, filed_ids, top_k_triple_elements

    # 标量检索后不走PPR，向量检索后直接PPR，再融合
    def generate_retrieval_bm25_pass_ppr(self, question: str, top_k = 10):
        semantic_triple_elements, semantic_distance = self.query_to_triples_by_semantic(question, top_k=top_k)
        bm25_triple_elements, bm25_distance = self.query_to_triples_by_bm25(question, top_k=top_k)

        head_nodes, relations, tail_nodes = semantic_triple_elements
        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, semantic_distance):
            logger.info(
                f"semantic_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        head_nodes, relations, tail_nodes = bm25_triple_elements

        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, bm25_distance):
            logger.info(
                f"bm25_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        semantic_retrieved_chunks, semantic_filed_ids_ = self.get_chunks_by_ppr(top_k, semantic_triple_elements, semantic_distance,
                                                             self.subgraph_depth)

        # 获取bm25入图点对应的子图
        head_nodes, _, tail_nodes = bm25_triple_elements
        node_names = list(set(head_nodes + tail_nodes))
        bm25_retrieved_chunks, bm25_filed_ids = self.get_subgraph_chunks(node_names)

        top_k_triple_elements = [
            semantic_triple_elements[0] + bm25_triple_elements[0],
            semantic_triple_elements[1] + bm25_triple_elements[1],
            semantic_triple_elements[2] + bm25_triple_elements[2],
        ]

        return list(set(semantic_retrieved_chunks + bm25_retrieved_chunks)), semantic_filed_ids_ + bm25_filed_ids, top_k_triple_elements


    # 标量检归一化后和向量检索走PPR
    def generate_retrieval_normalize_ppr(self, question: str, top_k = 10, use_semantic_triples: bool = True):

        if use_semantic_triples:
            semantic_triple_elements, semantic_distance = self.query_to_triples_by_semantic(question, top_k=top_k)
        else:
            semantic_triple_elements, semantic_distance = [[], [], []], []
        bm25_triple_elements, bm25_distance = self.query_to_triples_by_bm25(question, top_k=top_k)

        head_nodes, relations, tail_nodes = semantic_triple_elements
        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, semantic_distance):
            logger.info(
                f"semantic_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        head_nodes, relations, tail_nodes = bm25_triple_elements
        midpoint, steepness = self.get_bm25_params(question)
        bm25_distance_normalized = [self.normalize_bm25(score, midpoint, steepness) for score in bm25_distance]

        logger.info(f"bm25_distance: {bm25_distance}")
        logger.info(f"bm25_distance_normalized: {bm25_distance_normalized}")

        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, bm25_distance_normalized):
            logger.info(
                f"bm25_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        top_k_triple_elements = [
            semantic_triple_elements[0] + bm25_triple_elements[0],
            semantic_triple_elements[1] + bm25_triple_elements[1],
            semantic_triple_elements[2] + bm25_triple_elements[2],
        ]
        distance = semantic_distance + bm25_distance_normalized

        retrieved_chunks, filed_ids_ = self.get_chunks_by_ppr(top_k, top_k_triple_elements, distance,
                                                             self.subgraph_depth)

        return retrieved_chunks, filed_ids_, top_k_triple_elements

    def get_subgraph_chunks(self, node_names):
        if not node_names:
            return [], []
        triples = self.get_triples_for_nodes(node_names, self.subgraph_depth)

        retrieved_chunks = []
        for triple in triples:
            u, r, v = triple

            u_attributes = self.graph.get_node_attributes(u)
            v_attributes = self.graph.get_node_attributes(v)
            if "raw_text" in u_attributes.get("type", []):
                retrieved_chunks.append(u)
            else:
                for _u, _v, _attributes in self.graph.get_node_edges(u):
                    if 'text_conclude' in _attributes['relation']:
                        retrieved_chunks.append(_v)

            if "raw_text" in v_attributes.get("type", []):
                retrieved_chunks.append(v)
            else:
                for _u, _v, _attributes in self.graph.get_node_edges(v):
                    if 'text_conclude' in _attributes['relation']:
                        retrieved_chunks.append(_v)
        unique_retrieved_chunks = list(set(retrieved_chunks))
        filed_ids = [0] * len(unique_retrieved_chunks)
        return unique_retrieved_chunks, filed_ids

    # 标量检索+向量检索返回子图节点对应的chunk, 不进行PPR
    def generate_retrieval_no_ppr(self, question: str, top_k = 10):
        semantic_triple_elements, semantic_distance = self.query_to_triples_by_semantic(question, top_k=top_k)
        bm25_triple_elements, bm25_distance = self.query_to_triples_by_bm25(question, top_k=top_k)

        head_nodes, relations, tail_nodes = semantic_triple_elements
        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, semantic_distance):
            logger.info(
                f"semantic_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        head_nodes, relations, tail_nodes = bm25_triple_elements

        for head, relation, tail, score in zip(head_nodes, relations, tail_nodes, bm25_distance):
            logger.info(
                f"bm25_triple_element ---head: {head}, --relation: {relation}, --tail: {tail}, --distance: {score}")

        top_k_triple_elements = [
            semantic_triple_elements[0] + bm25_triple_elements[0],
            semantic_triple_elements[1] + bm25_triple_elements[1],
            semantic_triple_elements[2] + bm25_triple_elements[2],
        ]

        head_nodes, _, tail_nodes = top_k_triple_elements

        node_names = list(set(head_nodes + tail_nodes))
        retrieved_chunks, filed_ids = self.get_subgraph_chunks(node_names)
        return retrieved_chunks, filed_ids, top_k_triple_elements

    def _extract_entities_batch(self, questions: List[str]) -> List[List[str]]:
        """Extract entities from all questions in parallel."""
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return list(tqdm(
                executor.map(self._extract_entities_from_question, questions),
                total=len(questions),
                desc="Extracting entities"
            ))

    def _retrieve_nodes_batch(self, entities_list: List[List[str]]) -> dict:
        """Retrieve nodes for all unique entities."""
        all_entities = set(entity for entities in entities_list for entity in entities)
        
        def retrieve_entity(entity):
            return entity, self.retrieve(entity, top_k=self.retrieval_top_k)
        
        return dict(tqdm(
            map(retrieve_entity, all_entities),
            total=len(all_entities),
            desc="Retrieving nodes"
        ))

    def _prepare_prompts_batch(
        self, 
        questions: List[str], 
        entities_list: List[List[str]], 
        entity_to_nodes: dict, 
        max_triples: int
    ) -> Tuple[List[str], List[List[str]]]:
        """Prepare prompts for all questions."""
        prompts = []
        all_contexts = []
        
        for question, entities in tqdm(
            zip(questions, entities_list), 
            total=len(questions), 
            desc="Preparing prompts"
        ):
            # Gather and deduplicate nodes for current question
            retrieved_nodes = self._gather_nodes_for_question(entities, entity_to_nodes)
            
            # Get and rerank contexts
            contexts = self._get_and_rerank_contexts(retrieved_nodes, question, max_triples)
            all_contexts.append(contexts)
            
            # Create prompt
            prompt = TEXT_RAG_TEMPLATE.format(context=contexts, question=question)
            prompts.append(prompt)
        
        return prompts, all_contexts

    def _get_and_rerank_contexts(
        self, 
        retrieved_nodes: List[str], 
        question: str, 
        max_triples: int
    ) -> List[str]:
        """Get graph contexts and rerank them."""
        logger.debug(f"Retrieved nodes count: {len(retrieved_nodes)}")
        
        # Get graph contexts with timing
        start_time = time.time()
        triples = self.get_triples_for_nodes(retrieved_nodes, self.subgraph_depth)[:max_triples]
        contexts = self.construct_context_from_triples(triples)

        context_time = (time.time() - start_time) * 1000

        if context_time > 100:  # Only log timing if it's slow(>100ms)
            logger.debug(f"Context retrieval: {context_time:.4f}ms for {len(contexts)} contexts")

        # Rerank contexts
        return self._rerank(contexts, question) if contexts else []

    def _generate_answers_batch(self, prompts: List[str]) -> List[str]:
        """Generate answers for all prompts in parallel."""
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return list(tqdm(
                executor.map(self._call_llm_with_retry, prompts),
                total=len(prompts),
                desc="Generating answers (parallel)"
            ))

    def _call_llm_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """Call LLM with retry logic."""
        for attempt in range(1, max_retries + 1):
            response = self.llm.chat(prompt, llm_config=self.llm_config)
            if response.strip():
                return response
            logger.warning(f"Failed to get response, retry {attempt}")
        
        logger.warning(f'No response from LLM after {max_retries} attempts.')
        return ""

    def _initialize_databases(self) -> None:
        self._build_node_database()
        if self.vector_store_concept is not None:
            self._build_concept_database()
        logger.info("Databases initialized.")

    def _embed_to_vector_db(self, texts: List[str], vector_store_wrapper: VectorStoreWrapper):
        vector_store_wrapper.clear()
        total = len(texts)
        start_time = time.time()
        for start_index in range(0, len(texts), self.batch_size):
            batch_texts = texts[start_index: start_index + self.batch_size]
            # Batch embedding for efficiency
            embeddings = self._safe_embed_func(batch_texts, batch_size=self.batch_size)
            actual_count = len(batch_texts)
            vector_store_wrapper.add(
                np.asarray(embeddings), np.arange(start_index, start_index + actual_count).tolist()
            )
            done = start_index + actual_count
            batch_no = start_index // self.batch_size + 1
            if batch_no == 1 or done == total or batch_no % 10 == 0:
                elapsed = time.time() - start_time
                logger.info(f"Embedded vectors progress: {done}/{total}, elapsed={elapsed:.1f}s")
        vector_store_wrapper.save()

    def _collect_node_names(self) -> None:
        if self.node_names:
            return
        for node, data in self.graph.get_nodes():
            if not str(node).strip():
                continue
            if  "raw_text" in data["type"]:
                self.chunks.add(str(node))
            self.node_names.append(str(node))

    def _collect_triple_names(self) -> None:
        if self.triple_names:
            return
        self.edges = self.graph.get_edges()
        for u, v, data in self.edges:
            relation = data.get("relation")
            if not relation or relation == "text_conclude":
                continue
            if not str(u).strip() or not str(v).strip():
                continue
            triples = str(u) + " " + str(relation) + " " + str(v)
            self.triple_names.append(triples)
            self.head_nodes.append(u)
            self.tail_nodes.append(v)
            self.relations.append(relation)

    def _triple_manifest_signature(self):
        return _manifest_file_signature(self.triples_manifest_path) if self.triples_manifest_path else None

    def _load_triple_manifest(self):
        """Load text -> vector_id mapping.

        Returns None when the manifest exists but cannot be read/parsed, so a
        transient IO or corruption issue never triggers a destructive rebuild.
        Returns {} when the manifest legitimately does not exist yet.
        """
        if not self.triples_manifest_path:
            return {}
        try:
            stat = os.stat(self.triples_manifest_path)
        except FileNotFoundError:
            self._triple_manifest_cache = {}
            self._triple_manifest_cache_signature = None
            return {}
        except OSError as exc:
            logger.warning(
                "failed to stat triple manifest {}: {}; skipping rebuild",
                self.triples_manifest_path, exc,
            )
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature == self._triple_manifest_cache_signature:
            return self._triple_manifest_cache
        try:
            with open(self.triples_manifest_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning(
                "failed to load triple manifest {}: {}; skipping rebuild",
                self.triples_manifest_path, exc,
            )
            return None
        if not isinstance(raw, dict):
            logger.warning(
                "invalid triple manifest {}: expected dict; skipping rebuild",
                self.triples_manifest_path,
            )
            return None
        manifest = {}
        for text, value in raw.items():
            try:
                manifest[str(text)] = int(value)
            except (TypeError, ValueError):
                logger.warning("ignore invalid triple manifest entry: {!r}", text)
        self._triple_manifest_cache = manifest
        self._triple_manifest_cache_signature = signature
        return manifest

    def _save_triple_manifest(self, manifest, index_total=None) -> None:
        if not self.triples_manifest_path:
            return
        with get_triple_manifest_lock(self.triples_manifest_path):
            atomic_write_json(self.triples_manifest_path, manifest)
            self._triple_manifest_cache = dict(manifest)
            self._triple_manifest_cache_signature = self._triple_manifest_signature()
            if index_total is None:
                state_path = triple_index_state_path(self.triples_manifest_path)
                if os.path.exists(state_path):
                    try:
                        os.remove(state_path)
                    except OSError as exc:
                        logger.warning("failed to remove triple index state {}: {}", state_path, exc)
            else:
                write_triple_index_state(
                    self.triples_manifest_path,
                    len(manifest),
                    index_total,
                    self._get_triples_signature(),
                )

    def _get_triples_signature(self) -> str:
        key = (id(self.triple_names), len(self.triple_names))
        if self._triple_names_digest_key != key:
            self._triple_names_digest = compute_triples_signature(self.triple_names)
            self._triple_names_digest_key = key
        return self._triple_names_digest

    def _triple_parts_by_text(self) -> dict:
        return {
            text: (str(head), str(relation), str(tail))
            for text, head, relation, tail in zip(
                self.triple_names, self.head_nodes, self.relations, self.tail_nodes
            )
        }

    def _triple_parts_by_vector_id(self):
        """Return a cached reverse index vector_id -> triple parts."""
        self._collect_triple_names()
        cache_key = (
            self._triple_manifest_signature(),
            self._get_triples_signature(),
            len(self.triple_names),
        )
        if cache_key == self._triple_parts_cache_signature:
            return self._triple_parts_cache
        manifest = self._load_triple_manifest()
        if manifest is None:
            return None
        if not manifest:
            self._triple_parts_cache = {}
            self._triple_parts_cache_signature = cache_key
            return self._triple_parts_cache
        current = self._triple_parts_by_text()
        parts = {
            vector_id: current[text]
            for text, vector_id in manifest.items()
            if text in current
        }
        self._triple_parts_cache = parts
        self._triple_parts_cache_signature = cache_key
        return parts

    def _get_triple_vector_ids(self):
        """读取向量库中的实际 id；底层存储不支持时返回 None。"""
        get_all_ids = getattr(self.triples_vector_store, "get_all_ids", None)
        if not callable(get_all_ids):
            underlying = getattr(self.triples_vector_store, "vector_store", None)
            get_all_ids = getattr(underlying, "get_all_ids", None)
        if not callable(get_all_ids):
            return None
        try:
            return [int(i) for i in get_all_ids()]
        except Exception as exc:
            logger.warning("failed to read triple vector ids: {}", exc)
            return None

    def _triple_index_state_matches(self, signature, manifest_count: int,
                                   index_total: int, triples_signature: str) -> bool:
        if signature is None or not self.triples_manifest_path:
            return False
        state_path = triple_index_state_path(self.triples_manifest_path)
        try:
            with open(state_path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, json.JSONDecodeError, ValueError):
            return False
        if not isinstance(state, dict) or state.get("version") != 1:
            return False
        try:
            return (
                list(state.get("manifest_signature", [])) == list(signature)
                and int(state.get("manifest_count")) == int(manifest_count)
                and int(state.get("index_total")) == int(index_total)
                and state.get("triples_signature") == triples_signature
            )
        except (TypeError, ValueError):
            return False

    def _triple_index_needs_rebuild(self, manifest) -> bool:
        if manifest is None:
            return False
        if not self.triples_manifest_path:
            return self.triples_vector_store.ntotal() != len(self.triple_names)
        current_texts = set(self.triple_names)
        current_manifest = {
            text: vector_id for text, vector_id in manifest.items() if text in current_texts
        }
        if len(current_manifest) != len(self.triple_names):
            return True
        expected_ids = set(current_manifest.values())
        # manifest 里不同三元组不能复用同一个向量 id，否则召回会错位。
        if len(expected_ids) != len(current_manifest):
            return True
        total = self.triples_vector_store.ntotal()
        if total != len(expected_ids):
            return True
        signature = self._triple_manifest_signature()
        triples_signature = self._get_triples_signature()
        if self._triple_index_state_matches(
            signature, len(manifest), total, triples_signature
        ):
            return False
        actual_ids = self._get_triple_vector_ids()
        if actual_ids is not None and (
            len(actual_ids) != len(expected_ids) or set(actual_ids) != expected_ids
        ):
            return True
        write_triple_index_state(
            self.triples_manifest_path,
            len(manifest),
            total,
            triples_signature,
        )
        return False

    def _rebuild_triple_vector_store(self) -> None:
        logger.warning(
            "Triple embedding index is inconsistent with the current graph; rebuilding "
            "(triples={}, index_rows={})",
            len(self.triple_names), self.triples_vector_store.ntotal(),
        )
        with get_triple_manifest_lock(self.triples_manifest_path):
            self._embed_to_vector_db(self.triple_names, self.triples_vector_store)
            self._save_triple_manifest(
                {text: index for index, text in enumerate(self.triple_names)},
                index_total=self.triples_vector_store.ntotal(),
            )
            self._triple_parts_cache = {}
            self._triple_parts_cache_signature = None

    def _build_node_database(self) -> None:
        """
        Builds or updates the node embedding database efficiently.
        """
        self._collect_node_names()
        if self.vector_store.ntotal() != len(self.node_names):
            logger.info("Building node embedding database...")
            self._embed_to_vector_db(self.node_names, self.vector_store)

    def _build_triple_chunk_database(self) -> None:
        """
        Builds or updates the triple full-text database on demand.
        """
        self._collect_triple_names()
        get_ntotal = getattr(self.triples_chunks_store, "get_ntotal", None)
        total = get_ntotal() if callable(get_ntotal) else None
        if total == len(self.triple_names):
            return

        logger.info("Building triple chunk to database: existing={}, current={}",
                    total, len(self.triple_names))
        document_ids = self.triples_chunks_store.get_all_document_id()
        for document_id in document_ids:
            self.triples_chunks_store.delete(document_id)

        if not self.triple_names:
            # 图谱没有可用三元组是合法状态（尚未建图/抽取失败/边被删光）。
            # 这里只清理可能残留的旧三元组，不能对空列表调用 add：
            # Docstore.add 的参数校验要求 documents 非空。
            logger.warning(
                "No usable triples in graph (nodes={}, edges={}), skip triple chunk database",
                self.graph.number_of_nodes(), self.graph.number_of_edges(),
            )
            return

        self.triples_chunks_store.add(
            [MxDocument(
                page_content=str(head_node) + "->&" + str(relation) + "->&" + str(tail_node),
                document_name="triple_name"
            ) for head_node, relation, tail_node in zip(self.head_nodes, self.relations, self.tail_nodes)],
            document_id=0)

    def _build_triple_embedding_database(self, allow_rebuild=True) -> None:
        """
        Builds or updates the triple embedding database on demand.
        """
        manifest_signature = self._triple_manifest_signature()
        if (
            self._triple_database_initialized
            and manifest_signature == self._triple_database_manifest_signature
        ):
            return

        self._build_triple_chunk_database()
        with get_triple_manifest_lock(self.triples_manifest_path):
            if not self.triple_names:
                # 与全文库保持一致：清理陈旧向量后直接返回，避免空索引检索。
                if self.triples_vector_store.ntotal() != 0:
                    logger.info("Clearing stale triple embedding database...")
                    self.triples_vector_store.clear()
                    self.triples_vector_store.save()
                if self.triples_manifest_path:
                    self._save_triple_manifest({}, index_total=0)
                self._triple_database_initialized = True
                self._triple_database_manifest_signature = self._triple_manifest_signature()
                return

            manifest = self._load_triple_manifest()
            if manifest is None:
                logger.warning(
                    "triple manifest is unreadable; skipping index validation/rebuild"
                )
                self._triple_database_initialized = True
                self._triple_database_manifest_signature = manifest_signature
                return
            if self._triple_index_needs_rebuild(manifest):
                if allow_rebuild:
                    self._rebuild_triple_vector_store()
                else:
                    logger.warning(
                        "triple embedding index is inconsistent with manifest; "
                        "skip rebuild during query"
                    )
            self._triple_database_initialized = True
            self._triple_database_manifest_signature = self._triple_manifest_signature()

    def rebuild_triple_vector_index(self) -> None:
        """Explicitly rebuild the triple index and its manifest."""
        self._triple_database_initialized = False
        self._build_triple_embedding_database(allow_rebuild=True)

    def _build_concept_database(self) -> None:
        """
        Builds or updates the concept embedding database.
        """
        # Collects all unique, non-empty concepts from node attributes
        concepts_set = set()
        for _, data in self.graph.get_nodes():
            concept = data.get("concepts")
            if concept:
                if isinstance(concept, (list, set, tuple)):
                    concepts_set.update(map(str, concept))
                else:
                    concepts_set.add(str(concept))
        self.concepts = list(concepts_set)

        if self.vector_store_concept and self.vector_store_concept.ntotal() != len(self.concepts):
            logger.info("Building concept embedding database...")
            embeddings = self._safe_embed_func(self.concepts, batch_size=self.batch_size)
            self.vector_store_concept.clear()
            self.vector_store_concept.add(np.array(embeddings), list(range(len(embeddings))))
            self.vector_store_concept.save()

    def _rerank(self, contexts, query):
        if self.use_text:
            if self.reranker is None:
                return contexts
            else:
                scores = self.reranker.rerank(query, contexts)
                items = self.reranker.rerank_top_k(contexts, scores)
        else:
            items = [item for item, _ in Counter(contexts).most_common(self.reranker_top_k)]
        return items

    def _add_neighbors_to_subgraph(
        self,
        current_node: Any,
        visited: Set[Any],
        queue: List[Tuple[Any, int]],
        current_distance: int
    ) -> None:
        """
        Adds neighbors and predecessors of the current node to the subgraph and queue.

        Args:
            current_node: The node to expand.
            visited: Set of already visited nodes.
            queue: Queue for BFS traversal.
            current_distance: Current BFS depth.
        """
        for neighbor in self.graph.successors(current_node):
            if neighbor not in visited:
                self.subgraph.add_node(neighbor)
                self.subgraph.update_node_attributes_batch([(neighbor, self.graph.get_node_attributes(neighbor))])
                self.subgraph.add_edge(
                    current_node, 
                    neighbor, 
                    **self.graph.get_edge_attributes(current_node, neighbor)
                )
                visited.add(neighbor)
                queue.append((neighbor, current_distance + 1))
        for predecessor in self.graph.predecessors(current_node):
            if predecessor not in visited:
                self.subgraph.add_node(predecessor)
                self.subgraph.update_node_attributes_batch([(predecessor, self.graph.get_node_attributes(predecessor))])
                self.subgraph.add_edge(
                    predecessor,
                    current_node, 
                    **self.graph.get_edge_attributes(predecessor, current_node)
                )
                visited.add(predecessor)
                queue.append((predecessor, current_distance + 1))

    def _build_neighbor_subgraph(self, nodes: List[str], n: int = 2) -> None:
        """
        Builds a subgraph containing up to n-order neighbors for the given nodes.

        Args:
            nodes: List of nodes to start from.
            n: Depth of neighbor traversal.
        """
        self.subgraph = self.graph.subgraph(nodes)
        for node in nodes:
            queue = [(node, 0)]
            visited = {node}
            while queue:
                current_node, current_distance = queue.pop(0)
                if current_distance >= n:
                    continue
                self._add_neighbors_to_subgraph(current_node, visited, queue, current_distance)

    def _extract_edges_with_attributes(self) -> List[Tuple[Any, Any, Any]]:
        """
        Efficiently extracts (source, relation, target) triples from the current subgraph.
        """
        return [
            (u, data.get('relation'), v)
            for u, v, data in self.subgraph.get_edges()
        ]

    def _extract_entities_from_question(self, question: str) -> List[str]:
        """
        Extracts entities from a question using the LLM.

        Args:
            question: The input question string.

        Returns:
            List of extracted entities.
        """
        if self.entity_extract_prompt != "":
            prompt = f"{self.entity_extract_prompt} {question}"
        else:
            prompt = (
                "Extract all named entities from the following question. "
                "Return a comma-separated list of entities only, no explanations or extra text.\n"
                f"Question: {question}"
            )
        message = [{"role": "system", "content": "You are a helpful AI assistant."}]
        entity_response = self._call_llm_with_retry(prompt)
        entities = [e.strip() for e in re.split('[,，]', entity_response) if len(e.strip()) > 0]
        return entities
