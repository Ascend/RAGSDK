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

import itertools
import json
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, List, Optional, Tuple, Union

from json_repair import repair_json
from langchain_core.documents import Document
from loguru import logger
from tqdm import tqdm

from mx_rag.graphrag.prompts.extract_graph import TRIPLE_INSTRUCTIONS_CN, TRIPLE_INSTRUCTIONS_EN
from mx_rag.graphrag.prompts.repair_json import JSON_REPAIR_PROMPT
from mx_rag.graphrag.utils.json_util import (
    extract_json_like_substring,
    fix_entity_event_json_string,
    fix_entity_relation_json_string,
    fix_event_relation_json_string,
    normalize_json_string,
)
from mx_rag.llm import LLMResponseTruncatedError, Text2TextLLM
from mx_rag.generic_table_extraction import extract_generic_table
from mx_rag.joint_extraction_structured import (
    build_prompt as build_structured_joint_prompt,
    json_schema as structured_joint_json_schema,
    parse_response as parse_structured_joint_response,
)
from mx_rag.utils.common import Lang, validate_params, MAX_PROMPT_LENGTH


def _parse_and_repair_json(
        llm: Text2TextLLM,
        text: str,
        answer_start_token: str = "",
        repair_function: Optional[Callable[[str], str]] = None,
        remove_space: bool = False,
        handle_single_quote: bool = False,
        llm_repair_prompt_template: str = JSON_REPAIR_PROMPT,
        on_llm_repair: Optional[Callable[[float], None]] = None,
) -> List[dict]:
    """
    Efficiently parse and repair a JSON-like string, escalating from local fixes to LLM repair.
    """
    json_text = extract_json_like_substring(text, answer_start_token).strip()
    normalized_json_text = normalize_json_string(
        json_text, remove_space, handle_single_quote
    )

    def try_parse(s: str) -> Optional[List[dict]]:
        try:
            return json.loads(s)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")
            return None
        except TypeError as e:
            logger.warning(f"Type error during parsing: {e}")
            return None
        except ValueError as e:
            logger.warning(f"Value error during parsing: {e}")
            return None
        except Exception:
            return None

    def attempt_repair_and_parse(
            repair_strategy: Callable[[str], str], text
    ) -> Optional[List[dict]]:
        try:
            repaired = repair_strategy(text)
            return try_parse(repaired)
        except TypeError as e:
            logger.warning(f"Type error during repair: {e}")
            return None
        except ValueError as e:
            logger.warning(f"Value error during repair: {e}")
            return None
        except Exception:
            return None

    # Try direct parse
    result = try_parse(json_text)
    if result or result == []:
        return result

    if repair_function:
        result = attempt_repair_and_parse(repair_function, json_text)
        if result or result == []:
            return result

        repaired_json_text = repair_json(normalized_json_text, ensure_ascii=False)
        result = attempt_repair_and_parse(repair_function, repaired_json_text)
        if result or result == []:
            return result

    # Try LLM repair only after local parsing and repair have failed.
    def call_llm_repair(s: str) -> str:
        started = time.perf_counter()
        try:
            return llm.chat(llm_repair_prompt_template.format(q=s))
        finally:
            if on_llm_repair is not None:
                on_llm_repair(time.perf_counter() - started)

    result = attempt_repair_and_parse(
        call_llm_repair, json_text
    )
    if result or result == []:
        return result

    logger.warning("All repair attempts failed.")
    return []


def generate_relations_cn(
        llm: Text2TextLLM,
        pad_token: str,
        texts: List[str],
        repair_function: Callable[[str], str],
        on_llm_repair: Optional[Callable[[float], None]] = None,
) -> List[List[dict]]:
    """
    Generalized function to generate a list of relations from the model output (Chinese).
    """
    processed_texts = [text.replace(pad_token, "") for text in texts]
    relations = []
    for text in processed_texts:
        relations.append(_parse_and_repair_json(
            llm, text, "", repair_function, True, True, on_llm_repair=on_llm_repair))
    return relations


def generate_relations_en(
        llm: Text2TextLLM, texts: List[str],
        on_llm_repair: Optional[Callable[[float], None]] = None,
) -> List[List[dict]]:
    """
    Generates a list of entity relation dictionaries from the model output (English).
    """
    return [_parse_and_repair_json(
        llm, text, "", repair_json, on_llm_repair=on_llm_repair) for text in texts]


def _check_triple_instructions(triple_instructions: Optional[dict] = None) -> bool:
    """
    Check if the triple instructions are valid.
    """
    if triple_instructions is None:
        return True
    return isinstance(triple_instructions, dict) and all(
        isinstance(triple_instructions.get(k), str)
        and 1 <= len(triple_instructions.get(k)) <= MAX_PROMPT_LENGTH
        for k in ["entity_relation", "event_entity", "event_relation"]
    )


class LLMRelationExtractor:
    """
    LLMRelationExtractor is a class designed to extract relations and entities from text using a language model (LLM).
    It supports multiple configurations for different extraction tasks and languages.
    Attributes:
        llm (Text2TextLLM): The language model used for text-to-text generation.
        pad_token (str): The token used for padding in the LLM.
        language (Lang): The language setting, defaulting to Chinese (Lang.CH).
        triple_instructions (dict): Instructions for extracting triples based on the language.
        user_prompts (dict): User prompts for different extraction tasks
        (entity_relation, event_entity, event_relation).
    """

    @validate_params(
        max_workers=dict(
            validator=lambda x: x is None or (isinstance(x, int) and 0 < x <= 512),
            message="param must be none or an integer in [1, 512]",
        )
    )
    @validate_params(
        triple_instructions=dict(
            validator=lambda x: _check_triple_instructions(x),
            message=f"Must be None or a dict with keys: 'entity_relation', 'event_entity', 'event_relation' "
                    f"and each value must be a string with length in [1, {MAX_PROMPT_LENGTH}]",
        )
    )
    def __init__(
            self,
            llm: Union[Text2TextLLM, List[Text2TextLLM]],
            pad_token: str,
            language: Lang = Lang.CH,
            max_workers=None,
            triple_instructions: Optional[dict] = None,
            joint_extraction: bool = False,
            table_extraction: bool = False,
    ):
        self.llm = llm
        self._llm_pool = list(llm) if isinstance(llm, list) else [llm]
        self._llm_cycle = itertools.cycle(self._llm_pool)
        self._llm_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self.metrics = {
            "chunk_count": 0,
            "extraction_task_count": 0,
            "primary_llm_requests": 0,
            "primary_llm_empty_responses": 0,
            "primary_llm_truncated_responses": 0,
            "primary_llm_retry_requests": 0,
            "outer_retry_attempts": 0,
            "llm_request_seconds_sum": 0.0,
            "repair_llm_requests": 0,
            "repair_llm_seconds_sum": 0.0,
            "failed_chunk_count": 0,
            "extraction_seconds": 0.0,
            "joint_success_count": 0,
            "joint_fallback_count": 0,
            "joint_skipped_count": 0,
            "joint_rejection_reasons": {},
            "joint_dropped_items": {},
            "table_chunk_count": 0,
            "table_relation_count": 0,
            "table_fallback_chunk_count": 0,
        }
        self.pad_token = pad_token
        self.language = language
        self.max_workers = max_workers
        self.joint_extraction = joint_extraction
        self.table_extraction = table_extraction
        self._joint_disabled = False
        self._joint_completed_count = 0
        self._joint_failure_count = 0
        triple_instructions = triple_instructions or (
            TRIPLE_INSTRUCTIONS_CN if language == Lang.CH else TRIPLE_INSTRUCTIONS_EN
        )
        self.user_prompts = {
            "entity_relation": triple_instructions.get("entity_relation"),
            "event_entity": triple_instructions.get("event_entity"),
            "event_relation": triple_instructions.get("event_relation"),
        }

    def _get_next_llm(self) -> Text2TextLLM:
        """Get the next LLM in round-robin order for load balancing across multiple LLM servers."""
        with self._llm_lock:
            return next(self._llm_cycle)

    def _record_llm_repair(self, elapsed: float) -> None:
        with self._metrics_lock:
            self.metrics["repair_llm_requests"] += 1
            self.metrics["repair_llm_seconds_sum"] += elapsed

    def _call_llm_with_retry(
            self, prompt: str, max_retries: int = 3, llm: Optional[Text2TextLLM] = None,
            response_format: Optional[dict] = None,
    ) -> Optional[str]:
        """Call LLM with retry logic. If `llm` is not specified, pick one from the pool in round-robin order.

        Return None for non-retryable truncation, and an empty string for other failed requests.
        """
        target_llm = llm if llm is not None else self._get_next_llm()
        for attempt in range(1, max_retries + 1):
            request_started = time.perf_counter()
            truncated = False
            try:
                if response_format is None:
                    response = target_llm.chat(prompt, raise_on_truncation=True)
                else:
                    response = target_llm.chat(prompt, response_format=response_format,
                                               raise_on_truncation=True)
            except LLMResponseTruncatedError as exc:
                # 同一 max_tokens 配置下重试不会改变结果，向调用方返回明确的终止状态
                logger.warning("LLM response truncated: {}", exc)
                response = ""
                truncated = True
            except Exception as exc:
                logger.warning("LLM request failed: {}: {}", type(exc).__name__, exc)
                response = ""
            finally:
                elapsed = time.perf_counter() - request_started
                with self._metrics_lock:
                    self.metrics["primary_llm_requests"] += 1
                    self.metrics["llm_request_seconds_sum"] += elapsed
                    if attempt > 1:
                        self.metrics["primary_llm_retry_requests"] += 1
            if truncated:
                with self._metrics_lock:
                    self.metrics["primary_llm_truncated_responses"] += 1
                return None
            if response != "":
                return response
            with self._metrics_lock:
                self.metrics["primary_llm_empty_responses"] += 1
            logger.warning(f"Failed to get response, retry {attempt}")

        logger.warning(f'No response from LLM after {max_retries} attempts.')
        return ""

    def extract_and_repair_info(self, llm: Text2TextLLM, prompt: str, key: str):
        llm_response = self._call_llm_with_retry(prompt, llm=llm)
        if llm_response is None:
            return None, []
        if llm_response == "":
            return llm_response, []

        repair_functions = {"entity_relation": fix_entity_relation_json_string,
                           "event_entity": fix_entity_event_json_string,
                           "event_relation": fix_event_relation_json_string}

        relations = self._process_relations([llm_response], repair_functions[key], llm=llm)
        return llm_response, relations

    def extract_info_retry(self, prompt: str, key: str):
        max_retries = 3
        llm = self._get_next_llm()
        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                with self._metrics_lock:
                    self.metrics["outer_retry_attempts"] += 1
            llm_response, relations = self.extract_and_repair_info(llm, prompt, key)
            if llm_response is None:
                logger.warning("LLM response truncated, skip outer extraction retries")
                return None, []
            if llm_response != "" and len(relations) == 1:
                return llm_response, relations[0]
            logger.warning(f"Failed to extract and modify info, retry {attempt}")

        logger.warning(f'extract and modify info failed after {max_retries} attempts.')
        return None, []

    def _joint_prompt(self, text: str) -> str:
        return build_structured_joint_prompt(text, chinese=self.language == Lang.CH)

    def _parse_joint_response_with_reason(self, response: str) -> Tuple[Optional[dict], str]:
        data, reason, dropped = parse_structured_joint_response(
            response, chinese=self.language == Lang.CH,
        )
        if any(dropped.values()):
            with self._metrics_lock:
                totals = self.metrics["joint_dropped_items"]
                for category, counts in dropped.items():
                    for cause, count in counts.items():
                        category_totals = totals.setdefault(category, {})
                        category_totals[cause] = category_totals.get(cause, 0) + count
            logger.warning("Joint extraction filtered items: reason={} dropped={}", reason, dropped)
        return data, reason

    def _joint_response_format(self) -> dict:
        schema = structured_joint_json_schema(chinese=self.language == Lang.CH)
        return {"type": "json_schema", "json_schema": {
            "name": "joint_graph", "strict": True, "schema": schema,
        }}

    def _extract_legacy_document(self, doc: Document) -> Optional[dict]:
        outputs = {}
        for key in self.user_prompts:
            llm_response, relations = self.extract_info_retry(
                self.user_prompts[key] + doc.page_content, key,
            )
            if llm_response is None:
                return None
            outputs[key] = (llm_response, relations)
        return {
            "raw_text": doc.page_content, "file_id": doc.metadata["source"],
            "entity_relations": outputs["entity_relation"][1],
            "event_entity_relations": outputs["event_entity"][1],
            "event_relations": outputs["event_relation"][1],
            "llm_output_entity_entity": outputs["entity_relation"][0],
            "llm_output_event_entity": outputs["event_entity"][0],
            "llm_output_event_event": outputs["event_relation"][0],
        }

    def _extract_joint_document(self, doc: Document) -> Optional[dict]:
        with self._metrics_lock:
            if self._joint_disabled:
                self.metrics["joint_skipped_count"] += 1
                use_legacy = True
            else:
                use_legacy = False
        if use_legacy:
            return self._extract_legacy_document(doc)

        response = self._call_llm_with_retry(
            self._joint_prompt(doc.page_content),
            max_retries=1,
            response_format=self._joint_response_format(),
        )
        if response is None:
            # 截断不能通过换 Prompt 或重试恢复，不再降级到 legacy 产生更多无效调用。
            with self._metrics_lock:
                self._joint_completed_count += 1
                self._joint_failure_count += 1
            return None
        data, reason = self._parse_joint_response_with_reason(response)
        with self._metrics_lock:
            self._joint_completed_count += 1
            if data is None:
                self._joint_failure_count += 1
                self.metrics["joint_fallback_count"] += 1
                reasons = self.metrics["joint_rejection_reasons"]
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                self.metrics["joint_success_count"] += 1
            if (not self._joint_disabled and self._joint_completed_count >= 5
                    and self._joint_failure_count / self._joint_completed_count >= 0.8):
                self._joint_disabled = True
                logger.warning("Joint extraction circuit breaker opened: failures={}/{}; "
                               "remaining chunks use legacy extraction",
                               self._joint_failure_count, self._joint_completed_count)
        if data is None:
            logger.warning("Joint extraction rejected: reason={} response_chars={}; "
                           "falling back to legacy for one chunk", reason, len(response or ""))
            return self._extract_legacy_document(doc)
        return {
            "raw_text": doc.page_content, "file_id": doc.metadata["source"],
            "entity_relations": data["entity_relations"],
            "event_entity_relations": data["event_entity_relations"],
            "event_relations": data["event_relations"],
            "llm_output_entity_entity": response,
            "llm_output_event_entity": response,
            "llm_output_event_event": response,
            "extraction_method": "joint_structured",
        }

    def _query_joint(self, docs: List[Document], on_document_complete=None, on_document_settled=None):
        started = time.perf_counter()
        self.metrics["chunk_count"] = len(docs)
        self.metrics["extraction_task_count"] = len(docs)
        results_by_index = [None] * len(docs)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._extract_joint_document, doc): i
                       for i, doc in enumerate(docs)}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                i = futures[future]
                result = future.result()
                results_by_index[i] = result
                if result is not None and on_document_complete is not None:
                    on_document_complete(result)
                if on_document_settled is not None:
                    on_document_settled()
        failed_docs = [doc for i, doc in enumerate(docs) if results_by_index[i] is None]
        # A rejected joint attempt still schedules the three legacy categories;
        # chunks skipped by the circuit breaker schedule only those categories.
        self.metrics["extraction_task_count"] = (
            self._joint_completed_count
            + 3 * (self.metrics["joint_fallback_count"] + self.metrics["joint_skipped_count"])
        )
        self.metrics["failed_chunk_count"] = len(failed_docs)
        self.metrics["extraction_seconds"] = round(time.perf_counter() - started, 3)
        self.metrics["llm_request_seconds_sum"] = round(self.metrics["llm_request_seconds_sum"], 3)
        self.metrics["repair_llm_seconds_sum"] = round(self.metrics["repair_llm_seconds_sum"], 3)
        logger.info("[PERF] relation_extraction metrics={}", self.metrics)
        return [result for result in results_by_index if result is not None], failed_docs

    def _query_generic_table(self, docs: List[Document], on_document_complete=None, on_document_settled=None):
        """Use deterministic table facts; leave uncertain chunks on the selected LLM path."""
        started = time.perf_counter()
        table_results = []
        table_results_by_index = {}
        llm_docs = []
        for index, doc in enumerate(docs):
            result = extract_generic_table(
                doc.page_content, doc.metadata["source"], doc.metadata,
                chinese=self.language == Lang.CH,
            )
            if result is None:
                llm_docs.append(doc)
                continue
            table_results.append(result)
            table_results_by_index[index] = result
            if on_document_complete is not None:
                on_document_complete(result)
            if on_document_settled is not None:
                on_document_settled()
        self.metrics["table_chunk_count"] = len(table_results)
        self.metrics["table_relation_count"] = sum(
            len(result["entity_relations"]) for result in table_results
        )
        self.metrics["table_fallback_chunk_count"] = len(llm_docs)
        if llm_docs:
            llm_results, failed_docs = self._query_standard(
                llm_docs, on_document_complete, on_document_settled)
        else:
            llm_results, failed_docs = [], []
        self.metrics["chunk_count"] = len(docs)
        self.metrics["extraction_task_count"] += len(table_results)
        self.metrics["failed_chunk_count"] = len(failed_docs)
        self.metrics["extraction_seconds"] = round(time.perf_counter() - started, 3)
        logger.info("[PERF] relation_extraction generic_table metrics={}", self.metrics)
        # The standard extractor omits failed documents. Match successful
        # records back by source and text so table/prose order stays stable.
        llm_results_by_key = defaultdict(deque)
        for result in llm_results:
            llm_results_by_key[(result["file_id"], result["raw_text"])].append(result)
        ordered_results = []
        for index, doc in enumerate(docs):
            if index in table_results_by_index:
                ordered_results.append(table_results_by_index[index])
            else:
                key = (doc.metadata["source"], doc.page_content)
                if llm_results_by_key[key]:
                    ordered_results.append(llm_results_by_key[key].popleft())
        return ordered_results, failed_docs

    @validate_params(
        docs=dict(
            validator=lambda x: isinstance(x, list)
                                and all(isinstance(it, Document) for it in x)
                                and 0 < len(x) <= 1000000,
            message="param must be a list of Document elements, length range [1, 1000000]",
        )
    )
    def query(
            self, docs: List[Document],
            on_document_complete: Optional[Callable[[dict], None]] = None,
            on_document_settled: Optional[Callable[[], None]] = None,
    ) -> Tuple[List[dict], List[Document]]:
        if self.table_extraction:
            return self._query_generic_table(docs, on_document_complete, on_document_settled)
        return self._query_standard(docs, on_document_complete, on_document_settled)

    def _query_standard(
            self, docs: List[Document],
            on_document_complete: Optional[Callable[[dict], None]] = None,
            on_document_settled: Optional[Callable[[], None]] = None,
    ) -> Tuple[List[dict], List[Document]]:
        if self.joint_extraction:
            return self._query_joint(docs, on_document_complete, on_document_settled)
        extraction_started = time.perf_counter()
        keys = list(self.user_prompts.keys())
        self.metrics["chunk_count"] = len(docs)
        self.metrics["extraction_task_count"] = len(docs) * len(keys)
        texts = [doc.page_content for doc in docs]
        outputs = {key: [None] * len(texts) for key in keys}

        def make_result(i, doc):
            return {
                "raw_text": doc.page_content,
                "file_id": doc.metadata["source"],
                "entity_relations": outputs["entity_relation"][i][1],
                "event_entity_relations": outputs["event_entity"][i][1],
                "event_relations": outputs["event_relation"][i][1],
                "llm_output_entity_entity": outputs["entity_relation"][i][0],
                "llm_output_event_entity": outputs["event_entity"][i][0],
                "llm_output_event_event": outputs["event_relation"][i][0],
            }

        completed_counts = [0] * len(docs)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            for i, text in enumerate(texts):
                for key in keys:
                    future = executor.submit(
                        self.extract_info_retry, f"{self.user_prompts[key]}{text}", key
                    )
                    futures[future] = (i, key)

            failed_indices = set()
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                i, key = futures[future]
                llm_response, relations = future.result()
                if llm_response is None:
                    outputs[key][i] = ("", [])
                    failed_indices.add(i)
                else:
                    outputs[key][i] = (llm_response, relations)
                completed_counts[i] += 1
                if completed_counts[i] == len(keys):
                    if on_document_complete is not None and i not in failed_indices:
                        on_document_complete(make_result(i, docs[i]))
                    if on_document_settled is not None:
                        on_document_settled()

        results = []
        failed_docs = []
        for i, doc in enumerate(docs):
            if i in failed_indices:
                failed_docs.append(doc)
                continue
            result = make_result(i, doc)
            results.append(result)

        self.metrics["failed_chunk_count"] = len(failed_docs)
        self.metrics["extraction_seconds"] = round(time.perf_counter() - extraction_started, 3)
        self.metrics["llm_request_seconds_sum"] = round(self.metrics["llm_request_seconds_sum"], 3)
        self.metrics["repair_llm_seconds_sum"] = round(self.metrics["repair_llm_seconds_sum"], 3)
        logger.info("[PERF] relation_extraction metrics={}", self.metrics)
        return results, failed_docs

    def _process_relations(
            self, outputs: List[str], repair_function: Callable, llm: Optional[Text2TextLLM] = None
    ) -> List[List[dict]]:
        target_llm = llm if llm is not None else self.llm
        if self.language == Lang.CH:
            return generate_relations_cn(
                target_llm, self.pad_token, outputs, repair_function,
                on_llm_repair=self._record_llm_repair,
            )
        return generate_relations_en(
            target_llm, outputs, on_llm_repair=self._record_llm_repair)
