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
from mx_rag.llm import Text2TextLLM
from mx_rag.utils.common import Lang, validate_params, MAX_PROMPT_LENGTH


def _parse_and_repair_json(
        llm: Text2TextLLM,
        text: str,
        answer_start_token: str = "",
        repair_function: Optional[Callable[[str], str]] = None,
        remove_space: bool = False,
        handle_single_quote: bool = False,
        llm_repair_prompt_template: str = JSON_REPAIR_PROMPT,
) -> List[dict]:
    """
    Efficiently parse and repair a JSON-like string, escalating from local fixes to LLM repair.
    """
    json_text = extract_json_like_substring(text, answer_start_token).strip()
    normalized_json_text = normalize_json_string(
        json_text, remove_space, handle_single_quote
    )
    repaired_json_text = repair_json(normalized_json_text, ensure_ascii=False)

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
    if result:
        return result

    if repair_function:
        result = attempt_repair_and_parse(repair_function, json_text)
        if result:
            return result

        result = attempt_repair_and_parse(repair_function, repaired_json_text)
        if result:
            return result

    # Try LLM repair
    result = attempt_repair_and_parse(
        lambda s: llm.chat(llm_repair_prompt_template.format(q=s)), json_text
    )
    if result:
        return result

    logger.warning("All repair attempts failed.")
    return []


def generate_relations_cn(
        llm: Text2TextLLM,
        pad_token: str,
        texts: List[str],
        repair_function: Callable[[str], str],
) -> List[List[dict]]:
    """
    Generalized function to generate a list of relations from the model output (Chinese).
    """
    processed_texts = [text.replace(pad_token, "") for text in texts]
    relations = []
    for text in processed_texts:
        relations.append(_parse_and_repair_json(llm, text, "", repair_function, True, True))
    return relations


def generate_relations_en(llm: Text2TextLLM, texts: List[str]) -> List[List[dict]]:
    """
    Generates a list of entity relation dictionaries from the model output (English).
    """
    return [_parse_and_repair_json(llm, text, "", repair_json) for text in texts]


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
    ):
        self.llm = llm
        self._llm_pool = list(llm) if isinstance(llm, list) else [llm]
        self._llm_cycle = itertools.cycle(self._llm_pool)
        self._llm_lock = threading.Lock()
        self.pad_token = pad_token
        self.language = language
        self.max_workers = max_workers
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

    def _call_llm_with_retry(
            self, prompt: str, max_retries: int = 3, llm: Optional[Text2TextLLM] = None
    ) -> str:
        """Call LLM with retry logic. If `llm` is not specified, pick one from the pool in round-robin order."""
        target_llm = llm if llm is not None else self._get_next_llm()
        for attempt in range(1, max_retries + 1):
            response = target_llm.chat(prompt)
            if response != "":
                return response
            logger.warning(f"Failed to get response, retry {attempt}")

        logger.warning(f'No response from LLM after {max_retries} attempts.')
        return ""

    def extract_and_repair_info(self, llm: Text2TextLLM, prompt: str, key: str):
        llm_response = self._call_llm_with_retry(prompt, llm=llm)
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
            llm_response, relations = self.extract_and_repair_info(llm, prompt, key)
            if llm_response != "" and len(relations) == 1:
                return llm_response, relations[0]
            logger.warning(f"Failed to extract and modify info, retry {attempt}")

        logger.warning(f'extract and modify info failed after {max_retries} attempts.')
        return None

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
    ) -> Tuple[List[dict], List[Document]]:
        keys = list(self.user_prompts.keys())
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
                result = future.result()
                if result is None:
                    outputs[key][i] = ("", [])
                    failed_indices.add(i)
                else:
                    outputs[key][i] = result
                completed_counts[i] += 1
                if (on_document_complete is not None
                        and completed_counts[i] == len(keys) and i not in failed_indices):
                    on_document_complete(make_result(i, docs[i]))

        results = []
        failed_docs = []
        for i, doc in enumerate(docs):
            if i in failed_indices:
                failed_docs.append(doc)
                continue
            result = make_result(i, doc)
            results.append(result)

        return results, failed_docs

    def _process_relations(
            self, outputs: List[str], repair_function: Callable, llm: Optional[Text2TextLLM] = None
    ) -> List[List[dict]]:
        target_llm = llm if llm is not None else self.llm
        if self.language == Lang.CH:
            return generate_relations_cn(
                target_llm, self.pad_token, outputs, repair_function
            )
        return generate_relations_en(target_llm, outputs)