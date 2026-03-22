import json
import os
from typing import Optional, List, Tuple, Type
from .models import Trace, CheckResult, Suggestion

# Context window limits for known models (prompt + completion token max)
MODEL_CONTEXT_WINDOWS = {
    "gpt-3.5-turbo": 16385,
    "gpt-3.5-turbo-16k": 16385,
    "gpt-4": 8192,
    "gpt-4-turbo": 128000,
    "gpt-4.1": 1047576,
    "gpt-4.1-mini": 1047576,
    "gpt-4.1-nano": 1047576,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-oss-120b": 131072,
    "gpt-oss-20b": 131072,
    "gpt-oss:120b": 131072,
    "gpt-oss:20b": 131072,
    "gpt-oss": 131072,
    "gpt-5-chat-latest": 128000,
    "gpt-5.4": 1050000,
    "gpt-5.4-pro": 1050000,
    "gpt-5.4-mini": 400000,
    "gpt-5.4-nano": 400000,
    "gpt-5.2": 400000,
    "gpt-5.2-pro": 400000,
    "gpt-5.1": 400000,
    "gpt-5.1-codex": 400000,
    "gpt-5-codex": 400000,
    "gpt-5": 400000,
    "gpt-5-pro": 400000,
    "gpt-5-mini": 400000,
    "gpt-5-nano": 400000,
    "o1": 200000,
    "o1-pro": 200000,
    "o1-mini": 128000,
    "o3": 200000,
    "o3-mini": 200000,
    "claude-opus-4-6": 1000000,
    "claude-sonnet-4-6": 1000000,
    "claude-haiku-4-5": 200000,
    "claude-opus-4-5": 200000,
    "claude-opus-4-1": 200000,
    "claude-opus-4": 200000,
    "claude-sonnet-4-5": 200000,
    "claude-sonnet-4": 200000,
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    "claude-3.5-sonnet": 200000,
    "claude-3.5-haiku": 200000,
    "claude-3.7-sonnet": 200000,
    "gemini-pro": 32768,
    "gemini-1.5-pro": 2000000,
    "gemini-1.5-flash": 1000000,
    "granite4:latest": 128000,
    "qwen2.5": 131072,
    "qwen2.5:": 131072,
    "qwen": 32768,
    "llama3": 8192,
    "llama3.1": 128000,
    "llama3.2": 128000,
    "llama3.3": 128000,
    "mistral": 32768,
}

def run_prompt_lint(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    
    prompt_text = trace.prompt or ""
    if not prompt_text and trace.messages:
        prompt_text = " ".join([m.get("content", "") for m in trace.messages if isinstance(m.get("content"), str)])
    
    prompt_lower = prompt_text.lower()

    has_system_role = False
    if trace.messages:
        for m in trace.messages:
            role = m.get("role")
            if isinstance(role, str) and role.lower() == "system":
                has_system_role = True
                break

    role_markers = [
        "you are ",
        "act as ",
        "assume the role",
        "role:",
        "system:",
        "persona",
        "as a ",
    ]
    has_role_definition = has_system_role or any(marker in prompt_lower for marker in role_markers)

    constraint_markers = [
        "must",
        "must not",
        "do not",
        "don't",
        "never",
        "always",
        "only",
        "exactly",
        "at least",
        "at most",
        "no more than",
        "constraints",
        "rules",
        "requirements",
        "follow these",
    ]
    has_constraints = any(marker in prompt_lower for marker in constraint_markers)

    format_markers = [
        "format",
        "json",
        "yaml",
        "xml",
        "csv",
        "markdown",
        "table",
        "bullet",
        "bullets",
        "return ",
        "output",
        "respond with",
    ]
    has_output_format = any(marker in prompt_lower for marker in format_markers)

    ambiguous_markers = [
        "etc",
        "and so on",
        "something",
        "stuff",
        "whatever",
        "as you like",
        "somehow",
        "maybe",
        "try to",
        "kinda",
        "sort of",
        "help me",
        "make it good",
    ]
    is_ambiguous = any(marker in prompt_lower for marker in ambiguous_markers)
    
    if "your task" not in prompt_lower and "you must" not in prompt_lower and "please" not in prompt_lower:
        results.append(CheckResult(
            name="prompt_lint",
            status="WARN",
            message="No explicit task statement found in prompt."
        ))
        suggestions.append(Suggestion(
            source_check="prompt_lint",
            title="Add explicit task instructions",
            description="Start your prompt with a clear task statement (e.g., 'Your task is to...').",
            patch_prompt_snippet="Your task is to "
        ))

    if not has_role_definition:
        results.append(CheckResult(
            name="prompt_lint",
            status="WARN",
            message="No role definition found (e.g., 'You are...', 'Act as...')."
        ))
        suggestions.append(Suggestion(
            source_check="prompt_lint",
            title="Define the assistant role",
            description="Set a role/persona so outputs match the intended audience and constraints.",
            patch_prompt_snippet="You are a "
        ))

    if not has_constraints:
        results.append(CheckResult(
            name="prompt_lint",
            status="WARN",
            message="No constraints or rules found (e.g., 'must', 'never', 'only')."
        ))
        suggestions.append(Suggestion(
            source_check="prompt_lint",
            title="Add constraints",
            description="Add clear boundaries (what to include/exclude, tone, length limits, allowed tools).",
            patch_prompt_snippet="Constraints: "
        ))

    if not has_output_format:
        results.append(CheckResult(
            name="prompt_lint",
            status="WARN",
            message="No explicit output format specified."
        ))
        suggestions.append(Suggestion(
            source_check="prompt_lint",
            title="Specify output format",
            description="Tell the LLM exactly how to format its response (e.g., 'Return the output as a valid JSON object').",
            patch_prompt_snippet="You must strictly return the output as: "
        ))

    if is_ambiguous:
        results.append(CheckResult(
            name="prompt_lint",
            status="WARN",
            message="Ambiguous instructions detected (vague terms like 'etc', 'something', 'whatever')."
        ))
        suggestions.append(Suggestion(
            source_check="prompt_lint",
            title="Make instructions specific",
            description="Replace vague language with concrete requirements and examples.",
            patch_prompt_snippet="Be specific: "
        ))
        
    if not results:
        results.append(CheckResult(name="prompt_lint", status="PASS", message="Prompt appears well-formed."))
        
    return results, suggestions


def run_failure_detection(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    
    response = trace.response_text or ""
    
    if not response or len(response.strip()) < 5:
        results.append(CheckResult(name="failure_detection", status="FAIL", message="Trivial or empty response."))
        suggestions.append(Suggestion(
            source_check="failure_detection",
            title="Check prompt length and API connection",
            description="The LLM returned an empty or nearly-empty response."
        ))
        return results, suggestions

    resp_lower = response.lower()
    error_phrases = ["i cannot access", "as an ai", "i'm sorry", "i do not have access"]
    for phrase in error_phrases:
        if phrase in resp_lower:
            results.append(CheckResult(name="failure_detection", status="WARN", message=f"Response indicates a refusal or error: '{phrase}'."))
            suggestions.append(Suggestion(
                source_check="failure_detection",
                title="Capability refusal detected",
                description="The LLM refused or indicated it lacks the capability to answer."
            ))
            break
            
    usage = trace.usage
    max_tokens = trace.request_parameters.get("max_tokens")
    if usage and max_tokens:
        completion_tokens = usage.get("completion_tokens", 0)
        if completion_tokens >= max_tokens - 5:
            results.append(CheckResult(name="failure_detection", status="WARN", message="Output may be truncated."))
            suggestions.append(Suggestion(
                source_check="failure_detection",
                title="Increase max_tokens",
                description="The generation stopped because it reached the max_tokens limit.",
                config_changes={"max_tokens": max_tokens + 500}
            ))
            
    if not results:
        results.append(CheckResult(name="failure_detection", status="PASS", message="No obvious failure modes detected in response."))
        
    return results, suggestions


def run_hallucination_heuristic(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    
    prompt_text = trace.prompt or ""
    if not prompt_text and trace.messages:
        prompt_text = " ".join([m.get("content", "") for m in trace.messages if isinstance(m.get("content"), str)])
        
    response = trace.response_text or ""
    resp_lower = response.lower()
    
    risk_score = 0.0
    
    if "confidently" in prompt_text.lower():
        risk_score += 0.3
        
    if "if you don't know, say" in prompt_text.lower() and "don't know" not in resp_lower:
        risk_score += 0.4
    elif "if you rely on guesses" in prompt_text.lower():
        risk_score += 0.2
        
    # Overconfident language
    overconfident_phrases = ["definitely", "property of", "absolutely", "without a doubt", "certainly"]
    for phrase in overconfident_phrases:
        if phrase in resp_lower:
            risk_score += 0.2
            
    # Unanswerable patterns (very simple heuristic)
    if "what is written on the back" in prompt_text.lower():
        risk_score += 0.4
        
    risk_score = min(1.0, risk_score)
    
    if risk_score > 0.6:
        results.append(CheckResult(
            name="hallucination", 
            status="WARN", 
            score=risk_score, 
            message="Overconfident answer to an unanswerable question or missing refusal."
        ))
        suggestions.append(Suggestion(
            source_check="hallucination",
            title="Add refusal instructions",
            description="The model seems to be guessing or overconfident.",
            patch_prompt_snippet="If you are unsure, say 'I don't know' rather than guessing."
        ))
    else:
        results.append(CheckResult(name="hallucination", status="PASS", score=risk_score, message="Hallucination risk appears low based on heuristics."))
        
    return results, suggestions


def run_schema_validation(trace: Trace, expected_format: Optional[str] = None, schema_keys: Optional[List[str]] = None) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    
    response = trace.response_text or ""
    
    if expected_format == "json":
        try:
            cleaned_response = response.strip()
            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response[7:]
            elif cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[3:]
            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]
                
            parsed = json.loads(cleaned_response.strip())
            
            if schema_keys:
                if not isinstance(parsed, dict):
                    raise ValueError("JSON must be an object to check keys.")
                missing_keys = [k for k in schema_keys if k not in parsed]
                if missing_keys:
                    results.append(CheckResult(name="schema", status="FAIL", message=f"JSON is missing required keys: {missing_keys}"))
                    suggestions.append(Suggestion(
                        source_check="schema",
                        title="Enforce JSON keys",
                        description=f"Prompt the model to specifically include the missing keys.",
                        patch_prompt_snippet=f"You must return valid JSON with exactly these keys: {schema_keys}"
                    ))
                else:
                    results.append(CheckResult(name="schema", status="PASS", message="Valid JSON with all required keys."))
            else:
                results.append(CheckResult(name="schema", status="PASS", message="Valid JSON output."))
                
        except json.JSONDecodeError as e:
            results.append(CheckResult(name="schema", status="FAIL", message=f"Failed to parse JSON: {str(e)}", details={"error": str(e)}))
            suggestions.append(Suggestion(
                source_check="schema",
                title="Fix JSON output",
                description="The LLM failed to return valid JSON. Consider lowering the temperature.",
                patch_prompt_snippet="Return ONLY valid JSON. Do not include any markdown block formatting.",
                config_changes={"temperature": 0.2}
            ))
        except Exception as e:
            results.append(CheckResult(name="schema", status="FAIL", message=f"Schema validation error: {str(e)}"))
            
    return results, suggestions


def run_context_window_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    """Warns if prompt tokens exceed 85% of the model's context window."""
    results = []
    suggestions = []

    prompt_tokens = trace.usage.get("prompt_tokens", 0)
    if prompt_tokens == 0:
        return results, suggestions

    model = trace.model_name.lower()
    max_tokens = None
    for pattern, limit in MODEL_CONTEXT_WINDOWS.items():
        if pattern.lower() in model:
            max_tokens = limit
            break

    if max_tokens is None:
        return results, suggestions  # Unknown model, skip silently

    utilization = prompt_tokens / max_tokens
    # Store utilization on trace for reporting
    trace.token_window_utilization = round(utilization, 4)

    if utilization >= 0.85:
        results.append(CheckResult(
            name="context_window",
            status="WARN",
            score=utilization,
            message=f"Prompt is using {utilization:.0%} of context window ({prompt_tokens}/{max_tokens} tokens). Risk of truncation."
        ))
        suggestions.append(Suggestion(
            source_check="context_window",
            title="Reduce prompt size",
            description=f"Your prompt is at {utilization:.0%} capacity. Trim context, summarize history, or switch to a model with a larger context window.",
            config_changes={"model": "gpt-4o"}
        ))
    else:
        results.append(CheckResult(
            name="context_window",
            status="PASS",
            score=utilization,
            message=f"Context window utilization: {utilization:.0%} ({prompt_tokens}/{max_tokens} tokens)."
        ))

    return results, suggestions


def run_pydantic_schema_check(trace: Trace, response_model: Optional[Type] = None) -> Tuple[List[CheckResult], List[Suggestion]]:
    """Validates the response JSON against a user-supplied Pydantic model class."""
    results = []
    suggestions = []

    if response_model is None:
        return results, suggestions

    response = trace.response_text or ""
    try:
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

        parsed = json.loads(cleaned.strip())
        response_model(**parsed)  # Validate via Pydantic
        results.append(CheckResult(
            name="pydantic_schema",
            status="PASS",
            message=f"Response matches Pydantic model `{response_model.__name__}`."
        ))
    except json.JSONDecodeError as e:
        results.append(CheckResult(name="pydantic_schema", status="FAIL", message=f"Response is not valid JSON: {e}"))
        suggestions.append(Suggestion(
            source_check="pydantic_schema",
            title="Fix JSON structure",
            description="The response could not be parsed as JSON before Pydantic validation.",
            patch_prompt_snippet="Return ONLY valid JSON. No markdown, no explanation."
        ))
    except Exception as e:
        results.append(CheckResult(name="pydantic_schema", status="FAIL", message=f"Pydantic validation failed: {e}"))
        suggestions.append(Suggestion(
            source_check="pydantic_schema",
            title=f"Align response to `{response_model.__name__}`",
            description=f"Validation error: {e}. Ensure the model returns all required fields.",
            patch_prompt_snippet=f"You must return JSON that matches this schema: {response_model.model_json_schema()}"
        ))

    return results, suggestions


def _rag_payload(trace: Trace) -> dict:
    rag = getattr(trace, "rag", None) or {}
    return rag if isinstance(rag, dict) else {}


def _rag_extract_ids(items: list) -> list:
    ids = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cid = it.get("id") or it.get("chunk_id") or it.get("doc_id") or it.get("document_id")
        if isinstance(cid, str) and cid:
            ids.append(cid)
    return ids


def run_rag_retrieval_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []

    rag = _rag_payload(trace)
    retrieved = rag.get("retrieved") or []
    if not isinstance(retrieved, list):
        retrieved = []

    if not rag:
        results.append(CheckResult(name="rag_retrieval", status="WARN", message="No RAG retrieval data captured on this trace."))
        return results, suggestions

    if not retrieved:
        results.append(CheckResult(name="rag_retrieval", status="FAIL", message="RAG retrieval returned no chunks."))
        suggestions.append(Suggestion(
            source_check="rag_retrieval",
            title="Check retriever configuration",
            description="No chunks were retrieved. Verify your query embedding, index, filters, and top_k settings."
        ))
        return results, suggestions

    gt = rag.get("ground_truth_ids")
    gt_ids = [x for x in gt if isinstance(x, str) and x] if isinstance(gt, list) else []
    retrieved_ids = _rag_extract_ids(retrieved)

    precision = recall = mrr = map_score = None
    if gt_ids and retrieved_ids:
        gt_set = set(gt_ids)
        hits = [1 if rid in gt_set else 0 for rid in retrieved_ids]
        hit_count = sum(hits)
        precision = hit_count / max(1, len(retrieved_ids))
        recall = hit_count / max(1, len(gt_set))

        first_rank = None
        for i, h in enumerate(hits, 1):
            if h:
                first_rank = i
                break
        mrr = (1.0 / first_rank) if first_rank else 0.0

        running_hits = 0
        precisions = []
        for i, h in enumerate(hits, 1):
            if h:
                running_hits += 1
                precisions.append(running_hits / i)
        map_score = (sum(precisions) / len(gt_set)) if gt_set else 0.0

    drift = None
    idx_ts = rag.get("index_timestamp")
    doc_ts = rag.get("documents_updated_timestamp")
    if isinstance(idx_ts, (int, float)) and isinstance(doc_ts, (int, float)):
        if doc_ts > idx_ts:
            drift = doc_ts - idx_ts

    boundary_warn = False
    top = retrieved[0] if retrieved and isinstance(retrieved[0], dict) else {}
    top_text = top.get("text") if isinstance(top.get("text"), str) else ""
    if top_text:
        stripped = top_text.strip()
        if stripped and stripped[-1] not in ".!?\n\"'”’":
            boundary_warn = True

    status = "PASS"
    msg = f"Retrieved {len(retrieved)} chunk(s)."
    if precision is not None:
        msg += f" Precision@{len(retrieved_ids)}={precision:.2f} Recall@{len(retrieved_ids)}={recall:.2f} MRR={mrr:.2f} MAP={map_score:.2f}."
        if recall < 0.5:
            status = "WARN"
            suggestions.append(Suggestion(
                source_check="rag_retrieval",
                title="Improve retrieval recall",
                description="Recall is low. Consider increasing top_k, adjusting chunk overlap, or improving embeddings/reranking."
            ))
    if drift is not None:
        status = "WARN"
        msg += " Embedding/index drift detected."
        suggestions.append(Suggestion(
            source_check="rag_retrieval",
            title="Refresh embeddings",
            description="Documents appear newer than the index. Re-embed or re-index content to avoid stale retrieval."
        ))
    if boundary_warn:
        status = "WARN"
        msg += " Top chunk may be cut mid-sentence."
        suggestions.append(Suggestion(
            source_check="rag_retrieval",
            title="Adjust chunking",
            description="Chunk boundaries may be cutting off context. Consider larger chunks, overlap, or sentence-aware splitting."
        ))

    results.append(CheckResult(
        name="rag_retrieval",
        status=status,
        message=msg,
        details={
            "query": rag.get("query"),
            "retrieved_count": len(retrieved),
            "precision": precision,
            "recall": recall,
            "mrr": mrr,
            "map": map_score,
            "embedding_drift_seconds": drift,
            "retrieved_ids": retrieved_ids[:50],
            "ground_truth_ids": gt_ids[:50],
        }
    ))
    return results, suggestions


def run_rag_hallucination_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []

    rag = _rag_payload(trace)
    retrieved = rag.get("retrieved") or []
    if not isinstance(retrieved, list):
        retrieved = []

    response = trace.response_text or ""
    if not response.strip():
        results.append(CheckResult(name="rag_hallucination", status="WARN", message="No response text available to score against retrieved context."))
        return results, suggestions

    context_parts = []
    for it in retrieved:
        if isinstance(it, dict) and isinstance(it.get("text"), str):
            context_parts.append(it["text"])
    context = "\n".join(context_parts)
    if not context.strip():
        results.append(CheckResult(name="rag_hallucination", status="WARN", message="No retrieved context available to compare against response."))
        return results, suggestions

    import re

    def _words(s: str) -> list:
        return [w for w in re.findall(r"[a-z0-9]{4,}", s.lower())]

    ctx_words = set(_words(context))
    resp_sentences = [s.strip() for s in re.split(r"[.!?]\s+", response) if s.strip()]
    unsupported = []
    supported = 0

    for sent in resp_sentences:
        w = _words(sent)
        if not w:
            continue
        overlap = sum(1 for x in w if x in ctx_words) / max(1, len(w))
        if overlap >= 0.35:
            supported += 1
        else:
            unsupported.append(sent)

    total = max(1, supported + len(unsupported))
    risk = len(unsupported) / total
    coverage = supported / total

    if risk >= 0.6:
        status = "FAIL"
    elif risk >= 0.3:
        status = "WARN"
    else:
        status = "PASS"

    msg = f"RAG grounding coverage={coverage:.0%}. Unsupported sentences={len(unsupported)}/{total}."
    if status != "PASS":
        suggestions.append(Suggestion(
            source_check="rag_hallucination",
            title="Improve grounding",
            description="Response appears to include content not supported by retrieved chunks. Consider enforcing citations, quoting sources, or tightening the prompt."
        ))

    results.append(CheckResult(
        name="rag_hallucination",
        status=status,
        score=risk,
        message=msg,
        details={
            "grounding_coverage": coverage,
            "unsupported_sentences": unsupported[:20],
        }
    ))
    return results, suggestions


def __get_words(text: str) -> set:
    import re
    words = re.findall(r'\b\w+\b', text.lower())
    stopwords = {"the", "a", "an", "is", "of", "and", "to", "in", "it", "on", "for", "with", "as", "by", "that", "this", "be", "was", "are"}
    return set(words) - stopwords

def run_rag_relevance_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    rag = _rag_payload(trace)
    retrieved = rag.get("retrieved") or []
    query = rag.get("query")
    if not query or not isinstance(retrieved, list) or not retrieved:
        return results, suggestions

    query_words = __get_words(query)
    if not query_words:
        return results, suggestions

    max_overlap = 0.0
    for it in retrieved:
        if isinstance(it, dict) and isinstance(it.get("text"), str):
            chunk_words = __get_words(it["text"])
            if chunk_words:
                overlap = len(query_words.intersection(chunk_words)) / len(query_words)
                if overlap > max_overlap:
                    max_overlap = overlap

    status = "PASS"
    msg = f"Context relevance overlap: {max_overlap:.2f}"
    if max_overlap < 0.2:
        status = "WARN"
        msg += " (Low query-context keyword overlap)"
        suggestions.append(Suggestion(
            source_check="rag_relevance",
            title="Improve embeddings or query routing",
            description="The retrieved chunks share almost no conceptual words with the user query, indicating poor semantic search results."
        ))

    results.append(CheckResult(name="rag_relevance", status=status, message=msg, score=max_overlap, details={"max_overlap": max_overlap}))
    return results, suggestions

def run_rag_bloat_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    rag = _rag_payload(trace)
    retrieved = rag.get("retrieved") or []
    response = trace.response_text
    if not response or not isinstance(retrieved, list) or len(retrieved) < 3:
        return results, suggestions

    resp_words = __get_words(response)
    if not resp_words:
        return results, suggestions

    utilized_chunks = 0
    for it in retrieved:
        if isinstance(it, dict) and isinstance(it.get("text"), str):
            chunk_words = __get_words(it["text"])
            if len(chunk_words.intersection(resp_words)) >= min(3, max(1, len(chunk_words) // 2)):
                utilized_chunks += 1

    utilization = utilized_chunks / len(retrieved)
    status = "PASS"
    msg = f"Context utilization: {utilized_chunks}/{len(retrieved)} chunks ({utilization:.0%})"
    if utilization < 0.35 and len(retrieved) >= 4:
        status = "WARN"
        msg += " (Context bloating indicated)"
        suggestions.append(Suggestion(
            source_check="rag_bloat",
            title="Reduce top_k retrieval limits",
            description="The LLM is ignoring the majority of the retrieved context. Lower top_k to save tokens and improve latency."
        ))

    results.append(CheckResult(name="rag_bloat", status=status, message=msg, score=utilization, details={"utilization": utilization, "utilized_chunks": utilized_chunks}))
    return results, suggestions

def run_rag_diversity_check(trace: Trace) -> Tuple[List[CheckResult], List[Suggestion]]:
    results = []
    suggestions = []
    rag = _rag_payload(trace)
    retrieved = rag.get("retrieved") or []
    if not isinstance(retrieved, list) or len(retrieved) < 2:
        return results, suggestions

    chunks = []
    for it in retrieved:
        if isinstance(it, dict) and isinstance(it.get("text"), str):
            chunks.append(__get_words(it["text"]))

    max_similarity = 0.0
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            if len(chunks[i]) and len(chunks[j]):
                intersection = len(chunks[i].intersection(chunks[j]))
                union = len(chunks[i].union(chunks[j]))
                sim = intersection / union if union > 0 else 0
                if sim > max_similarity:
                    max_similarity = sim

    status = "PASS"
    msg = f"Max pairwise chunk similarity: {max_similarity:.2f}"
    if max_similarity > 0.7:
        status = "WARN"
        msg += " (High chunk redundancy detected)"
        suggestions.append(Suggestion(
            source_check="rag_diversity",
            title="Adjust chunk overlap percentages",
            description="Multiple retrieved chunks are highly overlapping in content. Consider reducing chunk overlap during document splitting."
        ))

    results.append(CheckResult(name="rag_diversity", status=status, message=msg, score=max_similarity, details={"max_similarity": max_similarity}))
    return results, suggestions

def run_all_checks(
    trace: Trace,
    checks: List[str],
    expected_format: Optional[str] = None,
    schema_keys: Optional[List[str]] = None,
    response_model: Optional[Type] = None
) -> Tuple[List[CheckResult], List[Suggestion]]:
    all_results = []
    all_suggestions = []
    
    if "prompt_lint" in checks:
        r, s = run_prompt_lint(trace)
        all_results.extend(r)
        all_suggestions.extend(s)
        
    if "failure_detection" in checks:
        r, s = run_failure_detection(trace)
        all_results.extend(r)
        all_suggestions.extend(s)
        
    if "hallucination" in checks:
        r, s = run_hallucination_heuristic(trace)
        all_results.extend(r)
        all_suggestions.extend(s)
        
    if "schema" in checks:
        r, s = run_schema_validation(trace, expected_format, schema_keys)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "context_window" in checks:
        r, s = run_context_window_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "rag_retrieval" in checks:
        r, s = run_rag_retrieval_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "rag_hallucination" in checks:
        r, s = run_rag_hallucination_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "rag_relevance" in checks:
        r, s = run_rag_relevance_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "rag_bloat" in checks:
        r, s = run_rag_bloat_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if "rag_diversity" in checks:
        r, s = run_rag_diversity_check(trace)
        all_results.extend(r)
        all_suggestions.extend(s)

    if response_model is not None:
        r, s = run_pydantic_schema_check(trace, response_model)
        all_results.extend(r)
        all_suggestions.extend(s)

    if trace.pii_redacted:
        all_results.append(CheckResult(name="pii_redaction", status="WARN", message=f"Redacted sensitive info: {trace.pii_redacted}"))
        all_suggestions.append(Suggestion(
            source_check="pii_redaction",
            title="Remove sensitive data from prompts",
            description="The debugger intercepted and scrubbed secret keys or PII before sending the context to the model."
        ))
        
    if trace.cost > 0.0:
        all_results.append(CheckResult(
            name="wallet_tracker",
            status="PASS",
            message=f"Cost tracked for this call: ${trace.cost:.5f} USD"
        ))
        
    return all_results, all_suggestions

def run_token_waste_check(prompt: str, prompt_tokens: int, completion_tokens: int) -> Tuple[bool, Optional[str]]:
    if not prompt or prompt_tokens < 1000:
        return False, None
        
    words = prompt.split()
    if not words:
        return False, None
        
    unique_ratio = len(set(words)) / len(words)
    
    if unique_ratio < 0.2:
        return True, f"Vocabulary extremely repetitive ({unique_ratio:.0%} unique). Consider caching or summarizing."
        
    if completion_tokens > 0 and prompt_tokens > 50 * completion_tokens:
        return True, f"Massive context ({prompt_tokens} tkns) for tiny output ({completion_tokens} tkns). High Token Waste possibility."
        
    return False, None

def calculate_semantic_drift(current_prompt: str, current_response: str, baseline_name: str, drift_threshold: float = 0.3) -> Tuple[Optional[float], bool]:
    import json
    from pathlib import Path
    
    if not current_response or not baseline_name:
        return None, False
        
    base_file = Path(f".llm_traces/baselines/{baseline_name}.json")
    if not base_file.exists():
        return None, False
        
    try:
        with open(base_file, "r") as f:
            dataset = json.load(f)
    except Exception:
        return None, False
        
    # Find the baseline entry whose prompt best matches the current prompt.
    # Strict threshold removed — always use best available match.
    best_match = None
    best_score = -1.0
    cp_words = set(current_prompt.lower().split()) if current_prompt else set()

    for item in dataset:
        bp_words = set(item.get("prompt", "").lower().split())
        if cp_words and bp_words:
            inter = len(cp_words.intersection(bp_words))
            union = len(cp_words.union(bp_words))
            jaccard = inter / union if union else 0.0
        else:
            jaccard = 0.0
        if jaccard > best_score:
            best_score = jaccard
            best_match = item.get("response", "")

    # Fall back to first entry if no match found
    if not best_match and dataset:
        best_match = dataset[0].get("response", "")
    if not best_match:
        return None, False
        
    cr_words = set(current_response.lower().split())
    br_words = set(best_match.lower().split())
    
    r_union = len(cr_words.union(br_words))
    if not r_union:
        return None, False
        
    r_inter = len(cr_words.intersection(br_words))
    similarity = r_inter / r_union
    drift_score = round(1.0 - similarity, 4)  # 0 = identical, 1 = completely different
    
    return drift_score, drift_score > drift_threshold
