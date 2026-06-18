import os
import json
import time

os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("all_proxy", None)
os.environ.pop("ALL_PROXY", None)

from openai import OpenAI
from pydantic import ValidationError
from .schemas import QAExample, JudgeResult, ReflectionEntry
from .prompts import ACTOR_SYSTEM, EVALUATOR_SYSTEM, REFLECTOR_SYSTEM

import httpx

# Default to LM Studio / llama.cpp local server
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:1234/v1")
API_KEY = os.getenv("API_KEY", "lm-studio")
MODEL_NAME = os.getenv("MODEL_NAME", "phi-3") # Default model name if needed

http_client = httpx.Client(trust_env=False, timeout=0.01)
client = OpenAI(base_url=API_BASE, api_key=API_KEY, http_client=http_client, max_retries=0)

# Giữ lại FAILURE_MODE_BY_QID từ mock để tương thích hàm đánh giá (nếu vẫn cần track mặc định)
# Hoặc bỏ đi nếu evaluate trực tiếp
FAILURE_MODE_BY_QID = {
    "hp2": "incomplete_multi_hop",
    "hp4": "wrong_final_answer",
    "hp6": "entity_drift",
    "hp8": "entity_drift"
}

def format_context(context_chunks):
    return "\n".join([f"Title: {c.title}\nText: {c.text}" for c in context_chunks])

def call_llm(messages, max_tokens=150, temperature=0.1, is_json=False):
    start_time = time.time()
    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if is_json:
        kwargs["response_format"] = {"type": "json_object"}
    
    try:
        response = client.chat.completions.create(**kwargs)
        latency_ms = int((time.time() - start_time) * 1000)
        content = response.choices[0].message.content
        token_estimate = response.usage.total_tokens if response.usage else len(content) // 4
        return content, token_estimate, latency_ms
    except Exception as e:
        print(f"LLM API Error: {e}")
        # Fallback values on error
        return "{}" if is_json else "Error", 0, int((time.time() - start_time) * 1000)

def actor_answer(example: QAExample, attempt_id: int, agent_type: str, reflection_memory: list[str]):
    sys_prompt = ACTOR_SYSTEM
    
    user_content = f"Context:\n{format_context(example.context)}\n\nQuestion: {example.question}\n"
    if agent_type == "reflexion" and reflection_memory:
        user_content += f"\nReflection Memory (past failures):\n" + "\n".join(reflection_memory)
    user_content += "\nProvide ONLY the short answer."

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content}
    ]
    
    ans, tokens, lat = call_llm(messages, max_tokens=50)
    return ans, tokens, lat

def evaluator(example: QAExample, answer: str):
    sys_prompt = EVALUATOR_SYSTEM
    user_content = f"Question: {example.question}\nGold Answer: {example.gold_answer}\nPredicted Answer: {answer}\nEvaluate the predicted answer and return JSON."
    
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content}
    ]
    
    ans_json, tokens, lat = call_llm(messages, max_tokens=200, is_json=True)
    try:
        data = json.loads(ans_json)
        # Handle cases where model doesn't return exact schema
        score = data.get("score", 0)
        reason = data.get("reason", "Parse failed")
        missing = data.get("missing_evidence", [])
        spurious = data.get("spurious_claims", [])
        return JudgeResult(score=int(score), reason=reason, missing_evidence=missing, spurious_claims=spurious), tokens, lat
    except Exception as e:
        # Fallback if JSON fails
        return JudgeResult(score=0, reason=f"Eval error: {e}", missing_evidence=[], spurious_claims=[]), tokens, lat

def reflector(example: QAExample, attempt_id: int, judge: JudgeResult, answer: str):
    sys_prompt = REFLECTOR_SYSTEM
    user_content = f"""
Context:
{format_context(example.context)}

Question: {example.question}
Gold Answer: {example.gold_answer}
Your Failed Answer: {answer}
Evaluation Reason: {judge.reason}

Analyze the failure and provide 'lesson' and 'next_strategy' in JSON.
"""
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content}
    ]
    
    ans_json, tokens, lat = call_llm(messages, max_tokens=300, is_json=True)
    try:
        data = json.loads(ans_json)
        return ReflectionEntry(
            attempt_id=attempt_id,
            failure_reason=judge.reason,
            lesson=data.get("lesson", "Failed to parse lesson"),
            next_strategy=data.get("next_strategy", "Failed to parse strategy")
        ), tokens, lat
    except Exception as e:
        return ReflectionEntry(
            attempt_id=attempt_id,
            failure_reason=judge.reason,
            lesson=f"Parse error: {e}",
            next_strategy="Try again carefully."
        ), tokens, lat
