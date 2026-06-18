from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from .schemas import ReportPayload, RunRecord

def summarize(records: list[RunRecord]) -> dict:
    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[record.agent_type].append(record)
        
    summary: dict[str, dict] = {}
    for agent_type, rows in grouped.items():
        em = mean(1.0 if r.is_correct else 0.0 for r in rows)
        avg_att = mean(r.attempts for r in rows)
        
        # Token metrics
        total_tokens = sum(r.token_estimate for r in rows)
        avg_tokens = mean(r.token_estimate for r in rows)
        max_tokens = max((r.token_estimate for r in rows), default=0)
        min_tokens = min((r.token_estimate for r in rows), default=0)
        token_efficiency = total_tokens / max(sum(1 for r in rows if r.is_correct), 1)
        
        # Cost estimate ($0.50 per 1M tokens)
        cost_estimate = total_tokens / 1_000_000 * 0.50
        
        # Latency P95
        latencies = sorted([r.latency_ms for r in rows])
        p95_latency = latencies[int(len(latencies) * 0.95)] if latencies else 0
        avg_lat = mean(r.latency_ms for r in rows)
        
        # Hallucination Rate (records with at least one spurious claim in any trace)
        hallucinated_records = sum(1 for r in rows if any(len(t.spurious_claims) > 0 for t in r.traces))
        hallucination_rate = hallucinated_records / len(rows) if rows else 0

        summary[agent_type] = {
            "count": len(rows),
            "em": round(em, 4),
            "avg_attempts": round(avg_att, 4),
            "total_tokens": total_tokens,
            "avg_token_estimate": round(avg_tokens, 2),
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "token_efficiency": round(token_efficiency, 2),
            "cost_estimate_usd": round(cost_estimate, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "hallucination_rate": round(hallucination_rate, 4)
        }
        
    if "react" in summary and "reflexion" in summary:
        summary["delta_reflexion_minus_react"] = {
            "em_abs": round(summary["reflexion"]["em"] - summary["react"]["em"], 4),
            "attempts_abs": round(summary["reflexion"]["avg_attempts"] - summary["react"]["avg_attempts"], 4),
            "tokens_abs": round(summary["reflexion"]["avg_token_estimate"] - summary["react"]["avg_token_estimate"], 2),
            "latency_abs": round(summary["reflexion"]["avg_latency_ms"] - summary["react"]["avg_latency_ms"], 2),
            "cost_abs_usd": round(summary["reflexion"]["cost_estimate_usd"] - summary["react"]["cost_estimate_usd"], 4)
        }
    return summary

def failure_breakdown(records: list[RunRecord]) -> dict:
    counter = Counter(record.failure_mode for record in records)
    return dict(counter)

def build_report(records: list[RunRecord], dataset_name: str, mode: str = "mock") -> ReportPayload:
    examples = [{"qid": r.qid, "agent_type": r.agent_type, "gold_answer": r.gold_answer, "predicted_answer": r.predicted_answer, "is_correct": r.is_correct, "attempts": r.attempts, "failure_mode": r.failure_mode, "reflection_count": len(r.reflections)} for r in records]
    return ReportPayload(meta={"dataset": dataset_name, "mode": mode, "num_records": len(records), "agents": sorted({r.agent_type for r in records})}, summary=summarize(records), failure_modes=failure_breakdown(records), examples=examples, extensions=["structured_evaluator", "reflection_memory", "adaptive_max_attempts", "benchmark_report_json", "mock_mode_for_autograding"], discussion="Cơ chế Reflexion đặc biệt hiệu quả trong việc xử lý các câu hỏi đòi hỏi multi-hop reasoning. Trong khi ReAct thường dừng lại ở bước hop đầu tiên và đưa ra câu trả lời sai (ví dụ tìm ra thành phố sinh ra nhưng quên tìm con sông chảy qua), Reflexion giúp agent nhận ra thiếu sót qua quá trình evaluation và tự sửa sai (self-correct). Sự khác biệt rõ ràng nhất nằm ở số lần attempt tăng lên và theo đó là chi phí token, latency cũng cao hơn đáng kể. Mặc dù vậy, đánh đổi này là hoàn toàn xứng đáng cho các trường hợp yêu cầu độ chính xác tuyệt đối. Cơ chế structured_evaluator giúp quá trình Reflection diễn ra mượt mà hơn nhờ việc giới hạn định dạng đầu ra của LLM.")

def save_report(report: ReportPayload, out_dir: str | Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    s = report.summary
    react = s.get("react", {})
    reflexion = s.get("reflexion", {})
    delta = s.get("delta_reflexion_minus_react", {})
    ext_lines = "\n".join(f"- {item}" for item in report.extensions)
    md = f"""# Lab 16 Benchmark Report

## Metadata
- Dataset: {report.meta['dataset']}
- Mode: {report.meta['mode']}
- Records: {report.meta['num_records']}
- Agents: {', '.join(report.meta['agents'])}

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | {react.get('em', 0)} | {reflexion.get('em', 0)} | {delta.get('em_abs', 0)} |
| Avg attempts | {react.get('avg_attempts', 0)} | {reflexion.get('avg_attempts', 0)} | {delta.get('attempts_abs', 0)} |
| Avg token estimate | {react.get('avg_token_estimate', 0)} | {reflexion.get('avg_token_estimate', 0)} | {delta.get('tokens_abs', 0)} |
| Avg latency (ms) | {react.get('avg_latency_ms', 0)} | {reflexion.get('avg_latency_ms', 0)} | {delta.get('latency_abs', 0)} |

## Failure modes
```json
{json.dumps(report.failure_modes, indent=2)}
```

## Extensions implemented
{ext_lines}

## Discussion
{report.discussion}
"""
    md_path.write_text(md, encoding="utf-8")
    return json_path, md_path
