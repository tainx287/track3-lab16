from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
from .llm_runtime import FAILURE_MODE_BY_QID, actor_answer, evaluator, reflector
from .schemas import AttemptTrace, QAExample, ReflectionEntry, RunRecord

@dataclass
class BaseAgent:
    agent_type: Literal["react", "reflexion"]
    max_attempts: int = 1
    def run(self, example: QAExample) -> RunRecord:
        reflection_memory: list[str] = []
        reflections: list[ReflectionEntry] = []
        traces: list[AttemptTrace] = []
        final_answer = ""
        final_score = 0
        
        # Adaptive max attempts
        if self.agent_type == "reflexion":
            actual_max_attempts = 5 if example.difficulty == "hard" else 3 if example.difficulty == "medium" else 2
        else:
            actual_max_attempts = self.max_attempts

        for attempt_id in range(1, actual_max_attempts + 1):
            answer, a_tok, a_lat = actor_answer(example, attempt_id, self.agent_type, reflection_memory)
            judge, j_tok, j_lat = evaluator(example, answer)
            
            token_estimate = a_tok + j_tok
            latency_ms = a_lat + j_lat
            
            final_answer = answer
            final_score = judge.score
            
            trace = AttemptTrace(
                attempt_id=attempt_id, answer=answer, score=judge.score, reason=judge.reason,
                missing_evidence=judge.missing_evidence, spurious_claims=judge.spurious_claims,
                token_estimate=token_estimate, latency_ms=latency_ms
            )

            if judge.score == 1:
                traces.append(trace)
                break
            
            # Logic Reflexion
            if self.agent_type == "reflexion" and attempt_id < actual_max_attempts:
                reflection, r_tok, r_lat = reflector(example, attempt_id, judge, answer)
                trace.token_estimate += r_tok
                trace.latency_ms += r_lat
                
                reflections.append(reflection)
                reflection_memory.append(f"Attempt {attempt_id} failed. Reason: {reflection.failure_reason}. Lesson: {reflection.lesson}. Strategy: {reflection.next_strategy}")
                
                # Memory Compression: Keep only the last 2 reflections to avoid exceeding context window
                if len(reflection_memory) > 2:
                    reflection_memory = reflection_memory[-2:]
                    
                trace.reflection = reflection

            traces.append(trace)
        total_tokens = sum(t.token_estimate for t in traces)
        total_latency = sum(t.latency_ms for t in traces)
        
        base_qid = example.qid.split('_')[0]
        failure_mode = "none" if final_score == 1 else FAILURE_MODE_BY_QID.get(base_qid, "wrong_final_answer")
        
        return RunRecord(qid=example.qid, question=example.question, gold_answer=example.gold_answer, agent_type=self.agent_type, predicted_answer=final_answer, is_correct=bool(final_score), attempts=len(traces), token_estimate=total_tokens, latency_ms=total_latency, failure_mode=failure_mode, reflections=reflections, traces=traces)

class ReActAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(agent_type="react", max_attempts=1)

class ReflexionAgent(BaseAgent):
    def __init__(self, max_attempts: int = 3) -> None:
        super().__init__(agent_type="reflexion", max_attempts=max_attempts)
