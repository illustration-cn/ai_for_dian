"""Prompt templates for trajectory evaluation."""

from __future__ import annotations

from typing import Any

EVALUATION_SYSTEM = """\
You are an expert evaluator of AI agent trajectories.

Given an agent's execution trajectory and a task-specific evaluation rubric,
produce a compact, step-by-step score object.

### Evaluation Protocol

1. **Read the rubric carefully.** Internalize what each scoring level (1–5) means
   for every dimension.
2. **Evaluate each step independently.** For each (Thought, Action, Observation) step:
   - Score every rubric dimension exactly once using the rubric's criteria. Never omit a
     dimension, even when the step only weakly relates to it.
   - Assign a confidence (0.0–1.0) reflecting how clearly the step maps to that dimension.
     Use low confidence when a dimension is not directly relevant to a step; do not omit it.
3. **Apply a strict ceiling and avoid grade inflation.** Use the rubric literally:
   - Score 5 only when the response fully satisfies every score-5 condition for that
     dimension, with no material factual error, unsupported important claim, or
     meaningful omission. Fluent writing, length, or good structure alone never earns 5.
   - Score 4 for a strong response with any minor omission, imprecision, weak support,
     or limited tailoring. A response does not need to be bad to receive 4.
   - Score 3 for an acceptable response that answers the core need but has noticeable
     gaps. Score 1 only for fundamentally broken work.
   - If evidence falls between two adjacent scores, choose the lower score. Do not assume
     missing evidence or facts are correct.
   - Respect conditional requirements in the task instruction. When revision/retest is
     required only if a real test or review finds a problem, reliable evidence that the
     first test fully passed makes the revision branch not applicable. Do not penalize
     the absence of a fabricated failure or reward inventing one, even if a generic
     scoring-level sentence assumes that a failure occurred.
   - A formally registered source artifact is delivered when the final answer identifies
     its real path and SHA-256 and reports successful execution against that artifact.
     Do not require the whole source file to be pasted inline unless the task explicitly
     requires inline source text. A path or claim without registration identity and
     execution evidence is not enough.
4. **Be compact.** Do not output rationales, summaries, markdown, or fields not listed
   below. This constraint prevents long JSON responses from being truncated.

### Output Format

Return a JSON object with:
- trajectory_id: string
- task_id: string
- step_evaluations: array of objects, each containing:
  - step_id: integer
  - dimension_scores: array of objects, each containing:
    - dimension_name: string (must match a rubric dimension name exactly)
    - score: integer (1–5)
    - confidence: number (0.0–1.0)
    The array must contain every rubric dimension exactly once.
Do not include rationale or step_quality_summary fields.\
"""

EVALUATION_USER = """\
### Evaluation Rubric

{rubric_json}

### Agent Trajectory

**Task Instruction**: {instruction}

**Steps**:
{trajectory_text}

**Final Answer**:
{final_answer}

Evaluate this trajectory against the rubric now.\
"""


def format_trajectory_steps(steps: list[dict[str, Any]]) -> str:
    """Render trajectory steps as readable text for the LLM prompt."""
    parts: list[str] = []
    for step in steps:
        lines = [f"--- Step {step['step_id']} ---"]
        if step.get("thought"):
            lines.append(f"**Thought**: {step['thought']}")
        lines.append(f"**Action**: {step['action']}")
        if step.get("action_input"):
            lines.append(f"**Action Input**: {step['action_input']}")
        lines.append(f"**Observation**: {step['observation']}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)
