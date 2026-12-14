"""LLM-powered dynamic rubric generator."""

from __future__ import annotations

import json
import logging

from adarubric.core.exceptions import RubricGenerationError
from adarubric.core.models import DynamicRubric, TaskDescription
from adarubric.generator.base import RubricGenerator
from adarubric.generator.prompts import (
    RUBRIC_GENERATION_FEW_SHOT,
    RUBRIC_GENERATION_SYSTEM,
    RUBRIC_GENERATION_USER,
)
from adarubric.llm.base import LLMClient

logger = logging.getLogger(__name__)


class LLMRubricGenerator(RubricGenerator):
    """Generates evaluation rubrics by prompting an LLM.

    The generator constructs a carefully engineered prompt that instructs
    the LLM to produce task-specific, orthogonal evaluation dimensions
    with calibrated 5-point scoring criteria.

    Parameters
    ----------
    client : LLMClient
        The LLM backend to use for generation.
    include_few_shot : bool
        Whether to include the few-shot example in the prompt.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        include_few_shot: bool = True,
        max_tokens: int = 4096,
    ) -> None:
        self._client = client
        self._include_few_shot = include_few_shot
        self._max_tokens = max_tokens

    def _build_messages(self, task: TaskDescription, num_dimensions: int) -> list[dict[str, str]]:
        system_content = RUBRIC_GENERATION_SYSTEM.format(num_dimensions=num_dimensions)
        if self._include_few_shot:
            system_content += "\n\n" + RUBRIC_GENERATION_FEW_SHOT

        user_content = RUBRIC_GENERATION_USER.format(
            task_id=task.task_id,
            instruction=task.instruction,
            domain=task.domain or "General",
            complexity=task.complexity.value,
            expected_tools=(
                ", ".join(task.expected_tools) if task.expected_tools else "Not specified"
            ),
            context=json.dumps(task.context) if task.context else "None",
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    async def generate(
        self,
        task: TaskDescription,
        *,
        num_dimensions: int = 5,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> DynamicRubric:
        messages = self._build_messages(task, num_dimensions)
        budget = max_tokens if max_tokens is not None else self._max_tokens

        last_exc: Exception | None = None
        rubric: DynamicRubric | None = None
        for semantic_attempt in range(1, 4):
            try:
                candidate = await self._client.generate_structured(
                    messages,
                    DynamicRubric,
                    temperature=temperature,
                    max_tokens=budget,
                )
                rubric = self._validate_rubric(
                    candidate,
                    task,
                    expected_dimensions=num_dimensions,
                )
                break
            except Exception as exc:
                last_exc = exc
                if semantic_attempt < 3:
                    required_elements = [
                        str(item)
                        for item in task.context.get("required_answer_elements", [])
                        if str(item).strip()
                    ]
                    logger.warning(
                        "Rubric semantic validation failed for %s (%d/3): %s",
                        task.task_id,
                        semantic_attempt,
                        exc,
                    )
                    messages = [
                        *self._build_messages(task, num_dimensions),
                        {
                            "role": "user",
                            "content": (
                                "The previous rubric was invalid. Return a new JSON rubric "
                                f"with exactly {num_dimensions} unique dimensions. Every "
                                "dimension must include concrete criteria for scores 1 through "
                                "5, score 5 must use the strict ceiling rule, and every exact "
                                "required_answer_elements string must occur exactly once in "
                                "requirement_coverage under an existing dimension name. "
                                "Do not summarize, shorten, correct, translate, or paraphrase "
                                "these strings. Copy the JSON string values character-for-character.\n\n"
                                "Exact required_answer_elements JSON:\n"
                                f"{json.dumps(required_elements, ensure_ascii=False, indent=2)}"
                            ),
                        },
                    ]
        if rubric is None:
            raise RubricGenerationError(
                f"Failed to generate a valid rubric for task {task.task_id}: {last_exc}",
                context={
                    "task_id": task.task_id,
                    "instruction": task.instruction[:200],
                    "expected_dimensions": num_dimensions,
                },
            ) from last_exc

        logger.info(
            "Generated rubric for task %s with %d dimensions: %s",
            task.task_id,
            len(rubric.dimensions),
            rubric.dimension_names,
        )
        return rubric

    @staticmethod
    def _validate_rubric(
        rubric: DynamicRubric,
        task: TaskDescription,
        *,
        expected_dimensions: int,
    ) -> DynamicRubric:
        """Post-generation sanity checks; returns rubric with task_id corrected if needed."""
        if rubric.task_id != task.task_id:
            rubric = rubric.model_copy(update={"task_id": task.task_id})

        if len(rubric.dimensions) != expected_dimensions:
            raise RubricGenerationError(
                "Generated rubric has the wrong number of dimensions",
                context={
                    "expected_dimensions": expected_dimensions,
                    "actual_dimensions": len(rubric.dimensions),
                },
            )

        names = [d.name for d in rubric.dimensions]
        if len(set(names)) != len(names):
            raise RubricGenerationError(
                "Generated rubric contains duplicate dimension names",
                context={"dimension_names": names},
            )
        required_elements = [
            str(item)
            for item in task.context.get("required_answer_elements", [])
            if str(item).strip()
        ]
        coverage_issues = rubric.requirement_coverage_issues(required_elements)
        if coverage_issues:
            raise RubricGenerationError(
                "Generated rubric does not cover audited answer requirements",
                context={
                    "required_answer_elements": required_elements,
                    "requirement_coverage": rubric.requirement_coverage,
                    "issues": coverage_issues,
                },
            )
        return rubric
