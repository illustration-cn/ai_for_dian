"""LLM-powered trajectory evaluator."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from adarubric.core.exceptions import EvaluationError
from adarubric.core.models import (
    DimensionScore,
    DynamicRubric,
    StepEvaluation,
    Trajectory,
    TrajectoryEvaluation,
    TrajectoryStep,
)
from adarubric.evaluator.aggregator import AggregationStrategy, WeightedMeanAggregator
from adarubric.evaluator.base import TrajectoryEvaluatorBase
from adarubric.evaluator.prompts import (
    EVALUATION_SYSTEM,
    EVALUATION_USER,
    format_trajectory_steps,
)
from adarubric.llm.base import LLMClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Intermediate Pydantic model for parsing LLM evaluation output
# ---------------------------------------------------------------------------


class _DimensionScoreRaw(BaseModel):
    dimension_name: str
    score: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    rationale: str = ""


class _StepEvalRaw(BaseModel):
    step_id: int
    dimension_scores: list[_DimensionScoreRaw]
    step_quality_summary: str = ""


class _EvaluationResponse(BaseModel):
    trajectory_id: str = ""
    task_id: str = ""
    step_evaluations: list[_StepEvalRaw]


class _CompactDimensionScoreRaw(BaseModel):
    dimension_name: str
    score: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class _CompactStepEvalRaw(BaseModel):
    step_id: int
    dimension_scores: list[_CompactDimensionScoreRaw]


class _CompactEvaluationResponse(BaseModel):
    trajectory_id: str = ""
    task_id: str = ""
    step_evaluations: list[_CompactStepEvalRaw]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


class LLMTrajectoryEvaluator(TrajectoryEvaluatorBase):
    """Evaluates trajectories by prompting an LLM with the rubric.

    Parameters
    ----------
    client : LLMClient
        LLM backend for evaluation.
    aggregator : AggregationStrategy | None
        Strategy for computing global scores from step-level scores.
        Defaults to :class:`WeightedMeanAggregator`.
    max_concurrent : int
        Maximum concurrent evaluations in batch mode.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        aggregator: AggregationStrategy | None = None,
        max_concurrent: int = 5,
        max_tokens: int = 8192,
        max_steps_per_request: int = 3,
    ) -> None:
        self._client = client
        self._aggregator = aggregator or WeightedMeanAggregator()
        self._default_max_concurrent = max(1, max_concurrent)
        self._max_tokens = max_tokens
        self._max_steps_per_request = max(1, max_steps_per_request)
        self._semaphore = asyncio.Semaphore(self._default_max_concurrent)

    def _build_messages(
        self,
        trajectory: Trajectory,
        rubric: DynamicRubric,
        task_instruction: str,
        *,
        final_answer_override: str | None = None,
    ) -> list[dict[str, str]]:
        rubric_data: dict[str, Any] = {
            "dimensions": [
                {
                    "name": d.name,
                    "description": d.description,
                    "weight": d.weight,
                    "scoring_criteria": {str(k): v for k, v in d.scoring_criteria.items()},
                }
                for d in rubric.dimensions
            ]
        }

        steps_data = [
            {
                "step_id": s.step_id,
                "thought": s.thought,
                "action": s.action,
                "action_input": s.action_input
                if isinstance(s.action_input, str)
                else json.dumps(s.action_input),
                "observation": s.observation,
            }
            for s in trajectory.steps
        ]

        user_content = EVALUATION_USER.format(
            rubric_json=json.dumps(rubric_data, indent=2),
            instruction=task_instruction,
            trajectory_text=format_trajectory_steps(steps_data),
            final_answer=(
                final_answer_override
                if final_answer_override is not None
                else trajectory.final_answer or "[No final answer provided]"
            ),
        )

        return [
            {"role": "system", "content": EVALUATION_SYSTEM},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _compact_validation_error(
        response: _CompactEvaluationResponse,
        *,
        expected_step_ids: list[int],
        expected_dimension_names: list[str],
    ) -> str | None:
        """Return a semantic error instead of silently dropping malformed scores."""

        step_counts = Counter(step.step_id for step in response.step_evaluations)
        expected_step_counts = Counter(expected_step_ids)
        if step_counts != expected_step_counts:
            return (
                "step_id 集合或出现次数不匹配；"
                f"expected={dict(expected_step_counts)}, actual={dict(step_counts)}"
            )

        expected_dimensions = Counter(expected_dimension_names)
        for step in response.step_evaluations:
            actual_dimensions = Counter(
                score.dimension_name for score in step.dimension_scores
            )
            if actual_dimensions != expected_dimensions:
                missing = list((expected_dimensions - actual_dimensions).elements())
                extra = list((actual_dimensions - expected_dimensions).elements())
                return (
                    f"step_id={step.step_id} 的维度名称或出现次数不匹配；"
                    f"missing={missing}, extra={extra}"
                )
        return None

    async def _generate_valid_compact(
        self,
        messages: list[dict[str, str]],
        *,
        expected_step_ids: list[int],
        rubric: DynamicRubric,
        temperature: float,
        max_tokens: int,
        label: str,
    ) -> _CompactEvaluationResponse:
        """Retry Judge outputs that are valid JSON but violate rubric semantics."""

        last_error = "unknown semantic validation error"
        request_messages = messages
        for semantic_attempt in range(1, 4):
            response = await self._client.generate_structured(
                request_messages,
                _CompactEvaluationResponse,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            error = self._compact_validation_error(
                response,
                expected_step_ids=expected_step_ids,
                expected_dimension_names=rubric.dimension_names,
            )
            if error is None:
                return response
            last_error = error
            if semantic_attempt < 3:
                logger.warning(
                    "Judge semantic output invalid for %s, retry %d/3: %s",
                    label,
                    semantic_attempt,
                    error,
                )
                request_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON used incorrect, missing, or duplicate "
                            "step/dimension names. Return the complete JSON again. Copy "
                            "every dimension_name verbatim, without synonyms or added "
                            f"characters. Required names: {json.dumps(rubric.dimension_names, ensure_ascii=False)}. "
                            f"Required step_ids: {expected_step_ids}."
                        ),
                    },
                ]
        raise ValueError(f"Judge 语义输出连续 3 次不合格：{last_error}")

    def _convert_raw(
        self,
        raw: _EvaluationResponse,
        trajectory: Trajectory,
        rubric: DynamicRubric,
    ) -> TrajectoryEvaluation:
        """Convert parsed LLM output into the canonical evaluation model."""
        by_step: dict[int, _StepEvalRaw] = {}
        for raw_step in raw.step_evaluations:
            if raw_step.step_id in by_step:
                raise EvaluationError(
                    f"Duplicate evaluation for step_id={raw_step.step_id}",
                    context={"trajectory_id": trajectory.trajectory_id},
                )
            by_step[raw_step.step_id] = raw_step

        expected_ids = {s.step_id for s in trajectory.steps}
        missing = expected_ids - by_step.keys()
        extra = by_step.keys() - expected_ids
        if missing or extra:
            raise EvaluationError(
                "Judge step_id 与轨迹不一致",
                context={
                    "trajectory_id": trajectory.trajectory_id,
                    "missing_step_ids": sorted(missing),
                    "extra_step_ids": sorted(extra),
                },
            )

        # A judge can mistake the separately displayed final answer for another
        # trajectory step. Unknown ids must not change recency or aggregate scores.
        ordered_ids = sorted(expected_ids & by_step.keys())
        step_evals: list[StepEvaluation] = []
        for raw_step in (by_step[i] for i in ordered_ids):
            valid_dims = rubric.dimension_names
            actual_dims = [ds.dimension_name for ds in raw_step.dimension_scores]
            if Counter(actual_dims) != Counter(valid_dims):
                raise EvaluationError(
                    f"Step {raw_step.step_id} 的 Judge 维度与 Rubric 不一致",
                    context={
                        "trajectory_id": trajectory.trajectory_id,
                        "expected_dimensions": valid_dims,
                        "actual_dimensions": actual_dims,
                    },
                )
            dim_scores = [
                DimensionScore(
                    dimension_name=ds.dimension_name,
                    score=ds.score,
                    confidence=ds.confidence,
                    rationale=ds.rationale,
                )
                for ds in raw_step.dimension_scores
            ]
            step_evals.append(
                StepEvaluation(
                    step_id=raw_step.step_id,
                    dimension_scores=dim_scores,
                    step_quality_summary=raw_step.step_quality_summary,
                )
            )

        dim_globals, overall = self._aggregator.aggregate_steps(step_evals, rubric)

        return TrajectoryEvaluation(
            trajectory_id=trajectory.trajectory_id,
            task_id=trajectory.task_id,
            rubric_used=rubric,
            step_evaluations=step_evals,
            dimension_global_scores=dim_globals,
            global_score=overall,
        )

    async def evaluate(
        self,
        trajectory: Trajectory,
        rubric: DynamicRubric,
        *,
        temperature: float = 0.0,
        task_instruction: str = "",
        max_tokens: int | None = None,
    ) -> TrajectoryEvaluation:
        budget = max_tokens if max_tokens is not None else self._max_tokens
        step_chunks = [
            trajectory.steps[index : index + self._max_steps_per_request]
            for index in range(0, len(trajectory.steps), self._max_steps_per_request)
        ]
        combined_steps: list[_CompactStepEvalRaw] = []
        try:
            for chunk_index, steps in enumerate(step_chunks):
                chunk_trajectory = trajectory.model_copy(update={"steps": steps})
                messages = self._build_messages(
                    chunk_trajectory,
                    rubric,
                    task_instruction,
                    # Every chunk sees the same final answer. Otherwise longer
                    # trajectories are unfairly judged on answer-oriented rubric
                    # dimensions before the judge has seen their delivered answer.
                    final_answer_override=(
                        trajectory.final_answer or "[No final answer provided]"
                    ),
                )
                raw = await self._generate_valid_compact(
                    messages,
                    expected_step_ids=[step.step_id for step in steps],
                    rubric=rubric,
                    temperature=temperature,
                    max_tokens=budget,
                    label=(
                        f"{trajectory.trajectory_id} chunk "
                        f"{chunk_index + 1}/{len(step_chunks)}"
                    ),
                )
                combined_steps.extend(raw.step_evaluations)
        except Exception as exc:
            raise EvaluationError(
                f"Failed to evaluate trajectory {trajectory.trajectory_id} "
                f"chunk {chunk_index + 1}/{len(step_chunks)}: {exc}",
                context={
                    "trajectory_id": trajectory.trajectory_id,
                    "num_steps": len(trajectory.steps),
                    "chunk_index": chunk_index,
                    "chunk_count": len(step_chunks),
                },
            ) from exc

        raw = _EvaluationResponse(
            trajectory_id=trajectory.trajectory_id,
            task_id=trajectory.task_id,
            step_evaluations=[
                _StepEvalRaw(
                    step_id=step.step_id,
                    dimension_scores=[
                        _DimensionScoreRaw(
                            dimension_name=score.dimension_name,
                            score=score.score,
                            confidence=score.confidence,
                        )
                        for score in step.dimension_scores
                    ],
                )
                for step in combined_steps
            ],
        )
        result = self._convert_raw(raw, trajectory, rubric)

        # DPO records contain final-answer text rather than the full trajectory.
        # Score that text independently so preference labels can use a score that
        # measures the actual chosen/rejected payload instead of process length.
        answer_text = trajectory.final_answer or "[No final answer provided]"
        answer_trajectory = Trajectory(
            trajectory_id=f"{trajectory.trajectory_id}::final-answer",
            task_id=trajectory.task_id,
            steps=[
                TrajectoryStep(
                    step_id=0,
                    action="final_answer",
                    action_input={},
                    observation=answer_text,
                )
            ],
            final_answer=answer_text,
        )
        try:
            answer_raw = await self._generate_valid_compact(
                self._build_messages(
                    answer_trajectory,
                    rubric,
                    task_instruction,
                    final_answer_override=(
                        "[The step observation above is the final answer. "
                        "Evaluate that answer only.]"
                    ),
                ),
                expected_step_ids=[0],
                rubric=rubric,
                temperature=temperature,
                max_tokens=budget,
                label=f"{trajectory.trajectory_id} final answer",
            )
            answer_full_raw = _EvaluationResponse(
                trajectory_id=answer_trajectory.trajectory_id,
                task_id=answer_trajectory.task_id,
                step_evaluations=[
                    _StepEvalRaw(
                        step_id=step.step_id,
                        dimension_scores=[
                            _DimensionScoreRaw(
                                dimension_name=score.dimension_name,
                                score=score.score,
                                confidence=score.confidence,
                            )
                            for score in step.dimension_scores
                        ],
                    )
                    for step in answer_raw.step_evaluations
                ],
            )
            answer_evaluation = self._convert_raw(
                answer_full_raw,
                answer_trajectory,
                rubric,
            )
        except Exception as exc:
            raise EvaluationError(
                f"Failed to evaluate final answer for {trajectory.trajectory_id}: {exc}",
                context={"trajectory_id": trajectory.trajectory_id},
            ) from exc

        result.metadata.update(
            {
                "final_answer_score": answer_evaluation.global_score,
                "final_answer_dimension_scores": (
                    answer_evaluation.dimension_global_scores
                ),
                "judge_output_mode": "compact",
                "max_steps_per_request": self._max_steps_per_request,
            }
        )

        logger.info(
            "Evaluated trajectory %s: global_score=%.3f (%d steps, %d dimensions)",
            trajectory.trajectory_id,
            result.global_score,
            len(result.step_evaluations),
            len(rubric.dimensions),
        )
        return result

    async def evaluate_batch(
        self,
        trajectories: list[Trajectory],
        rubric: DynamicRubric,
        *,
        temperature: float = 0.0,
        task_instruction: str = "",
        max_tokens: int | None = None,
        max_concurrent: int | None = None,
    ) -> list[TrajectoryEvaluation]:
        """Evaluate multiple trajectories concurrently with bounded parallelism."""
        budget = max_tokens if max_tokens is not None else self._max_tokens
        conc = (
            max(1, max_concurrent) if max_concurrent is not None else self._default_max_concurrent
        )
        sem = asyncio.Semaphore(conc)

        async def _eval_one(traj: Trajectory) -> TrajectoryEvaluation:
            async with sem:
                return await self.evaluate(
                    traj,
                    rubric,
                    temperature=temperature,
                    task_instruction=task_instruction,
                    max_tokens=budget,
                )

        results = await asyncio.gather(
            *[_eval_one(t) for t in trajectories],
            return_exceptions=True,
        )
        # Do not let unfinished judge calls leak into the next task when one
        # concurrent evaluation fails.  gather(return_exceptions=True) waits
        # for every request in this batch to finish before propagating failure.
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise failures[0]
        return [
            result
            for result in results
            if isinstance(result, TrajectoryEvaluation)
        ]
