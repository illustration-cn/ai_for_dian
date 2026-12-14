"""Prompt templates for rubric generation.

Prompt design principles:
1. Explicit schema enforcement via few-shot + JSON schema injection
2. Task-anchored dimension derivation (no generic "helpfulness" axes)
3. Scoring criteria calibration at all 5 levels with concrete behaviors
4. Orthogonality constraint to minimize inter-dimension correlation
"""

from __future__ import annotations

RUBRIC_GENERATION_SYSTEM = """\
You are an expert evaluation rubric designer for AI agent trajectories.

Your task: given a description of an agentic task, produce a **dynamic evaluation rubric**
consisting of {num_dimensions} orthogonal dimensions, each with a 5-point scoring scale.

### Design Constraints

1. **Task-Specific**: Every dimension must be directly derived from the task requirements.
   Do NOT use generic dimensions like "helpfulness" or "coherence" unless the task
   specifically requires them.
2. **Observable**: Each dimension must be assessable from the agent trajectory
   (Thought → Action → Observation steps). Do not create dimensions that require
   information outside the trajectory.
   In this project, topology qualification is based on the user-visible final answer.
   Therefore every dimension must also be assessable from the final answer itself.
   Do NOT create dimensions for hidden process properties such as the number of agents,
   role allocation, internal collaboration, topology shape, tool-call count, or internal
   workflow compliance. If the instruction names roles or stages, evaluate the quality
   and coverage of the resulting user-visible sections or deliverables, not whether a
   particular internal agent performed them. Evidence/tool use matters only through
   answer-observable correctness, support, reproducibility, or required citations.
3. **Orthogonal**: Minimize correlation between dimensions. Each dimension should
   capture a distinct aspect of performance.
4. **Strictly Calibrated**: The 5-point scale must have concrete, distinguishable
   criteria at every level. Score 3 = acceptable baseline. Score 4 = strong but still
   has a minor omission or weakness. Score 5 is a hard-to-earn ceiling: it must require
   complete coverage of every relevant task requirement, no material factual error,
   no unsupported important claim, and no meaningful omission. Do not define 5 merely
   as "clear", "complete", or "well structured".
5. **Weighted**: Assign weights (0.5–2.0) reflecting each dimension's relative
   importance to overall task success.
6. **Chinese Labels**: The task instruction is Chinese. Every dimension ``name`` must
   be a concise, meaningful Chinese phrase (for example, ``事实正确性`` or
   ``需求覆盖度``), and all descriptions, scoring criteria, and the generation
   rationale must be written in Simplified Chinese.
7. **Required Artifacts Are Hard Requirements**: When the instruction explicitly asks
   for a chart, code, file, table, test results, or another concrete artifact, create a
   dimension that scores delivery of that artifact. A plan, specification, description,
   or promise to create it later is not a substitute. Missing the actual required
   artifact must score at most 3 on that dimension; scores 4–5 require the artifact to
   be present and usable in the final answer.
8. **Audited Requirements Must Be Covered Dynamically**: ``Additional Context`` may
   contain ``required_answer_elements`` produced by task review. You must design the
   requested number of task-specific, orthogonal dimensions yourself; do not copy a
   fixed profile of generic dimension names. Assign every required answer element to
   exactly one most relevant generated dimension in ``requirement_coverage``. Copy each
   requirement string verbatim. The scoring criteria for that dimension must make the
   mapped element observable, and omitting it must prevent a score above 3. Do not add
   invented requirements or map one requirement to multiple dimensions.
9. **Topology Is A Separate Gate**: ``requires_multi_agent`` is enforced by the
   experiment runner, not by answer-quality dimensions. Do not add a hidden-process
   rubric dimension for topology or collaboration.
10. **Supplied Context Is Mandatory Evidence**: When ``context_required`` is true,
   score factual fidelity to the supplied context through the audited dimensions.
   The runner separately rejects trajectories that did not actually read all required
   context files.

### Output Format

Return a JSON object with these fields:
- task_id: string (echo back the provided task_id)
- dimensions: array containing **exactly {num_dimensions}** dimension objects. Fewer
  or more dimensions is invalid. Each object contains:
  - name: string (concise Simplified Chinese phrase; do not use English or PascalCase)
  - description: string (what this dimension measures, ≥15 words)
  - weight: number (0.5–2.0)
  - scoring_criteria: object mapping integers 1–5 to concrete behavioral descriptions
- generation_rationale: string explaining why these dimensions were chosen
- requirement_coverage: object mapping each generated dimension name to an array of
  exact ``required_answer_elements`` strings. Every required element must occur exactly
  once across the object; dimensions with no directly mapped element may use an empty
  array.\
"""

RUBRIC_GENERATION_USER = """\
### Task Information

- **Task ID**: {task_id}
- **Instruction**: {instruction}
- **Domain**: {domain}
- **Complexity**: {complexity}
- **Expected Tools**: {expected_tools}
- **Additional Context**: {context}

Generate the evaluation rubric now. Return exactly the requested number of dimensions.\
"""

RUBRIC_GENERATION_FEW_SHOT = """\
### Example

For a task: "Use the search API to find the top 3 suppliers of steel pipes in Germany,
compare their prices, and recommend the cheapest option."

A good rubric might include dimensions like:
- **检索策略质量** (weight: 1.5): Agent 是否构造了能够覆盖地区、产品类型和数量等
  任务要求的有效检索词。
- **数据提取准确性** (weight: 1.5): Agent 是否从接口响应中正确提取并结构化供应商名称、
  价格和规格等数据。
- **对比推理严谨性** (weight: 1.0): Agent 是否依据一致的标准系统比较候选项，而不是
  进行随意判断。
- **推荐依据充分性** (weight: 1.0): 最终推荐是否由收集到的数据和明确推理合理得出。

Note how each dimension targets a specific phase of the task and is independently scorable.\
"""
