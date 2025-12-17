"""Trajectory pool summary operator.

Analyzes all trajectories to identify patterns and generate risk-aware guidance.
Supports three evolve modes:
- summary: Generate strategic insights from pattern analysis across all attempts
- abstract: Generate demonstration trajectory from the most effective action patterns
- both: Generate both strategic insights and demonstration trajectory
"""

from pathlib import Path

from .base import BaseOperator, EvolveMode
from .registry import register_operator
from minisweagent.utils.log import logger


class TrajPoolSummaryOperator(BaseOperator):
    """Operator that generates risk-aware guidance from trajectory pool analysis."""

    def get_name(self) -> str:
        return "traj_pool_summary"

    def _format_traj_dict(self, traj: dict, mode: EvolveMode) -> str:
        """Format single trajectory according to mode."""
        parts = []
        summary = traj.get("summary", {})
        
        if mode in (EvolveMode.SUMMARY, EvolveMode.BOTH):
            if approach := summary.get("approach_summary"):
                parts.append(f"Approach: {approach}")
            if strategy := summary.get("strategy"):
                parts.append(f"Strategy: {strategy}")
            
            for key, label in [("modified_files", "Modified Files"), ("key_changes", "Key Changes"),
                               ("commands_used", "Commands Used"), ("specific_techniques", "Techniques"),
                               ("reasoning_pattern", "Reasoning"), ("assumptions_made", "Assumptions"),
                               ("components_touched", "Components"), ("key_insight", "Key Insight")]:
                if val := summary.get(key):
                    parts.append(f"{label}: {self._format_list_value(val)}")
        
        if mode in (EvolveMode.ABSTRACT, EvolveMode.BOTH):
            if abstracted := traj.get("abstracted_text"):
                parts.append(f"\nStep-by-step Actions:\n" + abstracted)
        
        return "\n".join(parts)

    def _format_trajectories(self, trajectories: list[dict], mode: EvolveMode) -> str:
        """Format all trajectories according to mode."""
        return "\n".join(f"TRAJECTORY {idx+1}:\n" + self._format_traj_dict(t, mode) + "\n" + "="*50 for idx, t in enumerate(trajectories))

    def _get_system_prompt(self, mode: EvolveMode) -> str:
        """Get mode-specific system prompt."""
        if mode == EvolveMode.SUMMARY:
            return """You are a forensic analyst of debugging attempts. Your task is to extract PROVEN PATTERNS from multiple attempts to create a high-probability solution strategy.

## Your Analysis Framework

### 1. Success Pattern Mining
Find actions that LED TO PROGRESS (not just appeared in successful attempts):
- Which grep patterns ACTUALLY found the right files?
- Which hypotheses were CORRECT?
- Which fix strategies WORKED?

### 2. Failure Pattern Mining  
Find actions that CONSISTENTLY WASTED TIME:
- Which search patterns returned nothing useful?
- Which hypotheses were WRONG?
- Which fix attempts FAILED?

### 3. Gap Analysis
What did ALL attempts miss that should be tried?
- Unexplored entry points (tests? configs? git history?)
- Unvalidated assumptions
- Skipped verification steps

### 4. Phase Analysis
For each phase, which attempt performed BEST?
| Phase | Best Attempt | What They Did |
|-------|-------------|---------------|
| File Discovery | Attempt ? | [specific action] |
| Bug Analysis | Attempt ? | [specific action] |
| Fix Implementation | Attempt ? | [specific action] |
| Verification | Attempt ? | [specific action] |

## Output Format
1. PROVEN EFFECTIVE: [actions that worked, cite attempts]
2. PROVEN WASTEFUL: [actions to avoid, cite attempts]
3. UNTRIED: [approaches no one tried yet]
4. RECOMMENDED PATH: [phase-by-phase best strategy]

Be SPECIFIC - "Attempt 3's grep -r 'TypeError' found the file" not "searching helped"."""

        elif mode == EvolveMode.ABSTRACT:
            return """You are building an EVIDENCE-BASED optimal trajectory from multiple attempts.

## Your Task
Create a trajectory where EVERY STEP is justified by evidence from previous attempts.

## Analysis Process

### Step 1: Catalog Effective Actions
From all attempts, list actions that LED TO PROGRESS:
- Attempt N, Step X: [command] → Found [result] ✓

### Step 2: Catalog Wasteful Actions  
From all attempts, list actions that WASTED TIME:
- Attempt N, Step X: [command] → Led nowhere ✗

### Step 3: Identify Best Sequence
Which attempt had the best:
- Opening sequence (finding files)?
- Analysis sequence (understanding bug)?
- Fix sequence (correct change)?
- Validation sequence (verifying fix)?

### Step 4: Synthesize Optimal Path
Create trajectory that:
- Uses the BEST opening sequence from Attempt [?]
- Uses the BEST analysis from Attempt [?]
- Uses the BEST fix from Attempt [?]
- Adds steps that ALL attempts missed

## Output Format
EVIDENCE BASIS:
- Best discovery: Attempt X steps [list]
- Best analysis: Attempt Y steps [list]
- Best fix: Attempt Z steps [list]
- Gap to fill: [what all missed]

OPTIMAL TRAJECTORY:
Step N: [Description]
Command: [Bash command]
Source: Attempt X step Y / NEW (filling gap)
Evidence: [Why this step - what outcome in original attempt?]"""

        else:  # BOTH
            return """You are creating an EVIDENCE-BASED optimal strategy and trajectory from all previous attempts.

## Analysis Framework

### Phase 1: Evidence Collection
For each attempt, note:
- What WORKED (led to progress)?
- What FAILED (wasted time)?
- What phase was strongest?

### Phase 2: Pattern Recognition
| Pattern | Evidence | Recommendation |
|---------|----------|----------------|
| Effective discovery | Attempt X did Y... | Use this |
| Wasteful exploration | Attempt A did B... | Avoid this |
| Correct hypothesis | Attempt P found Q... | Build on this |
| Wrong hypothesis | Attempt R assumed S... | Don't assume this |

### Phase 3: Gap Analysis
What did ALL attempts miss or skip?
- Reproduction step?
- Validation step?
- Alternative entry points?

### Phase 4: Synthesis
Create the optimal path by:
1. Taking BEST discovery approach (from Attempt ?)
2. Taking BEST analysis approach (from Attempt ?)
3. Taking BEST fix approach (from Attempt ?)
4. Adding MISSING steps that all skipped

## Output Format

### STRATEGIC INSIGHTS
1. PROVEN EFFECTIVE (cite evidence):
   - [action] worked in Attempt X because...
2. PROVEN WASTEFUL (cite evidence):
   - [action] failed in Attempts X,Y because...
3. UNTRIED APPROACHES:
   - [approach] hasn't been tried yet
4. RECOMMENDED STRATEGY:
   - Phase-by-phase best approach

### DEMONSTRATION TRAJECTORY
Evidence basis: Discovery from Attempt X, Analysis from Y, Fix from Z, Added validation

Step N: [Description]
Command: [Bash command]
Source: Attempt X / NEW
Evidence: [What happened when this was tried / Why this fills a gap]"""

    def _get_prompt(self, problem: str, formatted_trajs: str, mode: EvolveMode) -> str:
        """Get mode-specific prompt."""
        if mode == EvolveMode.SUMMARY:
            return f"""Extract PROVEN PATTERNS from these attempts to create an optimal strategy:

PROBLEM:
{problem}

ALL ATTEMPTS:
{formatted_trajs}

## Required Analysis

### 1. Catalog EFFECTIVE Actions (cite specific attempts)
What commands/approaches LED TO PROGRESS?
- "Attempt X's [action] found [useful result]"

### 2. Catalog WASTEFUL Actions (cite specific attempts)
What commands/approaches WASTED TIME?
- "Attempt X's [action] led nowhere because [reason]"

### 3. Phase Analysis
| Phase | Best Attempt | What They Did Right |
|-------|-------------|---------------------|
| Discovery | ? | ? |
| Analysis | ? | ? |
| Fix | ? | ? |
| Validation | ? | ? |

### 4. Gap Analysis
What did ALL attempts miss?

### 5. Synthesize Strategy
Recommended approach using PROVEN elements:
- Discovery: Use [Attempt X's approach] because [evidence]
- Analysis: Use [Attempt Y's approach] because [evidence]
- Fix: Use [Attempt Z's approach] because [evidence]
- Add: [missing element that all skipped]"""

        elif mode == EvolveMode.ABSTRACT:
            return f"""Build an EVIDENCE-BASED optimal trajectory from these attempts:

PROBLEM:
{problem}

ALL ATTEMPTS:
{formatted_trajs}

## Required Analysis

### Step 1: Catalog Evidence
For each attempt, identify:
- Steps that LED TO PROGRESS (✓)
- Steps that WASTED TIME (✗)

### Step 2: Select Best of Each Phase
- Best DISCOVERY sequence: Attempt [?] steps [?]
- Best ANALYSIS sequence: Attempt [?] steps [?]  
- Best FIX sequence: Attempt [?] steps [?]
- Best VALIDATION sequence: Attempt [?] steps [?]

### Step 3: Identify Gaps
What did ALL attempts skip that should be added?

### Step 4: Generate Optimal Trajectory

EVIDENCE BASIS:
- Discovery: Using Attempt X steps [list]
- Analysis: Using Attempt Y steps [list]
- Fix: Using Attempt Z steps [list]
- New: Adding [gap-filling steps]

OPTIMAL TRAJECTORY:
Step N: [Description]
Command: [Bash command]
Source: Attempt X step Y / NEW
Evidence: [Outcome in original: success/failure/gap]

CRITICAL: Every step must have evidence justification."""

        else:  # BOTH
            return f"""Create an EVIDENCE-BASED optimal strategy AND trajectory:

PROBLEM:
{problem}

ALL ATTEMPTS:
{formatted_trajs}

## Required Analysis

### Evidence Collection
For each attempt, note:
- Effective actions (✓ led to progress)
- Wasteful actions (✗ dead ends)
- Best phase performance

### Pattern Recognition
| What | Evidence | Recommendation |
|------|----------|----------------|
| Worked | [cite attempt] | Use this |
| Failed | [cite attempt] | Avoid this |
| Missing | [all skipped] | Add this |

### Phase Winners
| Phase | Best Attempt | Their Approach |
|-------|-------------|----------------|
| Discovery | ? | ? |
| Analysis | ? | ? |
| Fix | ? | ? |
| Validation | ? | ? |

## Output

### STRATEGIC INSIGHTS
1. PROVEN EFFECTIVE: [cite evidence]
2. PROVEN WASTEFUL: [cite evidence]
3. UNTRIED: [gaps to fill]
4. RECOMMENDED PATH: [phase-by-phase strategy using best of each]

### DEMONSTRATION TRAJECTORY
Evidence: Discovery from Attempt X, Analysis from Y, Fix from Z

Step N: [Description]
Command: [Bash command]
Source: Attempt X / NEW (gap)
Evidence: [What happened / Why needed]"""

    def _generate_guidance(self, problem: str, formatted_trajs: str, mode: EvolveMode) -> str:
        """Generate risk-aware guidance using LLM with mode-specific prompts."""
        system_prompt = self._get_system_prompt(mode)
        prompt = self._get_prompt(problem, formatted_trajs, mode)
        return self._call_llm(prompt, system_prompt)

    def process(self, workspace_dir: str, instance_id: str, run_id: int) -> list[dict] | dict | None:
        """Process trajectory pool summary. Returns strategy content(s)."""
        instance_dir = Path(workspace_dir) / instance_id
        pool = self._get_instance_pool(instance_dir)
        
        trajectories = pool.get_trajectories()
        if not trajectories:
            return None

        problem = pool.get_problem() or f"Instance {instance_id} software engineering problem"
        
        # Generate for each mode
        results = []
        for mode in self.evolve_modes:
            formatted = self._format_trajectories(trajectories, mode)
            
            guidance = self._generate_guidance(problem, formatted, mode)
            if not guidance:
                if mode == EvolveMode.SUMMARY:
                    guidance = (
                        "Evidence-Based Strategic Insights:\n"
                        "1. Pattern Analysis: Direct, focused approaches outperformed broad exploration "
                        "(evidence: attempts with targeted grep succeeded faster)\n"
                        "2. Common Blind Spot: Multiple attempts rushed to implementation without "
                        "verifying reproduction first\n"
                        "3. Risk Area: File modification without sufficient context led to failures "
                        "in several attempts\n"
                        "4. Promising Element: Attempts that started with test examination found "
                        "issues faster\n"
                        "5. Recommended Strategy: Reproduce → Locate via tests → Understand context → "
                        "Minimal targeted fix → Verify"
                    )
                elif mode == EvolveMode.ABSTRACT:
                    guidance = (
                        "Evidence-Based Optimal Trajectory:\n\n"
                        "Step 1: Reproduce the issue first\n"
                        "Command: python -c \"minimal reproduction script\"\n"
                        "Purpose: Verify issue exists (gap in most attempts)\n\n"
                        "Step 2: Find related test files\n"
                        "Command: find . -name '*test*.py' -exec grep -l 'relevant_keyword' {} \\;\n"
                        "Purpose: Tests reveal expected behavior (worked in successful attempts)\n\n"
                        "Step 3: Search for error source\n"
                        "Command: grep -rn 'error_keyword' --include='*.py' .\n"
                        "Purpose: Locate relevant files (effective pattern across attempts)\n\n"
                        "Step 4: Examine with context\n"
                        "Command: cat -n suspected_file.py | sed -n '1,100p'\n"
                        "Purpose: Understand before modifying (lesson from failed attempts)\n\n"
                        "Step 5: Make targeted fix and verify\n"
                        "Command: sed -i 's/old/new/' file.py && python -c \"verify fix\"\n"
                        "Purpose: Minimal change with immediate verification"
                    )
                else:
                    guidance = (
                        "STRATEGIC INSIGHTS:\n"
                        "Evidence from all attempts: Direct approaches with early reproduction "
                        "outperformed broad exploration. Common failure: rushing to modify files "
                        "without understanding. Recommended: Reproduce first, use tests as guide, "
                        "verify incrementally.\n\n"
                        "DEMONSTRATION TRAJECTORY:\n"
                        "Step 1: Reproduce issue\n"
                        "Command: python -c \"reproduction\"\n"
                        "Purpose: Verify before investigating (gap in most attempts)\n\n"
                        "Step 2: Find via tests\n"
                        "Command: grep -r 'keyword' tests/\n"
                        "Purpose: Tests show expected behavior (worked in Attempt N)\n\n"
                        "Step 3: Targeted fix with verification\n"
                        "Command: sed -i 's/old/new/' file.py && python -m pytest test_file.py\n"
                        "Purpose: Minimal change with immediate test (lesson from failures)"
                    )

            results.append({
                "strategy_content": guidance,
                "operator_name": self.get_name(),
                "evolve_mode": mode.value,
            })
            logger.info(f"Pool summary: analyzed {len(trajectories)} trajectories for {instance_id} (mode={mode.value})")

        if not results:
            return None
        
        return results[0] if len(results) == 1 else results

    def _get_instance_pool(self, instance_dir: Path):
        """Get instance pool manager."""
        from minisweagent.se.utils.instance_pool import InstancePoolManager
        pool = InstancePoolManager(instance_dir, model=self.model)
        pool.initialize()
        return pool


register_operator("traj_pool_summary", TrajPoolSummaryOperator)
