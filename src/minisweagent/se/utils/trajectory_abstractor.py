"""Trajectory abstractor for SE framework.

Provides trajectory compression using LLM summarization with fallback to rule-based extraction.
Outputs abstracted trajectory text with token count comparison.
"""

import json
import re
from pathlib import Path

from minisweagent.utils.log import logger


def estimate_tokens(text: str) -> int:
    """Estimate token count (roughly 4 chars per token for English/code)."""
    return len(text) // 4


class TrajectoryAbstractor:
    """Abstracts trajectories for efficient storage and analysis."""

    def __init__(self, model=None):
        self.model = model

    def _truncate_middle(
        self, text: str, max_length: int = 200, first_pct: float = 0.6, last_pct: float = 0.3
    ) -> str:
        """Truncate text by keeping beginning and end portions.
        
        Args:
            text: Text to truncate
            max_length: Max length before truncation triggers
            first_pct: Percentage of max_length to keep from start (default 60%)
            last_pct: Percentage of max_length to keep from end (default 30%)
        """
        if not text or len(text) <= max_length:
            return text
        first_len = int(max_length * first_pct)
        last_len = int(max_length * last_pct)
        return f"{text[:first_len]}...[truncated]...{text[-last_len:]}"

    def _call_llm(self, prompt: str, system_prompt: str = "") -> str:
        """Call LLM API."""
        if not self.model:
            return ""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            response = self.model.query(messages)
            return response.get("content", "")
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return ""

    # ===== Step extraction =====

    def _extract_steps_from_messages(self, messages: list) -> list[dict]:
        """Extract raw steps from trajectory messages."""
        steps = []
        step_num = 0
        
        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            if role == "assistant":
                step_num += 1
                # Extract thought
                thought_match = re.search(r"THOUGHT:\s*(.*?)(?=```|$)", content, re.DOTALL | re.IGNORECASE)
                thought = thought_match.group(1).strip() if thought_match else ""
                
                # Extract action (bash command)
                action_match = re.search(r"```bash\s*\n(.*?)\n```", content, re.DOTALL)
                action = action_match.group(1).strip() if action_match else ""
                
                # Find corresponding result (next user message)
                result_content = ""
                if i + 1 < len(messages) and messages[i + 1].get("role") == "user":
                    result_content = messages[i + 1].get("content", "")
                
                if action:  # Only add if there's an action
                    steps.append({
                        "step": step_num,
                        "thought_raw": thought,
                        "action": action,
                        "result_raw": result_content,
                    })
        
        return steps

    def _compress_trajectory_batch(self, steps: list[dict], batch_size: int = 10) -> list[dict]:
        """Compress all steps using batched LLM calls for efficiency.
        
        Args:
            steps: List of raw steps to compress
            batch_size: Number of steps per LLM call (default 10 for balance of context and efficiency)
        """
        if not steps:
            return []
        
        if not self.model:
            return [self._fallback_compress_step(s) for s in steps]
        
        system_prompt = """You are analyzing a software engineering agent's problem-solving trajectory.
Your goal is to extract the STRATEGIC DECISION POINTS - the key choices that determined success or failure.

## Your Task: Extract Decision-Oriented Steps
For each step, identify:
- INTENT: The strategic goal (not just "run command", but WHY - what hypothesis is being tested?)
- ACTION: The concrete command (keep file paths, patterns)
- RESULT: What was learned or achieved that informed next steps

## Focus on DECISION POINTS
Prioritize extracting these strategic moments:

1. **Problem Localization Decisions**
   - How did agent decide WHERE to look? (grep pattern choice, file selection)
   - What hypotheses guided the search?
   - Example INTENT: "Locate error source by searching for exception class name"

2. **Hypothesis Formation**
   - When did agent form a theory about the bug?
   - What evidence led to this hypothesis?
   - Example INTENT: "Verify hypothesis that None return causes TypeError in sorting"

3. **Solution Strategy Choices**
   - Direct fix vs. comprehensive refactor?
   - Minimal change vs. defensive coding?
   - Example INTENT: "Apply minimal fix by adding None check rather than rewriting function"

4. **Verification Decisions**
   - How did agent validate the fix?
   - What test approach was chosen?
   - Example INTENT: "Verify fix by running reproduction script from issue"

5. **Pivots and Course Corrections**
   - When did agent change approach after failure?
   - What triggered the pivot?
   - Example INTENT: "Previous grep found nothing; switching to git blame to trace history"

## Result Format Guidelines
For RESULT, capture the STRATEGIC OUTCOME:
- Discovery: "Found function X is the likely source (line 45 throws TypeError)"
- Confirmation: "Hypothesis confirmed - None returned when key missing"
- Failure: "Dead end - no matches in test files, need different approach"
- Success: "Fix applied and test passes"

## Anti-patterns to AVOID
- Generic intents: "Run grep command" → Better: "Search for error class to locate bug origin"
- Missing context: "Modified file" → Better: "Fixed None comparison by providing default value 0"
- Ignoring failures: Always note what was learned from failed attempts

Be concise but preserve decision rationale and strategic insights."""

        all_compressed = []
        
        # Process in batches
        for batch_start in range(0, len(steps), batch_size):
            batch = steps[batch_start:batch_start + batch_size]
            
            steps_text = ""
            for s in batch:
                steps_text += f"""
---STEP {s['step']}---
THOUGHT: {s['thought_raw']}
ACTION: {s['action']}
RESULT: {s['result_raw']}
"""

            prompt = f"""Analyze these trajectory steps and extract the strategic decision points:
{steps_text}

For each step, extract the decision-oriented insight:
STEP N:
INTENT: [Strategic goal - what hypothesis/decision is being made?]
ACTION: [The command with key file paths/patterns]
RESULT: [Strategic outcome - what was learned that informs next steps?]
"""

            response = self._call_llm(prompt, system_prompt)
            
            if response:
                for s in batch:
                    step_pattern = rf"STEP {s['step']}[:\s]*.*?INTENT:\s*(.+?)ACTION:\s*(.+?)RESULT:\s*(.+?)(?=STEP \d+|$)"
                    match = re.search(step_pattern, response, re.DOTALL | re.IGNORECASE)
                    
                    if match:
                        all_compressed.append({
                            "step": s["step"],
                            "intent": match.group(1).strip(),
                            "action": match.group(2).strip(),
                            "result": match.group(3).strip(),
                        })
                    else:
                        all_compressed.append(self._fallback_compress_step(s))
            else:
                # Fallback for this batch if LLM fails
                all_compressed.extend([self._fallback_compress_step(s) for s in batch])
        
        return all_compressed

    # ===== Fallback rule-based extraction =====

    def _fallback_intent(self, step: dict) -> str:
        """Extract intent using rules."""
        thought = step.get("thought_raw", "").strip()
        if thought:
            return self._truncate_middle(thought, max_length=300)
        return "Executing command"

    def _fallback_result(self, step: dict) -> str:
        """Extract result summary using rules."""
        content = step.get("result_raw", "")
        action = step.get("action", "")
        
        # Check return code
        rc_match = re.search(r"<returncode>(\d+)</returncode>", content)
        rc = rc_match.group(1) if rc_match else "?"
        
        # Extract output
        output_match = re.search(r"<output>(.*?)</output>", content, re.DOTALL)
        output = output_match.group(1).strip() if output_match else ""
        
        # Check for warning (truncated output)
        has_warning = "<warning>" in content
        
        result_parts = []
        
        # Get first word of command
        cmd = action.split()[0] if action else ""
        
        # Handle submission command
        if "echo COMPLETE" in action or "COMPLETE_TASK" in action:
            if "diff --git" in output:
                return "task submitted with patch"
            return "task submitted (no patch)"
        
        # Handle file editing commands (often have empty output on success)
        if cmd == "sed":
            if rc == "0":
                # Extract modification details from the sed command
                # Pattern: sed -i 's/old/new/g' file or sed -i 'Ns/old/new/' file
                file_match = re.search(r"sed\s+.*?\s+(\S+\.(?:py|js|ts|go|rb|java|c|cpp|h|rs|sh|yaml|yml|json|toml|cfg|ini|txt|md))(?:\s|$)", action)
                sub_match = re.search(r"s[/|](.{0,30})[/|](.{0,30})[/|]", action)
                line_match = re.search(r"'(\d+)(?:,(\d+))?s?[/|]", action)
                
                filename = file_match.group(1) if file_match else "file"
                if sub_match:
                    old_pat = sub_match.group(1)[:20] + ("..." if len(sub_match.group(1)) > 20 else "")
                    new_pat = sub_match.group(2)[:20] + ("..." if len(sub_match.group(2)) > 20 else "")
                    if line_match:
                        lines = f"L{line_match.group(1)}" + (f"-{line_match.group(2)}" if line_match.group(2) else "")
                        return f"modified {filename} ({lines}): '{old_pat}' → '{new_pat}'"
                    return f"modified {filename}: '{old_pat}' → '{new_pat}'"
                return f"modified {filename}"
            return f"modification failed (rc={rc})"
        
        if cmd == "cat" and "<<" in action:  # heredoc file creation
            file_match = re.search(r">\s*(\S+)", action)
            filename = file_match.group(1) if file_match else "file"
            # Estimate content size
            lines_in_content = action.count("\n")
            if lines_in_content > 5:
                return f"created {filename} ({lines_in_content} lines)"
            return f"created {filename}"
        
        if cmd == "git":
            subcmd = action.split()[1] if len(action.split()) > 1 else ""
            if subcmd == "checkout":
                if "Updated" in output:
                    return "git checkout successful"
                return f"git checkout (rc={rc})"
            elif subcmd == "add":
                return "staged changes"
            elif subcmd == "diff":
                if output:
                    lines = len([l for l in output.split("\n") if l.startswith("+") or l.startswith("-")])
                    return f"diff: {lines} changed lines"
                return "no diff output"
        
        if cmd == "python" or cmd == "python3":
            # Python script execution
            script_match = re.search(r"python3?\s+(\S+\.py)", action)
            script_name = script_match.group(1) if script_match else "script"
            if rc == "0":
                if "error" in output.lower() or "exception" in output.lower():
                    return f"ran {script_name}: runtime error in output"
                if output:
                    lines = output.count("\n") + 1
                    return f"ran {script_name}: {lines} lines output"
                return f"ran {script_name}: success (no output)"
            error_line = ""
            for line in output.split("\n"):
                if "error" in line.lower() or "exception" in line.lower():
                    error_line = line.strip()[:50]
                    break
            return f"ran {script_name}: failed - {error_line}" if error_line else f"ran {script_name}: failed (rc={rc})"
        
        # Handle empty output cases
        if not output:
            if rc == "0":
                return "executed successfully (no output)"
            return f"failed (rc={rc}, no output)"
        
        # Handle commands with output
        if cmd in ["ls"]:
            lines = [l for l in output.split("\n") if l.strip() and not l.startswith("total")]
            files = [l.split()[-1] for l in lines[:5] if l.split()]
            if files:
                suffix = f" (+{len(lines)-5} more)" if len(lines) > 5 else ""
                return f"listed: {', '.join(files)}{suffix}"
            return f"showed {len(lines)} items"
        
        if cmd in ["cat", "head", "tail", "nl"]:
            lines = output.count("\n") + 1
            suffix = " (truncated)" if has_warning else ""
            return f"showed {lines} lines{suffix}"
        
        if cmd == "grep":
            matches = len([l for l in output.split("\n") if l.strip()])
            if matches == 0 and rc == "1":
                return "no matches found"
            return f"found {matches} matches"
        
        if cmd == "find":
            files = [l for l in output.split("\n") if l.strip()]
            if files:
                sample = files[:3]
                suffix = f" (+{len(files)-3} more)" if len(files) > 3 else ""
                return f"found: {', '.join(sample)}{suffix}"
            return "no files found"
        
        # Check for errors in output
        if "error" in output.lower() or "traceback" in output.lower():
            error_line = ""
            for line in output.split("\n"):
                if "error" in line.lower():
                    error_line = line.strip()[:60]
                    break
            return f"error: {error_line}" if error_line else "error occurred"
        
        # Generic case: show first meaningful line
        first_line = output.split("\n")[0][:80] if output else ""
        if first_line:
            suffix = "..." if len(output.split("\n")[0]) > 80 or has_warning else ""
            return f"{first_line}{suffix}"
        
        return f"rc={rc}"

    def _fallback_compress_step(self, step: dict) -> dict:
        """Compress step using rules only."""
        summary = self._fallback_result(step)
        
        # Extract raw output and append truncated version after summary
        content = step.get("result_raw", "")
        output_match = re.search(r"<output>(.*?)</output>", content, re.DOTALL)
        raw_output = output_match.group(1).strip() if output_match else ""
        
        if raw_output and len(raw_output) > 200:
            truncated_raw = self._truncate_middle(raw_output, max_length=350)
            result = f"{summary}\n---\n{truncated_raw}"
        else:
            result = summary
        
        return {
            "step": step["step"],
            "intent": self._fallback_intent(step),
            "action": self._truncate_middle(step["action"], max_length=150),
            "result": result,
        }

    # ===== Main interface =====

    def format_compressed_trajectory(self, compressed_steps: list[dict]) -> str:
        """Format compressed steps into readable text."""
        if not compressed_steps:
            return "No steps recorded"
        
        lines = []
        for s in compressed_steps:
            lines.append(f"[Step {s['step']}]")
            lines.append(f"  INTENT: {s['intent']}")
            lines.append(f"  ACTION: {s['action']}")
            lines.append(f"  RESULT: {s['result']}")
        
        return "\n".join(lines)

    def abstract_trajectory(self, traj_file: Path, use_llm: bool = True) -> dict:
        """Abstract trajectory into compressed format.
        
        Args:
            traj_file: Path to .traj.json file
            use_llm: Whether to use LLM for compression (falls back to rules if False or LLM unavailable)
            
        Returns:
            Dict with 'abstracted_text', 'original_tokens', 'abstracted_tokens', 'compression_ratio'
        """
        try:
            traj_data = json.loads(traj_file.read_text())
            messages = traj_data.get("messages") or traj_data.get("history", [])
            
            # Calculate original token count (excluding system message)
            original_content = ""
            for msg in messages:
                if msg.get("role") != "system":
                    original_content += msg.get("content", "")
            original_tokens = estimate_tokens(original_content)
            
            # Extract raw steps
            raw_steps = self._extract_steps_from_messages(messages)
            
            # Compress steps
            if use_llm and self.model:
                compressed_steps = self._compress_trajectory_batch(raw_steps)
            else:
                compressed_steps = [self._fallback_compress_step(s) for s in raw_steps]
            
            # Format output
            abstracted_text = self.format_compressed_trajectory(compressed_steps)
            abstracted_tokens = estimate_tokens(abstracted_text)
            
            compression_ratio = original_tokens / abstracted_tokens if abstracted_tokens > 0 else 0
            
            logger.info(f"Trajectory abstracted: {original_tokens} → {abstracted_tokens} tokens ({compression_ratio:.1f}x compression)")
            
            return {
                "abstracted_text": abstracted_text,
                "original_tokens": original_tokens,
                "abstracted_tokens": abstracted_tokens,
                "compression_ratio": round(compression_ratio, 2),
                "step_count": len(compressed_steps),
            }
            
        except Exception as e:
            logger.error(f"Failed to abstract trajectory {traj_file}: {e}")
            return {
                "abstracted_text": "Failed to abstract trajectory",
                "original_tokens": 0,
                "abstracted_tokens": 0,
                "compression_ratio": 0,
                "step_count": 0,
            }

    # ===== Summary mode (for compatibility) =====

    def _compress_trajectory_rules(self, traj_file: Path) -> str:
        """Compress trajectory using rules only (no LLM), similar to SE's TrajectoryProcessor.
        
        Returns:
            Compressed trajectory as formatted text string.
        """
        try:
            traj_data = json.loads(traj_file.read_text())
            messages = traj_data.get("messages") or traj_data.get("history", [])
            
            raw_steps = self._extract_steps_from_messages(messages)
            compressed_steps = [self._fallback_compress_step(s) for s in raw_steps]
            return self.format_compressed_trajectory(compressed_steps)
        except Exception as e:
            logger.error(f"Failed to compress trajectory with rules: {e}")
            return "Failed to compress trajectory"

    def summarize_trajectory(self, traj_file: Path, problem: str = "") -> dict:
        """Summarize trajectory using LLM (high-level summary).
        
        Args:
            traj_file: Path to trajectory file
            problem: Full problem description (not truncated)
        """
        if not self.model:
            return self._fallback_summary(traj_file)
        
        try:
            # Use rule-compressed trajectory (not LLM-abstracted) for better reliability
            compressed_trajectory = self._compress_trajectory_rules(traj_file)
            
            # Calculate token stats from rule compression
            traj_data = json.loads(traj_file.read_text())
            messages = traj_data.get("messages") or traj_data.get("history", [])
            original_content = "".join(msg.get("content", "") for msg in messages if msg.get("role") != "system")
            original_tokens = estimate_tokens(original_content)
            compressed_tokens = estimate_tokens(compressed_trajectory)
            compression_ratio = original_tokens / compressed_tokens if compressed_tokens > 0 else 0
            
            patch = traj_data.get("info", {}).get("submission", "")
            
            system_prompt = """You are an expert at analyzing software engineering problem-solving trajectories.
Your task is to extract STRATEGIC INSIGHTS that can guide future attempts on similar problems.

## Analysis Focus
Identify the KEY DECISION POINTS that determined success or failure:
1. Problem localization strategy - how was the bug source identified?
2. Hypothesis formation - what theory guided the investigation?
3. Solution approach - what fix strategy was chosen and why?
4. Verification method - how was correctness validated?

## Output Format (JSON)
- approach_summary: 2-3 sentences describing the core strategy (focus on WHY not just WHAT)
- modified_files: List of files modified
- key_changes: The essential code changes that fixed the issue (be specific about the logic change)
- strategy: Abstract strategy type (e.g., "trace-error-to-source", "test-driven-localization", "git-history-analysis")
- specific_techniques: Techniques that WORKED in this trajectory (e.g., "grep for exception class", "reproduce before fix")
- commands_used: Commands that were EFFECTIVE (not all commands used)
- reasoning_pattern: List of patterns observed:
  * "reproduce-first": Created reproduction before investigating
  * "error-trace-driven": Followed stack traces to source
  * "test-driven": Used tests to guide and validate
  * "direct-fix": Targeted change without broad exploration
  * "hypothesis-validation": Formed and tested specific hypotheses
  * "incremental-refinement": Small changes with repeated testing
  * "root-cause-analysis": Traced to underlying cause, not just symptoms
  * "git-history-guided": Used git blame/log to understand changes
- assumptions_made: Critical assumptions that were made (which were correct? which were wrong?)
- components_touched: Functions/classes modified
- strategy_status: "PATCH_GENERATED" or "NO_PATCH"

## Key Insight
Focus on TRANSFERABLE LESSONS - what would help solve similar problems?
- What search patterns found the right files?
- What led to the correct hypothesis?
- What caused wasted effort that should be avoided?"""

            prompt = f"""Please analyze the following mini-SWE-agent trajectory and provide insights about the solution approach.

PROBLEM DESCRIPTION:
{problem}

TRAJECTORY (rule-compressed):
{compressed_trajectory}

PATCH STATUS: {'Patch was generated' if patch else 'No patch was generated'}

Please provide your analysis in the JSON format specified above. Return only valid JSON."""

            response = self._call_llm(prompt, system_prompt)
            
            try:
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    return json.loads(response[start:end])
            except Exception:
                pass
            
            return self._fallback_summary(traj_file)
            
        except Exception as e:
            logger.error(f"Failed to summarize trajectory: {e}")
            return self._fallback_summary(traj_file)

    def _fallback_summary(self, traj_file: Path | None) -> dict:
        """Create fallback summary using rule-based extraction."""
        steps = 0
        has_patch = False
        modified_files = []
        key_changes = []
        commands_used = []
        reasoning_patterns = []
        components = []
        
        if not traj_file or not traj_file.exists():
            return self._empty_fallback_summary()
        
        try:
            data = json.loads(traj_file.read_text())
            messages = data.get("messages") or data.get("history", [])
            patch = data.get("info", {}).get("submission", "")
            has_patch = bool(patch)
            
            # Extract steps
            raw_steps = self._extract_steps_from_messages(messages)
            steps = len(raw_steps)
            
            # Extract modified files from patch
            if patch:
                modified_files = list(set(re.findall(r"diff --git a/(\S+)", patch)))
                # Extract components (function/class names from patch)
                components = list(set(re.findall(r"(?:def|class)\s+(\w+)", patch)))[:10]
                # Extract key changes from patch hunks
                hunks = re.findall(r"@@[^@]+@@\s*\n([-+][^\n]+)", patch)
                if hunks:
                    key_changes = [h.strip()[:80] for h in hunks[:5]]
            
            # Analyze commands and reasoning patterns from steps
            cmd_counts = {}
            has_grep = has_find = has_git = has_sed = has_test = False
            
            for step in raw_steps:
                action = step.get("action", "")
                cmd = action.split()[0] if action else ""
                
                if cmd:
                    cmd_counts[cmd] = cmd_counts.get(cmd, 0) + 1
                
                # Detect patterns
                if cmd == "grep" or "grep" in action:
                    has_grep = True
                if cmd == "find":
                    has_find = True
                if cmd == "git":
                    has_git = True
                    if "blame" in action or "log" in action:
                        reasoning_patterns.append("git-history-guided")
                if cmd == "sed":
                    has_sed = True
                if "test" in action.lower() or "pytest" in action:
                    has_test = True
            
            # Infer reasoning patterns
            if has_grep:
                reasoning_patterns.append("error-trace-driven")
            if has_find and has_grep:
                reasoning_patterns.append("systematic-search")
            if has_sed and steps < 8:
                reasoning_patterns.append("direct-fix")
            if has_test:
                reasoning_patterns.append("test-driven")
            if not reasoning_patterns:
                reasoning_patterns.append("step_by_step")
            
            # Get top commands
            commands_used = sorted(cmd_counts.keys(), key=lambda x: -cmd_counts[x])[:5]
            
            # Build approach summary
            if modified_files:
                summary = f"Modified {len(modified_files)} file(s): {', '.join(modified_files[:3])}"
                if len(modified_files) > 3:
                    summary += f" (+{len(modified_files)-3} more)"
            else:
                summary = f"Executed {steps} steps"
            
            # Infer strategy
            strategy = "sequential_execution"
            if has_grep and modified_files:
                strategy = "trace-error-to-source"
            elif has_git and "git-history-guided" in reasoning_patterns:
                strategy = "git-history-analysis"
            elif has_test:
                strategy = "test-driven-localization"
            
            return {
                "approach_summary": summary,
                "modified_files": modified_files,
                "key_changes": key_changes,
                "strategy": strategy,
                "specific_techniques": [p for p in reasoning_patterns if p != "step_by_step"][:5] or ["automated_execution"],
                "commands_used": commands_used,
                "reasoning_pattern": list(set(reasoning_patterns)),
                "assumptions_made": [],
                "components_touched": components,
                "strategy_status": "PATCH_GENERATED" if has_patch else "NO_PATCH",
                "is_fallback": True,
            }
            
        except Exception as e:
            logger.error(f"Fallback summary extraction failed: {e}")
            return self._empty_fallback_summary()
    
    def _empty_fallback_summary(self) -> dict:
        """Return empty fallback summary structure."""
        return {
            "approach_summary": "No trajectory data available",
            "modified_files": [],
            "key_changes": [],
            "strategy": "unknown",
            "specific_techniques": [],
            "commands_used": [],
            "reasoning_pattern": [],
            "assumptions_made": [],
            "components_touched": [],
            "strategy_status": "NO_PATCH",
            "is_fallback": True,
        }

    # ===== Combined interface =====

    def process_trajectory(
        self,
        traj_file: Path,
        problem: str = "",
        mode: str = "abstract",  # "summary" or "abstract" or "both"
    ) -> dict:
        """Process trajectory according to mode.
        
        Args:
            traj_file: Path to .traj.json file
            problem: Problem description
            mode: Processing mode
            
        Returns:
            Dict with 'abstracted_text', 'summary', and token statistics
        """
        result = {}
        
        # Always do abstraction (it's the main output now)
        abstracted = self.abstract_trajectory(traj_file, use_llm=(self.model is not None))
        result["abstracted_text"] = abstracted["abstracted_text"]
        result["original_tokens"] = abstracted["original_tokens"]
        result["abstracted_tokens"] = abstracted["abstracted_tokens"]
        result["compression_ratio"] = abstracted["compression_ratio"]
        
        if mode == "summary" or mode == "both":
            result["summary"] = self.summarize_trajectory(traj_file, problem)
        else:
            result["summary"] = self._fallback_summary(traj_file)
        
        return result
