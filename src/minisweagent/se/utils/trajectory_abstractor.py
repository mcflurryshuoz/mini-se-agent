"""Trajectory abstractor for SE framework.

Provides trajectory compression using LLM summarization with fallback to rule-based extraction.
Outputs abstracted trajectory text with token count comparison.
"""

import json
import re
from pathlib import Path

from minisweagent.utils.log import logger

# Try to import tiktoken for accurate token counting
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
    # Use cl100k_base encoding (used by GPT-4, GPT-3.5-turbo, text-embedding-ada-002)
    _tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
except ImportError:
    TIKTOKEN_AVAILABLE = False
    _tiktoken_encoder = None
    logger.warning("tiktoken not available, using approximate token counting (install with: pip install tiktoken)")


def estimate_tokens(text: str) -> int:
    """Count tokens using tiktoken if available, otherwise estimate.
    
    Args:
        text: Text to count tokens for
        
    Returns:
        Token count (accurate if tiktoken is available, estimated otherwise)
    """
    if not text:
        return 0
    
    if TIKTOKEN_AVAILABLE and _tiktoken_encoder:
        try:
            return len(_tiktoken_encoder.encode(text))
        except Exception as e:
            logger.warning(f"tiktoken encoding failed: {e}, falling back to estimation")
    
    # Fallback: rough estimation (4 chars per token for English/code)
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

    def _compress_trajectory_batch(self, steps: list[dict], problem: str = "", batch_size: int = 30) -> list[dict]:
        """Compress all steps using batched LLM calls for efficiency.
        
        Args:
            steps: List of raw steps to compress
            problem: Problem description for context
            batch_size: Number of steps per LLM call (default 30 for balance of context and efficiency)
        """
        if not steps:
            return []
        
        if not self.model:
            return [self._fallback_compress_step(s) for s in steps]
        
        system_prompt = """You are a software engineering agent's problem-solving trajectory summarizer. You will be given a problem description and a list of steps from a software engineering agent's interaction to solve the problem.
Your job is to condense each step into a structured JSON object.

## Input Format
A JSON list of objects, where each object contains:
- step: The step number
- thought: The agent's reasoning for the step
- action: The bash command executed
- observation: The output of the command

## Output Format
Return ONLY a raw JSON array containing objects with these keys:
- step: (integer) The step number.
- reasoning: (string) A summary of WHY this step was taken (derived from thought)
- action: (string) A summary of WHAT was done. Keep concrete details like key filenames, patterns, and commands
- observation: (string) A summary of the outcome. CRITICAL: Must capture relevant output content (e.g., error messages, file contents read, specific grep matches) that is most relevant to the problem description and informs the next step.

## Example
Input:
[
  {
    "step": 1,
    "thought": "First, I need to understand the current directory structure and identify the relevant files that need to be modified based on the PR description.",
    "action": "ls -la",
    "observation": "total 48\\ndrwxr-xr-x 8 root root 4096 Sep 10 09:22 .\\ndrwxr-xr-x 1 root root 4096 Sep 10 09:22 ..\\n-rw-r--r-- 1 root root  134 Sep 10 09:22 .coveragerc\\n-rw-r--r-- 1 root root  537 Sep 10 09:22 .gitignore\\n-rw-r--r-- 1 root root 1547 Sep 10 09:22 README.rst\\ndrwxr-xr-x 3 root root 4096 Sep 10 09:22 astropy\\n-rw-r--r-- 1 root root 2582 Sep 10 09:22 pyproject.toml\\n-rw-r--r-- 1 root root 1937 Sep 10 09:22 setup.cfg\\n-rw-r--r-- 1 root root  583 Sep 10 09:22 setup.py\\ndrwxr-xr-x 2 root root 4096 Sep 10 09:22 tox.ini"
  },
  {
    "step": 2,
    "thought": "The PR description mentions adding transformations between ITRS and observed frames (AltAz/HADec). Looking at the transformation files, the most relevant ones would be `icrs_observed_transforms.py` and `intermediate_rotation_transforms.py`. Let's examine `intermediate_rotation_transforms.py` since it handles ITRS transformations.",
    "action": "cat astropy/coordinates/builtin_frames/intermediate_rotation_transforms.py",
    "observation": "# Licensed under a 3-clause BSD style license - see LICENSE.rst\\n\\"\\"\\"\\nContains the transformation functions for getting to/from ITRS, TEME, GCRS, and CIRS.\\nThese are distinct from the ICRS and AltAz functions because they are just\\nrotations without aberration corrections or offsets.\\n\\"\\"\\"\\n\\nimport numpy as np\\nimport erfa\\n..."
  }
]

Output:
[
  {
    "step": 1,
    "reasoning": "Explore directory structure to identify relevant files",
    "action": "ls -la",
    "observation": "Listed root directory files (astropy/, pyproject.toml, setup.cfg, etc.)"
  },
  {
    "step": 2,
    "reasoning": "Examine ITRS transformation implementation to plan changes",
    "action": "cat astropy/coordinates/builtin_frames/intermediate_rotation_transforms.py",
    "observation": "intermediate_rotation_transforms.py contains transformations for ITRS, TEME, GCRS, and CIRS using erfa and numpy"
  }
]
"""

        all_compressed = []
        
        # Process in batches
        for batch_start in range(0, len(steps), batch_size):
            batch = steps[batch_start:batch_start + batch_size]
            
            try:
                payload = [
                    {
                        "step": s["step"],
                        "thought": s.get("thought_raw", ""),
                        "action": s.get("action", ""),
                        "observation": s.get("result_raw", ""),
                    }
                    for s in batch
                ]
                payload_json = json.dumps(payload, ensure_ascii=False)
            except (TypeError, ValueError) as e:
                logger.error(f"Failed to serialize batch payload: {e}")
                all_compressed.extend([self._fallback_compress_step(s) for s in batch])
                continue
            
            problem_section = f"""PROBLEM DESCRIPTION:
{problem}

""" if problem else ""
            
            prompt = f"""{problem_section}Input steps (JSON):
{payload_json}

Output the JSON array now."""

            response = self._call_llm(prompt, system_prompt)
            
            if not response:
                all_compressed.extend([self._fallback_compress_step(s) for s in batch])
                continue

            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response.strip(), re.IGNORECASE)
                candidate = fenced.group(1).strip() if fenced else response.strip()
                start = candidate.find("[")
                end = candidate.rfind("]") + 1
                if start >= 0 and end > start:
                    try:
                        parsed = json.loads(candidate[start:end])
                    except json.JSONDecodeError:
                        all_compressed.extend([self._fallback_compress_step(s) for s in batch])
                        continue
                else:
                    all_compressed.extend([self._fallback_compress_step(s) for s in batch])
                    continue

            if not isinstance(parsed, list):
                all_compressed.extend([self._fallback_compress_step(s) for s in batch])
                continue

            by_step = {
                item.get("step"): item
                for item in parsed
                if isinstance(item, dict) and "step" in item
            }

            for s in batch:
                item = by_step.get(s["step"])
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("reasoning"), str)
                    and isinstance(item.get("action"), str)
                    and isinstance(item.get("observation"), str)
                ):
                    all_compressed.append(
                        {
                            "step": s["step"],
                            "reasoning": item["reasoning"].strip(),
                            "action": item["action"].strip(),
                            "observation": item["observation"].strip(),
                        }
                    )
                else:
                    all_compressed.append(self._fallback_compress_step(s))
        
        return all_compressed

    # ===== Fallback rule-based extraction =====

    def _fallback_reasoning(self, step: dict) -> str:
        """Extract reasoning using rules."""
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

    def _fallback_compress_step(self, step: dict, *, truncate: bool = True) -> dict:

        """Compress step using rules only."""
        summary = self._fallback_result(step)
        
        # Extract raw output and append truncated version after summary
        content = step.get("result_raw", "")
        output_match = re.search(r"<output>(.*?)</output>", content, re.DOTALL)
        raw_output = output_match.group(1).strip() if output_match else ""
        
        if raw_output:
            if truncate and len(raw_output) > 200:
                observation = f"{summary}\n---\n{self._truncate_middle(raw_output, max_length=350)}"
            else:
                observation = f"{raw_output}"
        else:
            observation = summary
        
        return {
            "step": step["step"],
            "reasoning": self._fallback_reasoning(step) if truncate else (step.get("thought_raw", "").strip() or "Executing command"),
            "action": self._truncate_middle(step["action"], max_length=150) if truncate else step.get("action", ""),
            "observation": observation,
        }

    # ===== Main interface =====

    def format_compressed_trajectory(self, compressed_steps: list[dict]) -> str:
        """Format compressed steps into JSON string."""
        return json.dumps(compressed_steps, ensure_ascii=False, indent=2)

    def abstract_trajectory(self, traj_file: Path, problem: str = "", use_llm: bool = True) -> dict:
        """Abstract trajectory into compressed format.
        
        Args:
            traj_file: Path to .traj.json file
            problem: Problem description for context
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
            logger.debug(f"Extracted {len(raw_steps)} raw steps from trajectory")
            
            # Compress steps
            if use_llm and self.model:
                compressed_steps = self._compress_trajectory_batch(raw_steps, problem=problem)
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
            logger.error(f"Failed to abstract trajectory {traj_file}: {e}", exc_info=True)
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
            # Important: do NOT truncate here. We only truncate once, if the final text exceeds the token budget.
            compressed_steps = [self._fallback_compress_step(s, truncate=False) for s in raw_steps]
            compressed_text = self.format_compressed_trajectory(compressed_steps)
            token_limit = 81920
            tokens = estimate_tokens(compressed_text)
            if tokens <= token_limit or not compressed_steps:
                return compressed_text

            logger.info(
                f"Rule-compressed trajectory is {tokens} tokens (> {token_limit}); "
                "truncating step fields from head"
            )

            def _single_line(text: str) -> str:
                return " ".join(text.split())

            # Single truncation pass (per step) when over budget.
            level = {"reasoning": 50, "action": 40, "observation": 80}
            check_every = 25
            ops = 0
            for idx in range(len(compressed_steps)):
                compressed_steps[idx]["reasoning"] = self._truncate_middle(
                    compressed_steps[idx].get("reasoning", ""), max_length=level["reasoning"]
                )
                compressed_steps[idx]["action"] = self._truncate_middle(
                    compressed_steps[idx].get("action", ""), max_length=level["action"]
                )
                compressed_steps[idx]["observation"] = self._truncate_middle(
                    _single_line(compressed_steps[idx].get("observation", "")), max_length=level["observation"]
                )
                ops += 1
                if ops % check_every == 0:
                    compressed_text = self.format_compressed_trajectory(compressed_steps)
                    if estimate_tokens(compressed_text) <= token_limit:
                        return compressed_text

            compressed_text = self.format_compressed_trajectory(compressed_steps)
            if estimate_tokens(compressed_text) <= token_limit:
                return compressed_text

            return compressed_text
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
            
            system_prompt = """You are an AI assistant specialized in analyzing software engineering solutions. Your task is to analyze a problem, the agent's execution trajectory, and the resulting patch to provide detailed insights.

You will be provided with:
1. A problem description
2. A trajectory containing the agent's step-by-step execution
3. The final patch (if available)

Your goal is to extract the core solution strategy and summarize the implementation details.

Follow these steps:
1. Analyze the trajectory and patch to understand the investigation process and changes made
2. Determine the core methods and techniques used to solve the problem
3. Identify the main files and sections that were modified
4. Identify key assumptions and limitations in the current solution

## Output Format (JSON)
Return a JSON object with the following fields:
- approach_summary: Summary of the main approach used in the solution
- modified_files: List of files that were modified
- key_changes: Description of key code changes in the patch (be specific about logic)
- strategy: The core solution strategy at an abstract level
- specific_techniques: Specific techniques used that constitute the current approach
- specific_files_or_functions: Files or functions that were modified
- assumptions_made: Assumptions made in the solution
- component_not_touched: Components or key functions not touched but potentially relevant
- different_perspective: A different perspective for looking at the problem

The following examples are provided only for reference to illustrate the expected level of detail and abstraction for each field. Your analysis should be based on your own understanding of the problem, trajectory and patch:
approach_summary example: "Added a conditional check to handle MultiOutputClassifier by accessing classes through the estimators_ attribute"
modified_files example: ["sklearn/model_selection/_validation.py"]
key_changes example: "Added a condition to check if estimator has 'estimators_' attribute, then uses estimator.estimators_[i_label].classes_ instead of estimator.classes_[i_label] for MultiOutputClassifier"
strategy example: "Component-specific exception handling" (instead of "Interface extension to provide unified attribute access")
specific_techniques example: "Direct attribute checking with hasattr() and conditional branching"
specific_files_or_functions example: "_fit_and_predict function in sklearn/model_selection/_validation.py"
assumptions_made example: "Assumes that only MultiOutputClassifier needs special handling for classes_ attribute access"
component_not_touched example: "MultiOutputClassifier class in sklearn/multioutput.py which could implement classes_ attribute directly"
different_perspective example: "API consistency perspective: make MultiOutputClassifier conform to the same interface as other classifiers instead of modifying the validation module"
"""

            prompt = f"""Please analyze the following mini-SWE-agent run.

PROBLEM DESCRIPTION:
{problem}

PATCH:
{patch if patch else "No patch submitted."}

TRAJECTORY:
{compressed_trajectory}

Please provide your analysis in the JSON format specified."""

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
                "specific_techniques": (
                    [p for p in reasoning_patterns if p != "step_by_step"][0]
                    if [p for p in reasoning_patterns if p != "step_by_step"]
                    else "automated_execution"
                ),
                "specific_files_or_functions": ", ".join(components) if components else "",
                "assumptions_made": "Assumes existing tests cover the regression" if has_test else "No explicit assumptions detected",
                "component_not_touched": "",
                "different_perspective": "",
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
            "specific_techniques": "",
            "specific_files_or_functions": "",
            "assumptions_made": "",
            "component_not_touched": "",
            "different_perspective": "",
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
        abstracted = self.abstract_trajectory(traj_file, problem=problem, use_llm=(self.model is not None))
        result["abstracted_text"] = abstracted["abstracted_text"]
        result["original_tokens"] = abstracted["original_tokens"]
        result["abstracted_tokens"] = abstracted["abstracted_tokens"]
        result["compression_ratio"] = abstracted["compression_ratio"]
        
        if mode == "summary" or mode == "both":
            result["summary"] = self.summarize_trajectory(traj_file, problem)
        else:
            result["summary"] = self._fallback_summary(traj_file)
        
        return result
