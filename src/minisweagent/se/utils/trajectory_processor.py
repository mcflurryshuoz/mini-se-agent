"""Trajectory processor for SE framework.

Generates simplified .tra files from .traj.json files after each iteration.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from minisweagent.utils.log import logger


@dataclass
class ProcessingStats:
    total_tokens: int = 0
    original_tokens: int = 0
    saved_tokens: int = 0
    compression_ratio: float = 0.0
    history_items: int = 0


class TrajectoryProcessor:
    """Processor for converting .traj.json to simplified .tra files."""

    def _count_tokens(self, text: str) -> int:
        return len(re.findall(r"\b\w+\b", text.lower())) if text else 0

    def _truncate_text(self, text: str, first_pct: float = 0.2, last_pct: float = 0.1) -> str:
        if not text or len(text) < 300:
            return text
        first_len = max(30, min(150, int(len(text) * first_pct)))
        last_len = max(30, min(100, int(len(text) * last_pct)))
        if first_len + last_len >= len(text) * 0.8:
            return text
        return f"{text[:first_len]}... [TRUNCATED] ...{text[-last_len:]}"

    def _truncate_tool_content(self, content) -> str:
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and "text" in first and isinstance(first["text"], str):
                return self._truncate_text(first["text"])
        return self._truncate_text(content) if isinstance(content, str) else content

    def _parse_assistant_content(self, content: str) -> tuple[str | None, str | None]:
        """Parse assistant content to extract thought and action (bash command)."""
        thought, action = None, None
        # Extract THOUGHT section
        thought_match = re.search(r"THOUGHT:\s*(.*?)(?=```|$)", content, re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()
        # Extract bash action
        action_match = re.search(r"```bash\s*\n(.*?)\n```", content, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        return thought, action

    def create_tra_from_traj(self, traj_file: Path, tra_file: Path) -> ProcessingStats:
        """Convert .traj.json file to simplified .tra file."""
        stats = ProcessingStats()
        try:
            traj_data = json.loads(traj_file.read_text())
            # Support both "messages" (mini-swe-agent format) and "history" (legacy format)
            messages = traj_data.get("messages") or traj_data.get("history", [])
            simplified = []

            for item in messages:
                if "role" not in item:
                    continue
                role = item["role"]
                content = item.get("content", "")
                simplified_item = {"role": role}

                if content:
                    stats.original_tokens += self._count_tokens(str(content))

                if role == "assistant":
                    # Parse thought and action from content
                    thought, action = self._parse_assistant_content(content) if isinstance(content, str) else (None, None)
                    if thought:
                        simplified_item["thought"] = self._truncate_text(thought, 0.3, 0.1) if len(thought) > 500 else thought
                    if action:
                        if "str_replace_editor" in action or len(action) > 350:
                            action = self._truncate_text(action)
                        simplified_item["action"] = action
                elif role == "user":
                    # Truncate long user content (e.g., command outputs)
                    simplified_item["content"] = self._truncate_text(content, 0.15, 0.1) if len(content) > 1000 else content
                elif role == "system":
                    # Keep system prompt brief
                    simplified_item["content"] = self._truncate_text(content, 0.3, 0.1) if len(content) > 500 else content

                if len(simplified_item) > 1:
                    simplified.append(simplified_item)
                    for field in ["content", "thought", "action"]:
                        if field in simplified_item:
                            stats.total_tokens += self._count_tokens(str(simplified_item[field]))

            tra_file.write_text(json.dumps({"Trajectory": simplified}, indent=2))
            stats.history_items = len(simplified)
            stats.saved_tokens = stats.original_tokens - stats.total_tokens
            stats.compression_ratio = (stats.saved_tokens / stats.original_tokens * 100) if stats.original_tokens else 0

        except Exception as e:
            logger.error(f"Failed to create .tra file from {traj_file}: {e}")

        return stats

    def process_iteration_directory(self, iteration_dir: Path) -> dict:
        """Process all instances in an iteration directory."""
        if not iteration_dir.is_dir():
            return {}

        stats = {"iteration_dir": str(iteration_dir), "processed": [], "total_tokens": 0, "total_tra_files": 0}

        for instance_dir in iteration_dir.iterdir():
            if not instance_dir.is_dir() or instance_dir.name.startswith("."):
                continue

            for traj_file in instance_dir.glob("*.traj.json"):
                tra_file = instance_dir / (traj_file.stem.replace(".traj", "") + ".tra")
                file_stats = self.create_tra_from_traj(traj_file, tra_file)
                if file_stats.history_items > 0:
                    stats["processed"].append({
                        "instance": instance_dir.name,
                        "tokens": file_stats.total_tokens,
                        "saved": file_stats.saved_tokens,
                        "compression": file_stats.compression_ratio,
                    })
                    stats["total_tokens"] += file_stats.total_tokens
                    stats["total_tra_files"] += 1
                    logger.info(
                        f"Created {tra_file.name}: {file_stats.history_items} items, "
                        f"{file_stats.total_tokens} tokens (saved {file_stats.saved_tokens}, "
                        f"{file_stats.compression_ratio:.1f}% compression)"
                    )

        logger.info(f"Processed iteration: {stats['total_tra_files']} .tra files, ~{stats['total_tokens']} tokens")
        return stats

    def extract_patch_from_traj(self, traj_file: Path) -> str | None:
        """Extract submission (patch) from .traj.json file."""
        try:
            traj_data = json.loads(traj_file.read_text())
            return traj_data.get("info", {}).get("submission")
        except Exception as e:
            logger.error(f"Failed to extract patch from {traj_file}: {e}")
            return None

    def extract_from_traj(self, traj_file: Path) -> tuple[str | None, str | None]:
        """Extract patch and problem from .traj.json (legacy compatibility).
        
        Note: Problem is now typically set via pool.initialize() before agent runs.
        """
        patch = self.extract_patch_from_traj(traj_file)
        # Problem extraction kept for legacy run.py compatibility
        problem = None
        try:
            traj_data = json.loads(traj_file.read_text())
            messages = traj_data.get("messages") or traj_data.get("history", [])
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str) and "<pr_description>" in content:
                        match = re.search(r"<pr_description>\s*(.*?)\s*</pr_description>", content, re.DOTALL)
                        if match:
                            problem = match.group(1).strip()
                            break
        except Exception:
            pass
        return patch, problem

    def extract_problem_from_tra(self, tra_file: Path) -> str | None:
        """Extract problem description from .tra file (legacy method)."""
        try:
            tra_data = json.loads(tra_file.read_text())
            trajectory = tra_data.get("Trajectory", [])
            if len(trajectory) < 2 or trajectory[1].get("role") != "user":
                return None
            content = trajectory[1].get("content", "")
            match = re.search(r"<pr_description>\s*(.*?)\s*</pr_description>", content, re.DOTALL)
            return match.group(1).strip() if match else None
        except Exception as e:
            logger.error(f"Failed to extract problem from {tra_file}: {e}")
            return None

