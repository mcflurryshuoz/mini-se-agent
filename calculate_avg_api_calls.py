#!/usr/bin/env python3
"""Calculate average api_calls from all traj.json files."""

import json
from pathlib import Path
from statistics import mean


def calculate_avg_api_calls(directory: Path) -> tuple[float, int, int, str, int, str]:
    """Calculate average api_calls from all traj.json files in directory.
    
    Returns:
        Tuple of (average_api_calls, total_files_processed, max_api_calls, max_instance_id, min_api_calls, min_instance_id)
    """
    api_calls_list = []
    max_api_calls = -1
    max_instance_id = ""
    min_api_calls = float("inf")
    min_instance_id = ""
    
    for traj_file in directory.rglob("*traj.json"):
        try:
            data = json.loads(traj_file.read_text())
            api_calls = data.get("info", {}).get("model_stats", {}).get("api_calls")
            instance_id = data.get("instance_id", "")
            if api_calls is not None:
                api_calls_list.append(api_calls)
                if api_calls > max_api_calls:
                    max_api_calls = api_calls
                    max_instance_id = instance_id
                if api_calls < min_api_calls:
                    min_api_calls = api_calls
                    min_instance_id = instance_id
        except (json.JSONDecodeError, KeyError, FileNotFoundError) as e:
            print(f"Warning: Failed to process {traj_file}: {e}")
            continue
    
    if not api_calls_list:
        raise ValueError("No valid api_calls found in any traj.json files")
    
    return mean(api_calls_list), len(api_calls_list), max_api_calls, max_instance_id, min_api_calls, min_instance_id


if __name__ == "__main__":
    directory = Path("/data/harry/mini-swe-agent/verified_claude_4_sonnet")
    avg_api_calls, total_files, max_api_calls, max_instance_id, min_api_calls, min_instance_id = calculate_avg_api_calls(directory)
    print(f"Average api_calls: {avg_api_calls:.2f}")
    print(f"Total files processed: {total_files}")
    print(f"Max api_calls: {max_api_calls}")
    print(f"Instance ID with max api_calls: {max_instance_id}")
    print(f"Min api_calls: {min_api_calls}")
    print(f"Instance ID with min api_calls: {min_instance_id}")

