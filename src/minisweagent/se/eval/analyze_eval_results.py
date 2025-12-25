#!/usr/bin/env python3
"""Analyze evaluation results from self-evolve experiments.

Usage:
    python analyze_eval_results.py [--dir TRAJECTORY_DIR] [--prefix PREFIX] [--n N]
    
Examples:
    # Use current directory with default settings
    python analyze_eval_results.py
    
    # Specify a different directory
    python analyze_eval_results.py --dir /path/to/trajectories
    
    # Specify directory and report file prefix
    python analyze_eval_results.py --dir /path/to/trajectories --prefix "SE-Agent.run_name"
    
    # Specify all parameters
    python analyze_eval_results.py --dir /path/to/trajectories --prefix "SE-Agent.run_name" --n 4
"""

import argparse
import json
import re
from pathlib import Path


def _format_id_list(ids: set[str], indent: str = "   ", max_width: int = 110) -> str:
    items = sorted(ids)
    if not items:
        return f"{indent}[]"
    lines: list[str] = []
    line = indent
    for item in items:
        token = (", " if line.strip() not in {"", "["} else "") + item
        if len(line) + len(token) + 2 > max_width and line != indent:
            lines.append(line + ",")
            line = indent + item
        else:
            line += token
    lines.append(line)
    return "\n".join(lines)

def find_report_prefix(trajectory_dir: Path) -> str:
    """Auto-detect report file prefix by looking for SE-Agent.*.json files."""
    report_files = list(trajectory_dir.glob("SE-Agent.*.json"))
    if not report_files:
        raise ValueError(f"No SE-Agent.*.json files found in {trajectory_dir}")
    
    # Extract prefix from files by finding the common pattern
    # Files are like "SE-Agent.se_eval_1.json", "SE-Agent.se_eval_2.json", etc.
    # We need to extract "SE-Agent.se_eval" as the prefix
    
    # Try to find the pattern by analyzing multiple files
    prefixes = set()
    for report_file in report_files[:5]:  # Check first 5 files to find common pattern
        stem = report_file.stem
        # Pattern: prefix_<number>
        match = re.match(r'(.+?)_\d+$', stem)
        if match:
            candidate_prefix = match.group(1)
            # Verify this prefix works by checking if file 1 exists
            test_file = trajectory_dir / f"{candidate_prefix}_1.json"
            if test_file.exists():
                prefixes.add(candidate_prefix)
    
    if prefixes:
        # Should only be one unique prefix
        prefix = list(prefixes)[0]
        return prefix
    
    # Fallback: try simple rsplit approach
    first_file = report_files[0]
    name = first_file.stem
    parts = name.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        prefix = parts[0]
        # Verify it works
        test_file = trajectory_dir / f"{prefix}_1.json"
        if test_file.exists():
            return prefix
    
    # Last resort fallback
    return name.rsplit('.', 1)[0] if '.' in name else name

def load_report(trajectory_dir: Path, prefix: str, report_num: int) -> dict:
    """Load report JSON file."""
    report_file = trajectory_dir / f"{prefix}_{report_num}.json"
    if not report_file.exists():
        return None
    return json.loads(report_file.read_text())

def get_resolved_ids(report: dict) -> set:
    """Extract resolved instance IDs from report."""
    return set(report.get("resolved_ids", []))

def get_submitted_ids(report: dict) -> set:
    """Extract submitted instance IDs from report."""
    return set(report.get("submitted_ids", []))

def get_common_instance_ids(reports: dict) -> set:
    """Get instance IDs that appear in ALL reports."""
    if not reports:
        return set()
    
    # 获取所有报告中都包含的instance_id（使用submitted_ids的交集）
    common_ids = None
    for report in reports.values():
        submitted = get_submitted_ids(report)
        if common_ids is None:
            common_ids = submitted
        else:
            common_ids &= submitted  # 取交集
    
    return common_ids or set()

def discover_report_indices(trajectory_dir: Path, prefix: str) -> list[int]:
    indices: list[int] = []
    for p in trajectory_dir.glob(f"{prefix}_*.json"):
        suffix = p.stem.rsplit("_", 1)[-1]
        if suffix.isdigit():
            indices.append(int(suffix))
    return sorted(set(indices))


def iter_phase_ranges(max_report_num: int, n: int) -> list[tuple[str, range]]:
    phases: list[tuple[str, range]] = []
    for phase_idx, start in enumerate(range(1, max_report_num + 1, n), start=1):
        end = min(start + n - 1, max_report_num)
        name = {1: "Self-evolve之前", 2: "替换算子之后", 3: "Crossover之后"}.get(phase_idx, f"Phase {phase_idx}")
        phases.append((name, range(start, end + 1)))
    return phases

def main():
    parser = argparse.ArgumentParser(description="Analyze evaluation results from self-evolve experiments")
    parser.add_argument("--dir", type=str, default=None, 
                       help="Directory containing evaluation reports (default: current directory)")
    parser.add_argument("--prefix", type=str, default=None,
                       help="Report file prefix (default: auto-detect from SE-Agent.*.json files)")
    parser.add_argument("--n", type=int, default=4,
                       help="Number of trajectories per phase (default: 4)")
    parser.add_argument("--max-reports", type=int, default=None,
                       help="Maximum report number to include (default: include all discovered reports)")
    parser.add_argument("--ids-file", type=str, default=None,
                       help="File with instance IDs (one per line) to analyze (default: use all common_ids)")
    parser.add_argument("--last-k", type=int, default=None,
                       help="Additionally report stats for the last K reports (default: disabled)")
    
    args = parser.parse_args()
    
    # Determine trajectory directory
    if args.dir:
        trajectory_dir = Path(args.dir).resolve()
    else:
        trajectory_dir = Path(__file__).parent
    
    if not trajectory_dir.exists():
        print(f"Error: Directory does not exist: {trajectory_dir}")
        return
    
    # Auto-detect prefix if not provided
    if args.prefix:
        prefix = args.prefix
    else:
        try:
            prefix = find_report_prefix(trajectory_dir)
            print(f"Auto-detected report prefix: {prefix}")
        except ValueError as e:
            print(f"Error: {e}")
            return
    
    N = args.n
    
    indices = discover_report_indices(trajectory_dir, prefix)
    if args.max_reports is not None:
        indices = [i for i in indices if i <= args.max_reports]
    if not indices:
        print(f"Error: No report files found with prefix '{prefix}' in {trajectory_dir}")
        return
    
    max_report_num = max(indices)
    missing = sorted(set(range(1, max_report_num + 1)) - set(indices))
    missing_hint = f" (missing: {missing[:10]}{'...' if len(missing) > 10 else ''})" if missing else ""
    print(f"Analyzing {len(indices)} reports 1-{max_report_num} in: {trajectory_dir}{missing_hint}")
    print(f"Report prefix: {prefix}")
    print(f"Phase size N: {N}")
    print()
    
    # Load all reports
    reports = {}
    for i in indices:
        report = load_report(trajectory_dir, prefix, i)
        if report:
            reports[i] = report
    
    print("=" * 80)
    print("评估结果分析")
    print("=" * 80)
    print()
    
    # 获取在所有评估中都出现的instance_id
    common_ids = get_common_instance_ids(reports)
    base_ids = common_ids
    if args.ids_file:
        ids_path = Path(args.ids_file).resolve()
        if not ids_path.exists():
            print(f"Error: ids-file does not exist: {ids_path}")
            return
        filter_ids_from_file = {line.strip() for line in ids_path.read_text().splitlines() if line.strip()}
        base_ids = common_ids & filter_ids_from_file
    print(f"0. 所有评估中都包含的instance数量：{len(base_ids)}")
    print("   这些ID是:")
    print(_format_id_list(base_ids, indent="      "))
    print()
    
    # 过滤：只分析在所有评估中都出现的instance
    def filter_ids(ids_set: set) -> set:
        """只保留在所有评估中都出现的instance_id"""
        return ids_set & base_ids
    
    # 1. 每次的成功数量
    print("1. 每次评估的成功数量（resolved_ids数量，仅统计在所有评估中都出现的instance）：")
    print("-" * 80)
    cumulative_resolved = set()
    for i in sorted(reports.keys()):
        resolved = filter_ids(get_resolved_ids(reports[i]))
        cumulative_resolved |= resolved
        print(f"   报告 {i:2d}: {len(resolved):2d} 个成功  (前{i}次累计: {len(cumulative_resolved)} 个不重复)")
    print()
    
    # 2. 分阶段统计
    phases = iter_phase_ranges(max_report_num=max(reports), n=N)
    phase_resolved: dict[int, set[str]] = {}
    for phase_idx, (_, r) in enumerate(phases, start=1):
        resolved: set[str] = set()
        for i in r:
            if i in reports:
                resolved |= filter_ids(get_resolved_ids(reports[i]))
        phase_resolved[phase_idx] = resolved
    phase1_resolved = phase_resolved.get(1, set())
    phase2_resolved = phase_resolved.get(2, set())
    phase3_resolved = phase_resolved.get(3, set())
    phase_after_resolved = set().union(*(phase_resolved[i] for i in range(2, len(phases) + 1)))
    last_phase_resolved = phase_resolved.get(len(phases), set())
    
    print("2. 分阶段统计：")
    print("-" * 80)
    for phase_idx, (name, r) in enumerate(phases, start=1):
        resolved = phase_resolved[phase_idx]
        print(f"   {name} (报告 {r.start}-{r.stop - 1}):")
        print(f"      成功数量: {len(resolved)}")
        print("      成功的ID:")
        print(_format_id_list(resolved, indent="         "))
        print()

    if len(phases) >= 2:
        print(f"   Self-evolve之后总计 (报告 {N+1}-{max_report_num}):")
    else:
        print("   Self-evolve之后总计: (无)")
    print(f"      成功数量: {len(phase_after_resolved)}")
    print("      成功的ID:")
    print(_format_id_list(phase_after_resolved, indent="         "))
    print()
    
    # 3. 总共成功的id数量（去重后的union，仅统计在common_ids中的）
    all_resolved = phase1_resolved | phase_after_resolved
    all_ids = all_resolved  # 用于后续计算
    print("3. 总共成功的ID数量（所有阶段去重后的并集，仅统计在所有评估中都出现的instance）：")
    print("-" * 80)
    print(f"   总数: {len(all_resolved)} (这 {len(all_resolved)} 个instance在至少一个阶段成功)")
    print(f"   未成功的instance数量: {len(base_ids) - len(all_resolved)}")
    print()
    
    # 4. Self-evolve之前没成功，之后成功了的
    improved = phase_after_resolved - phase1_resolved
    print("4. Self-evolve之前没成功，之后成功了的实例：")
    print("-" * 80)
    print(f"   总数: {len(improved)}")
    print("   ID列表:")
    print(_format_id_list(improved, indent="      "))
    print()
    
    improved_in_last_phase = last_phase_resolved - phase1_resolved
    print("   在最后一个阶段成功的，但之前没成功的：")
    print(f"   总数: {len(improved_in_last_phase)}")
    print("   ID列表:")
    print(_format_id_list(improved_in_last_phase, indent="      "))
    print()
    
    # 5. Self-evolve之前成功，之后不成功了的
    regressed = phase1_resolved - phase_after_resolved
    print("5. Self-evolve之前成功，之后不成功了的实例：")
    print("-" * 80)
    print(f"   总数: {len(regressed)}")
    print("   ID列表:")
    print(_format_id_list(regressed, indent="      "))
    print()
    
    regressed_from_phase1_in_last = phase1_resolved - last_phase_resolved
    print("   在最后一个阶段失败的，但之前成功的：")
    print(f"      总数（在phase1成功，但在最后阶段失败的）: {len(regressed_from_phase1_in_last)}")
    print("      ID列表:")
    print(_format_id_list(regressed_from_phase1_in_last, indent="         "))
    if len(phases) >= 2:
        regressed_from_phase2_in_last = phase2_resolved - last_phase_resolved
        print(f"      其中在phase2成功但在最后阶段失败的: {len(regressed_from_phase2_in_last)}")
        if regressed_from_phase2_in_last:
            print("      ID列表:")
            print(_format_id_list(regressed_from_phase2_in_last, indent="         "))
    print()
    
    # 6. 总结统计
    print(f"6. 总结统计（基于在所有评估中都出现的{len(base_ids)}个instance）：")
    print("-" * 80)
    print(f"   基准instance总数: {len(base_ids)} (在所有评估中都出现的instance)")
    print(f"   Self-evolve之前成功: {len(phase1_resolved)}/{len(base_ids)} = {len(phase1_resolved)/len(base_ids)*100:.1f}%")
    print(f"   Self-evolve之后成功: {len(phase_after_resolved)}/{len(base_ids)} = {len(phase_after_resolved)/len(base_ids)*100:.1f}%")
    print(f"   提升的实例数量: {len(improved)} (新增 {len(improved)} 个成功)")
    print(f"   退化的实例数量: {len(regressed)} (减少 {len(regressed)} 个成功)")
    net_improvement = len(phase_after_resolved) - len(phase1_resolved)
    print(f"   净提升: {net_improvement:+d} 个成功实例 ({net_improvement/len(base_ids)*100:+.1f}%)")
    print()
    
    # 7. 详细对比表格
    print("7. 详细对比（每个阶段的所有成功ID）：")
    print("-" * 80)
    if len(phases) <= 3:
        print(f"{'Instance ID':<40} {'Before':<8} {'Replace':<8} {'Crossover':<8}")
    else:
        print(f"{'Instance ID':<40} {'Before':<8} {'After':<8} {'Last':<8}")
    print("-" * 80)
    for instance_id in sorted(all_ids):
        before = "✓" if instance_id in phase1_resolved else "✗"
        if len(phases) <= 3:
            replace = "✓" if instance_id in phase2_resolved else "✗"
            crossover = "✓" if instance_id in phase3_resolved else "✗"
            print(f"{instance_id:<40} {before:<8} {replace:<8} {crossover:<8}")
        else:
            after = "✓" if instance_id in phase_after_resolved else "✗"
            last = "✓" if instance_id in last_phase_resolved else "✗"
            print(f"{instance_id:<40} {before:<8} {after:<8} {last:<8}")
    print()

    if args.last_k:
        k = min(args.last_k, len(reports))
        last_indices = sorted(reports.keys())[-k:]
        last_resolved = set()
        for i in last_indices:
            last_resolved |= filter_ids(get_resolved_ids(reports[i]))
        print(f"8. 最后 {k} 次评估中的成功统计：")
        print("-" * 80)
        print(f"   报告索引: {last_indices}")
        print(f"   成功的不同instance数量: {len(last_resolved)}")
        print(f"   成功的ID: {sorted(last_resolved)}")
        print()

        print("9. 从最后一次开始逐步累积的成功统计：")
        print("-" * 80)
        # last_indices 形如 [5,6,7,8,9,10,11,12]，我们从最后一个开始累积
        cumulative: set[str] = set()
        for offset, idx in enumerate(reversed(last_indices), start=1):
            cumulative |= filter_ids(get_resolved_ids(reports[idx]))
            print(f"   最后 {offset} 次 (报告索引: {last_indices[-offset:]}):")
            print(f"      成功的不同instance数量: {len(cumulative)}")
            print(f"      成功的ID: {sorted(cumulative)}")
        print()

if __name__ == "__main__":
    main()

