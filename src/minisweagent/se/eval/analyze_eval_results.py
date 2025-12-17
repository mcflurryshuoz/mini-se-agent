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
from collections import defaultdict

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

def find_max_report_num(trajectory_dir: Path, prefix: str, max_check: int = 20) -> int:
    """Find the maximum report number that exists."""
    max_num = 0
    for i in range(1, max_check + 1):
        report_file = trajectory_dir / f"{prefix}_{i}.json"
        if report_file.exists():
            max_num = i
    return max_num

def main():
    parser = argparse.ArgumentParser(description="Analyze evaluation results from self-evolve experiments")
    parser.add_argument("--dir", type=str, default=None, 
                       help="Directory containing evaluation reports (default: current directory)")
    parser.add_argument("--prefix", type=str, default=None,
                       help="Report file prefix (default: auto-detect from SE-Agent.*.json files)")
    parser.add_argument("--n", type=int, default=4,
                       help="Number of trajectories per phase (default: 4)")
    parser.add_argument("--max-reports", type=int, default=20,
                       help="Maximum report number to check (default: 20)")
    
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
    
    # Find maximum report number
    max_report_num = find_max_report_num(trajectory_dir, prefix, args.max_reports)
    if max_report_num == 0:
        print(f"Error: No report files found with prefix '{prefix}' in {trajectory_dir}")
        return
    
    print(f"Analyzing reports 1-{max_report_num} in: {trajectory_dir}")
    print(f"Report prefix: {prefix}")
    print(f"Phase size N: {N}")
    print()
    
    # Load all reports
    reports = {}
    for i in range(1, max_report_num + 1):
        report = load_report(trajectory_dir, prefix, i)
        if report:
            reports[i] = report
    
    print("=" * 80)
    print("评估结果分析")
    print("=" * 80)
    print()
    
    # 获取在所有评估中都出现的instance_id
    common_ids = get_common_instance_ids(reports)
    print(f"0. 所有评估中都包含的instance数量：{len(common_ids)}")
    print(f"   这些ID是: {sorted(common_ids)}")
    print()
    
    # 过滤：只分析在所有评估中都出现的instance
    def filter_ids(ids_set: set) -> set:
        """只保留在所有评估中都出现的instance_id"""
        return ids_set & common_ids
    
    # 1. 每次的成功数量
    print("1. 每次评估的成功数量（resolved_ids数量，仅统计在所有评估中都出现的instance）：")
    print("-" * 80)
    for i in sorted(reports.keys()):
        resolved = filter_ids(get_resolved_ids(reports[i]))
        print(f"   报告 {i:2d}: {len(resolved)} 个成功的实例")
    print()
    
    # 2. 分阶段统计
    # self-evolve之前 (1-n)
    phase1_reports = [i for i in range(1, N+1) if i in reports]
    phase1_resolved = set()
    for i in phase1_reports:
        phase1_resolved |= filter_ids(get_resolved_ids(reports[i]))
    
    # 替换算子之后 (n+1 到 2n)
    phase2_reports = [i for i in range(N+1, 2*N+1) if i in reports]
    phase2_resolved = set()
    for i in phase2_reports:
        phase2_resolved |= filter_ids(get_resolved_ids(reports[i]))
    
    # crossover之后 (2n+1 到 3n)
    phase3_reports = [i for i in range(2*N+1, 3*N+1) if i in reports]
    phase3_resolved = set()
    for i in phase3_reports:
        phase3_resolved |= filter_ids(get_resolved_ids(reports[i]))
    
    print("2. 分阶段统计：")
    print("-" * 80)
    print(f"   Self-evolve之前 (报告 1-{N}):")
    print(f"      成功数量: {len(phase1_resolved)}")
    print(f"      成功的ID: {sorted(phase1_resolved)}")
    print()
    
    print(f"   替换算子之后 (报告 {N+1}-{2*N}):")
    print(f"      成功数量: {len(phase2_resolved)}")
    print(f"      成功的ID: {sorted(phase2_resolved)}")
    print()
    
    print(f"   Crossover之后 (报告 {2*N+1}-{3*N}):")
    print(f"      成功数量: {len(phase3_resolved)}")
    print(f"      成功的ID: {sorted(phase3_resolved)}")
    print()
    
    # Self-evolve之后的总成功（包括替换和crossover）
    phase_after_resolved = phase2_resolved | phase3_resolved
    print(f"   Self-evolve之后总计 (报告 {N+1}-{3*N}):")
    print(f"      成功数量: {len(phase_after_resolved)}")
    print(f"      成功的ID: {sorted(phase_after_resolved)}")
    print()
    
    # 3. 总共成功的id数量（去重后的union，仅统计在common_ids中的）
    all_resolved = phase1_resolved | phase2_resolved | phase3_resolved
    all_ids = all_resolved  # 用于后续计算
    print("3. 总共成功的ID数量（所有阶段去重后的并集，仅统计在所有评估中都出现的instance）：")
    print("-" * 80)
    print(f"   总数: {len(all_resolved)} (这 {len(all_resolved)} 个instance在至少一个阶段成功)")
    print(f"   未成功的instance数量: {len(common_ids) - len(all_resolved)}")
    print()
    
    # 4. Self-evolve之前没成功，之后成功了的
    improved = phase_after_resolved - phase1_resolved
    print("4. Self-evolve之前没成功，之后成功了的实例：")
    print("-" * 80)
    print(f"   总数: {len(improved)}")
    print(f"   ID列表: {sorted(improved)}")
    print()
    
    # 在crossover阶段（最后一轮）成功的，但在之前没成功的
    improved_in_crossover = phase3_resolved - phase1_resolved
    print("   在Crossover阶段（最后一轮）成功的，但之前没成功的：")
    print(f"   总数: {len(improved_in_crossover)}")
    print(f"   ID列表: {sorted(improved_in_crossover)}")
    print()
    
    # 5. Self-evolve之前成功，之后不成功了的
    regressed = phase1_resolved - phase_after_resolved
    print("5. Self-evolve之前成功，之后不成功了的实例：")
    print("-" * 80)
    print(f"   总数: {len(regressed)}")
    print(f"   ID列表: {sorted(regressed)}")
    print()
    
    # 在crossover阶段失败的，但之前成功的
    # 相对于phase1，但在crossover失败的
    regressed_from_phase1_in_crossover = phase1_resolved - phase3_resolved
    # 在替换阶段成功但在crossover失败的
    regressed_from_replace_in_crossover = (phase1_resolved & phase2_resolved) - phase3_resolved
    print("   在Crossover阶段失败的，但之前成功的：")
    print(f"      总数（在phase1成功，但在crossover失败的）: {len(regressed_from_phase1_in_crossover)}")
    print(f"      ID列表: {sorted(regressed_from_phase1_in_crossover)}")
    print(f"      其中在替换阶段成功但在crossover失败的: {len(regressed_from_replace_in_crossover)}")
    if regressed_from_replace_in_crossover:
        print(f"      ID列表: {sorted(regressed_from_replace_in_crossover)}")
    print()
    
    # 6. 总结统计
    print(f"6. 总结统计（基于在所有评估中都出现的{len(common_ids)}个instance）：")
    print("-" * 80)
    print(f"   基准instance总数: {len(common_ids)} (在所有评估中都出现的instance)")
    print(f"   Self-evolve之前成功: {len(phase1_resolved)}/{len(common_ids)} = {len(phase1_resolved)/len(common_ids)*100:.1f}%")
    print(f"   Self-evolve之后成功: {len(phase_after_resolved)}/{len(common_ids)} = {len(phase_after_resolved)/len(common_ids)*100:.1f}%")
    print(f"   提升的实例数量: {len(improved)} (新增 {len(improved)} 个成功)")
    print(f"   退化的实例数量: {len(regressed)} (减少 {len(regressed)} 个成功)")
    net_improvement = len(phase_after_resolved) - len(phase1_resolved)
    print(f"   净提升: {net_improvement:+d} 个成功实例 ({net_improvement/len(common_ids)*100:+.1f}%)")
    print()
    
    # 7. 详细对比表格
    print("7. 详细对比（每个阶段的所有成功ID）：")
    print("-" * 80)
    print(f"{'Instance ID':<40} {'Before':<8} {'Replace':<8} {'Crossover':<8}")
    print("-" * 80)
    for instance_id in sorted(all_ids):
        before = "✓" if instance_id in phase1_resolved else "✗"
        replace = "✓" if instance_id in phase2_resolved else "✗"
        crossover = "✓" if instance_id in phase3_resolved else "✗"
        print(f"{instance_id:<40} {before:<8} {replace:<8} {crossover:<8}")
    print()

if __name__ == "__main__":
    main()

