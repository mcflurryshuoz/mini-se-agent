"""Test script for patch evaluation with SWE-bench and SWE-smith.

Usage:
    python test_patch_eval.py --dataset swebench              # Test single instance
    python test_patch_eval.py --dataset swesmith              # Test single instance
    python test_patch_eval.py --dataset both                  # Test single instance from each
    python test_patch_eval.py --dataset swebench --all        # Test ALL instances
    python test_patch_eval.py --dataset swesmith --all        # Test ALL instances
    python test_patch_eval.py --ids-file ids_30.txt           # Test specific instances
"""

import json
from pathlib import Path

from datasets import load_dataset

from minisweagent.run.extra.swebench import get_swebench_docker_image_name
from minisweagent.se.patch_eval import evaluate_patch
from minisweagent.se.patch_eval.evaluator import get_test_directives_from_patch
from minisweagent.se.patch_eval.test_commands import get_test_command, is_swesmith_instance


def test_single_instance(instance: dict) -> dict:
    """Test a single instance (SWE-bench or SWE-smith) with its gold patch.
    
    Returns:
        dict with instance_id, resolved, and result details
    """
    instance_id = instance["instance_id"]
    is_swesmith = is_swesmith_instance(instance_id)
    
    # Parse FAIL_TO_PASS and PASS_TO_PASS
    fail_to_pass = instance.get("FAIL_TO_PASS", [])
    pass_to_pass = instance.get("PASS_TO_PASS", [])
    if isinstance(fail_to_pass, str):
        fail_to_pass = json.loads(fail_to_pass)
    if isinstance(pass_to_pass, str):
        pass_to_pass = json.loads(pass_to_pass)
    
    # Get image name and test command
    image_name = get_swebench_docker_image_name(instance)
    test_command = get_test_command(
        repo=instance.get("repo", ""),
        version=instance.get("version", ""),
        instance_id=instance_id,
    )
    
    # Get patches
    patch = instance.get("patch", "")
    test_patch = instance.get("test_patch", "")
    test_directives = get_test_directives_from_patch(test_patch, instance.get("repo", "")) if test_patch else []
    
    if not patch:
        return {"instance_id": instance_id, "resolved": False, "error": "No gold patch"}
    
    # For SWE-smith, use instance_id as checkout commit (branch name)
    checkout_commit = instance.get("base_commit")
    if is_swesmith:
        checkout_commit = instance_id
    
    # Run evaluation
    result = evaluate_patch(
        instance_id=instance_id,
        patch=patch,
        image_name=image_name,
        repo=instance.get("repo", ""),
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        run_id="test_batch",
        timeout=600,
        checkout_commit=checkout_commit,
        test_patch=test_patch,
        test_directives=test_directives,
        is_swesmith=is_swesmith,
    )
    
    return {
        "instance_id": instance_id,
        "resolved": result.get("resolved", False),
        "f2p_success": result.get("f2p_success", 0),
        "f2p_total": result.get("f2p_total", 0),
        "p2p_success": result.get("p2p_success", 0),
        "p2p_total": result.get("p2p_total", 0),
        "patch_applied": result.get("patch_successfully_applied", False),
    }


def test_all_instances(dataset_name: str = "swebench", count: int | None = None):
    """Test instances from a dataset.
    
    Args:
        dataset_name: Dataset to test ("swebench" or "swesmith")
        count: Number of instances to test (None = all)
    """
    print(f"\nLoading {dataset_name} dataset...")
    
    if dataset_name == "swebench":
        dataset = load_dataset(
            "princeton-nlp/SWE-bench_Verified",
            split="test",
            cache_dir="/data/harry/mini-swe-agent/datasets"
        )
    else:
        dataset = load_dataset(
            "SWE-bench/SWE-smith",
            split="train",
            cache_dir="/data/harry/mini-swe-agent/datasets"
        )
    
    instances = [dict(inst) for inst in dataset]
    
    if count is not None:
        instances = instances[:count]
        output_name = f"{dataset_name}_{count}"
    else:
        output_name = f"{dataset_name}_all"
    
    print(f"Testing {len(instances)} instances")
    return _test_instances(instances, output_name=output_name)


def test_instances_from_file(ids_file: str):
    """Test multiple instances from an IDs file."""
    ids_path = Path(ids_file)
    if not ids_path.exists():
        print(f"ERROR: File {ids_file} not found!")
        return
    
    # Read instance IDs
    instance_ids = [line.strip() for line in ids_path.read_text().splitlines() if line.strip()]
    print(f"Found {len(instance_ids)} instances to test")
    
    # Load dataset
    print("Loading SWE-bench dataset...")
    dataset = load_dataset(
        "princeton-nlp/SWE-bench_Verified",
        split="test",
        cache_dir="/data/harry/mini-swe-agent/datasets"
    )
    
    # Build lookup and filter
    dataset_lookup = {inst["instance_id"]: dict(inst) for inst in dataset}
    instances = []
    not_found = []
    for instance_id in instance_ids:
        if instance_id in dataset_lookup:
            instances.append(dataset_lookup[instance_id])
        else:
            not_found.append(instance_id)
            print(f"  ⚠️ Instance {instance_id} not found in dataset")
    
    return _test_instances(instances, output_name=ids_path.stem, not_found=not_found)


def _test_instances(instances: list[dict], output_name: str, not_found: list[str] | None = None):
    """Test a list of instances and report results."""
    not_found = not_found or []
    results = []
    passed = 0
    failed = 0
    
    for i, instance in enumerate(instances, 1):
        instance_id = instance["instance_id"]
        print(f"\n[{i}/{len(instances)}] Testing {instance_id}...")
        
        result = test_single_instance(instance)
        results.append(result)
        
        if result.get("resolved"):
            print(f"  ✅ RESOLVED (f2p: {result['f2p_success']}/{result['f2p_total']}, p2p: {result['p2p_success']}/{result['p2p_total']})")
            passed += 1
        else:
            print(f"  ❌ NOT RESOLVED (f2p: {result.get('f2p_success', 0)}/{result.get('f2p_total', 0)}, p2p: {result.get('p2p_success', 0)}/{result.get('p2p_total', 0)}, patch_applied: {result.get('patch_applied', False)})")
            failed += 1
    
    # Add not_found to results
    for instance_id in not_found:
        results.append({"instance_id": instance_id, "resolved": False, "error": "Not found"})
    
    total = len(instances) + len(not_found)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total: {total}")
    print(f"  Passed (gold patch resolved): {passed}")
    print(f"  Failed (gold patch NOT resolved): {failed}")
    if not_found:
        print(f"  Not found: {len(not_found)}")
    print(f"  Pass rate: {passed / total * 100:.1f}%")
    
    # List failed instances
    if failed > 0:
        print("\nFailed instances:")
        for r in results:
            if not r.get("resolved") and "error" not in r:
                print(f"  - {r['instance_id']}")
    
    # Save results
    results_file = Path(f"{output_name}.results.json")
    results_file.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to: {results_file}")
    
    return passed == len(instances)


def test_swebench_eval():
    """Test evaluation with SWE-bench instance: astropy__astropy-8707"""
    print("\n" + "=" * 60)
    print("Testing SWE-bench evaluation: astropy__astropy-8707")
    print("=" * 60)
    
    # Load SWE-bench dataset
    dataset = load_dataset(
        "princeton-nlp/SWE-bench_Verified",
        split="test",
        cache_dir="/data/harry/mini-swe-agent/datasets"
    )
    
    # Find the specific instance
    instance = None
    for inst in dataset:
        if inst["instance_id"] == "astropy__astropy-8707":
            instance = dict(inst)
            break
    
    if instance is None:
        print("ERROR: Instance astropy__astropy-8707 not found!")
        return False
    
    print(f"Instance ID: {instance['instance_id']}")
    print(f"Repo: {instance['repo']}")
    print(f"Version: {instance.get('version', 'N/A')}")
    
    # Parse FAIL_TO_PASS and PASS_TO_PASS (they are JSON strings in SWE-bench)
    fail_to_pass = instance.get("FAIL_TO_PASS", [])
    pass_to_pass = instance.get("PASS_TO_PASS", [])
    if isinstance(fail_to_pass, str):
        fail_to_pass = json.loads(fail_to_pass)
    if isinstance(pass_to_pass, str):
        pass_to_pass = json.loads(pass_to_pass)
    
    print(f"FAIL_TO_PASS: {fail_to_pass}")
    print(f"PASS_TO_PASS: {len(pass_to_pass)} tests")
    
    # Get image name and test command
    image_name = get_swebench_docker_image_name(instance)
    test_command = get_test_command(
        repo=instance.get("repo", ""),
        version=instance.get("version", ""),
        instance_id=instance.get("instance_id", ""),
    )
    
    print(f"Image: {image_name}")
    print(f"Test command: {test_command}")
    print(f"Base commit: {instance.get('base_commit', 'N/A')}")
    
    # Use the gold patch for testing (should pass all tests)
    patch = instance.get("patch", "")
    if not patch:
        print("ERROR: No gold patch found!")
        return False
    
    # Get test_patch (contains new test cases)
    test_patch = instance.get("test_patch", "")
    test_directives = get_test_directives_from_patch(test_patch, instance.get("repo", ""))
    
    print(f"\nApplying gold patch ({len(patch)} chars)...")
    print(f"Test patch: {len(test_patch)} chars")
    print(f"Test directives: {test_directives}")
    
    # Run evaluation
    log_dir = Path("/data/harry/mini-se-agent/test_eval_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    result = evaluate_patch(
        instance_id=instance["instance_id"],
        patch=patch,
        image_name=image_name,
        repo=instance.get("repo", ""),
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        run_id="test_swebench",
        timeout=600,
        checkout_commit=instance.get("base_commit"),
        test_patch=test_patch,
        test_directives=test_directives,
    )
    
    print("\n--- Evaluation Result ---")
    print(json.dumps(result, indent=2))
    
    # Gold patch should resolve the issue
    if result.get("resolved"):
        print("\n✅ SUCCESS: Gold patch resolved the issue!")
        return True
    else:
        print("\n⚠️ WARNING: Gold patch did not resolve (check if this is expected)")
        return False


def test_swesmith_eval():
    """Test evaluation with SWE-smith instance"""
    print("\n" + "=" * 60)
    print("Testing SWE-smith evaluation")
    print("=" * 60)
    
    # Load SWE-smith dataset
    dataset = load_dataset(
        "SWE-bench/SWE-smith",
        split="train",
        cache_dir="/data/harry/mini-swe-agent/datasets"
    )
    
    # Find an instance with small number of tests for quick testing
    instance = None
    for inst in dataset:
        fail_to_pass = inst.get("FAIL_TO_PASS", [])
        if isinstance(fail_to_pass, list) and 1 <= len(fail_to_pass) <= 3:
            # Prefer Python repos
            if "python" in inst.get("repo", "").lower() or "__" in inst["instance_id"]:
                instance = dict(inst)
                break
    
    if instance is None:
        # Fallback to first instance
        instance = dict(dataset[0])
    
    print(f"Instance ID: {instance['instance_id']}")
    print(f"Repo: {instance.get('repo', 'N/A')}")
    
    # SWE-smith FAIL_TO_PASS is already a list
    fail_to_pass = instance.get("FAIL_TO_PASS", [])
    pass_to_pass = instance.get("PASS_TO_PASS", [])
    
    print(f"FAIL_TO_PASS: {fail_to_pass}")
    print(f"PASS_TO_PASS: {len(pass_to_pass)} tests")
    
    # Get image name and test command
    image_name = get_swebench_docker_image_name(instance)
    test_command = get_test_command(
        repo=instance.get("repo", ""),
        version=instance.get("version", ""),
        instance_id=instance.get("instance_id", ""),
    )
    
    print(f"Image: {image_name}")
    print(f"Test command: {test_command[:100]}...")
    
    # Use the gold patch for testing
    patch = instance.get("patch", "")
    if not patch:
        print("ERROR: No gold patch found!")
        return False
    
    # Get test_patch if available (may not be present in SWE-smith)
    test_patch = instance.get("test_patch", "")
    test_directives = get_test_directives_from_patch(test_patch, instance.get("repo", "")) if test_patch else []
    
    print(f"\nApplying gold patch ({len(patch)} chars)...")
    if test_patch:
        print(f"Test patch: {len(test_patch)} chars")
        print(f"Test directives: {test_directives}")
    
    # Run evaluation
    # SWE-smith uses instance_id as checkout commit (branch name)
    checkout_commit = instance.get("base_commit") or instance["instance_id"]
    
    result = evaluate_patch(
        instance_id=instance["instance_id"],
        patch=patch,
        image_name=image_name,
        repo=instance.get("repo", ""),
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        run_id="test_swesmith",
        timeout=300,
        checkout_commit=checkout_commit,
        test_patch=test_patch,
        test_directives=test_directives,
        is_swesmith=True,
    )
    
    print("\n--- Evaluation Result ---")
    print(json.dumps(result, indent=2))
    
    if result.get("resolved"):
        print("\n✅ SUCCESS: Gold patch resolved the issue!")
        return True
    else:
        print("\n⚠️ WARNING: Gold patch did not resolve (check if this is expected)")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test patch evaluation")
    parser.add_argument(
        "--dataset",
        choices=["swebench", "swesmith", "both"],
        default=None,
        help="Which dataset to test"
    )
    parser.add_argument(
        "--ids-file",
        type=str,
        default=None,
        help="File containing instance IDs to test (one per line)"
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=None,
        help="Number of instances to test (default: 1 for single, all for --all)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Test all instances in the dataset"
    )
    args = parser.parse_args()
    
    if args.ids_file:
        test_instances_from_file(args.ids_file)
    elif args.dataset:
        if args.all or args.count:
            # Test multiple instances
            if args.dataset in ("swebench", "both"):
                test_all_instances("swebench", count=args.count)
            if args.dataset in ("swesmith", "both"):
                test_all_instances("swesmith", count=args.count)
        else:
            # Test single instance
            results = {}
            if args.dataset in ("swebench", "both"):
                results["swebench"] = test_swebench_eval()
            if args.dataset in ("swesmith", "both"):
                results["swesmith"] = test_swesmith_eval()
            
            print("\n" + "=" * 60)
            print("SUMMARY")
            print("=" * 60)
            for name, success in results.items():
                status = "✅ PASSED" if success else "❌ FAILED"
                print(f"  {name}: {status}")
    else:
        parser.print_help()
