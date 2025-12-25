"""Docker container runner for patch evaluation.

Migrated from SWE-bench/SWE-smith harness.
Follows official SWE-bench evaluation pattern exactly.

Note: This module requires the 'docker' package to be installed.
Install with: pip install docker
"""

from __future__ import annotations

import os
import re
import signal
import tarfile
import threading
import time
import traceback
import uuid
from logging import Logger, getLogger
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import docker
    from docker.models.containers import Container

from .constants import (
    APPLY_PATCH_FAIL,
    APPLY_PATCH_PASS,
    DEFAULT_TIMEOUT,
    DOCKER_PATCH,
    DOCKER_USER,
    DOCKER_WORKDIR,
    GIT_APPLY_CMDS,
    LOG_INSTANCE,
    LOG_TEST_OUTPUT,
    RUN_EVALUATION_LOG_DIR,
    TEST_OUTPUT_END,
    TEST_OUTPUT_START,
    TESTS_TIMEOUT,
    UTF8,
)


def get_modified_files(patch: str) -> list[str]:
    """Extract modified file paths from a patch."""
    pattern = r"diff --git a/.* b/(.*)"
    return re.findall(pattern, patch)


def copy_to_container(container: "Container", src: Path, dst: Path):
    """Copy a file from local to a docker container."""
    if os.path.dirname(dst) == "":
        raise ValueError(f"Destination path parent directory cannot be empty!, dst: {dst}")

    tar_path = src.with_suffix(".tar")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(src, arcname=dst.name)

    with open(tar_path, "rb") as tar_file:
        data = tar_file.read()

    container.exec_run(f"mkdir -p {dst.parent}")
    container.put_archive(os.path.dirname(dst), data)
    tar_path.unlink()


def exec_run_with_timeout(
    container: "Container",
    cmd: str,
    timeout: int | None = 60,
) -> tuple[str, bool, float]:
    """Run a command in a container with a timeout.
    
    Returns:
        Tuple of (output, timed_out, runtime)
    """
    exec_result = b""
    exec_id = None
    exception = None
    timed_out = False

    def run_command():
        nonlocal exec_result, exec_id, exception
        try:
            exec_id = container.client.api.exec_create(container.id, cmd)["Id"]
            exec_stream = container.client.api.exec_start(exec_id, stream=True)
            for chunk in exec_stream:
                exec_result += chunk
        except Exception as e:
            exception = e

    thread = threading.Thread(target=run_command)
    start_time = time.time()
    thread.start()
    thread.join(timeout)

    if exception:
        raise exception

    if thread.is_alive():
        if exec_id is not None:
            exec_pid = container.client.api.exec_inspect(exec_id)["Pid"]
            container.exec_run(f"kill -TERM {exec_pid}", detach=True)
        timed_out = True

    end_time = time.time()
    return exec_result.decode(), timed_out, end_time - start_time


def cleanup_container(
    client: "docker.DockerClient",
    container: "Container | None",
    logger: Logger | None = None,
):
    """Stop and remove a Docker container."""
    if not container:
        return

    container_id = container.id
    log_info = logger.info if logger else print
    log_error = logger.error if logger else print

    try:
        log_info(f"Attempting to stop container {container.name}...")
        container.stop(timeout=15)
    except Exception as e:
        log_error(f"Failed to stop container {container.name}: {e}. Trying to forcefully kill...")
        try:
            container_info = client.api.inspect_container(container_id)
            pid = container_info["State"].get("Pid", 0)
            if pid > 0:
                log_info(f"Forcefully killing container {container.name} with PID {pid}...")
                os.kill(pid, signal.SIGKILL)
        except Exception as e2:
            log_error(f"Failed to forcefully kill container {container.name}: {e2}")

    try:
        log_info(f"Attempting to remove container {container.name}...")
        container.remove(force=True)
        log_info(f"Container {container.name} removed.")
    except Exception as e:
        log_error(f"Failed to remove container {container.name}: {e}")
class DockerRunner:
    """Runner for executing patch evaluation in Docker containers.
    
    Note: Requires docker package to be installed.
    """

    def __init__(
        self,
        image_name: str,
        log_dir: Path = RUN_EVALUATION_LOG_DIR,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        import docker as docker_lib
        
        self.image_name = image_name
        self.log_dir = log_dir
        self.timeout = timeout
        self.client = docker_lib.from_env()
        self._docker = docker_lib  # Store for later use
        self.logger = getLogger(__name__)

    def run_patch_evaluation(
        self,
        instance_id: str,
        patch: str,
        test_command: str,
        run_id: str,
        checkout_commit: str | None = None,
        is_gold: bool = False,
        f2p_files: list[str] | None = None,
        p2p_files: list[str] | None = None,
        test_patch: str | None = None,
        test_directives: list[str] | None = None,
        repo: str = "",
        is_swesmith: bool = False,
    ) -> tuple[str | None, bool]:
        """Run patch evaluation in a container.
        
        Args:
            instance_id: The instance being evaluated
            patch: The patch to apply
            test_command: Command to run tests (without test files)
            run_id: Unique run identifier
            checkout_commit: Optional commit to checkout (base_commit for SWE-bench, instance_id for SWE-smith)
            is_gold: Whether this is a gold patch (apply in reverse for SWE-smith)
            f2p_files: Files containing F2P tests to revert after patch
            p2p_files: Files containing P2P tests to revert after patch
            test_patch: The test patch to apply (contains new test cases) - SWE-bench only
            test_directives: Test file paths to append to test_command
            repo: Repository name
            is_swesmith: Whether this is a SWE-smith instance
            
        Returns:
            Tuple of (test_output_path, timed_out)
        """
        container = None
        log_dir = self.log_dir / run_id / instance_id
        log_dir.mkdir(parents=True, exist_ok=True)

        container_name = f"miniswe-eval-{uuid.uuid4().hex[:8]}"
        log_file = log_dir / LOG_INSTANCE

        try:
            # Pull image if needed
            try:
                self.client.images.get(self.image_name)
            except self._docker.errors.ImageNotFound:
                self.client.images.pull(self.image_name)

            # Create and start container
            container = self.client.containers.create(
                image=self.image_name,
                name=container_name,
                user=DOCKER_USER,
                detach=True,
                command="tail -f /dev/null",
                platform="linux/x86_64",
                mem_limit="10g",
            )
            container.start()

            # SWE-smith: checkout to instance branch then HEAD~1 to restore test files
            if is_swesmith and checkout_commit:
                container.exec_run("git fetch", workdir=DOCKER_WORKDIR, user=DOCKER_USER)
                val = container.exec_run(
                    f"git checkout {checkout_commit}", workdir=DOCKER_WORKDIR, user=DOCKER_USER
                )
                if val.exit_code != 0:
                    self.logger.info(f"CHECKOUT FAILED: {val.output.decode(UTF8)[:200]}")
                    cleanup_container(self.client, container, self.logger)
                    return None, False
                # Checkout HEAD~1 to restore test files (they are removed in the latest commit)
                val = container.exec_run(
                    "git checkout HEAD~1", workdir=DOCKER_WORKDIR, user=DOCKER_USER
                )
                if val.exit_code != 0:
                    self.logger.info(f"CHECKOUT HEAD~1 FAILED: {val.output.decode(UTF8)[:200]}")
                    cleanup_container(self.client, container, self.logger)
                    return None, False

            # Apply prediction patch
            if patch and len(patch.strip()) > 0:
                # For SWE-smith, revert any changes to patch files first
                if is_swesmith:
                    changed_files = " ".join(get_modified_files(patch))
                    if changed_files:
                        container.exec_run(
                            f"git checkout -- {changed_files}",
                            workdir=DOCKER_WORKDIR,
                            user=DOCKER_USER,
                        )

                patch_file = log_dir / "patch.diff"
                patch_file.write_text(patch)
                copy_to_container(container, patch_file, Path(DOCKER_PATCH))

                applied = False
                last_error = ""
                for git_apply_cmd in GIT_APPLY_CMDS:
                    cmd = f"{git_apply_cmd} {DOCKER_PATCH}"
                    # SWE-smith gold patches are bug patches, so fix = reverse
                    if is_gold and is_swesmith:
                        cmd = f"{git_apply_cmd} --reverse {DOCKER_PATCH}"
                    
                    val = container.exec_run(cmd, workdir=DOCKER_WORKDIR, user=DOCKER_USER)
                    if val.exit_code == 0:
                        self.logger.info(f"{APPLY_PATCH_PASS}")
                        applied = True
                        break
                    last_error = val.output.decode(UTF8)

                if not applied:
                    self.logger.info(f"{APPLY_PATCH_FAIL}: {last_error[:200]}")
                    test_output_path = log_dir / LOG_TEST_OUTPUT
                    test_output_path.write_text(f"{APPLY_PATCH_FAIL}\n{last_error}")
                    cleanup_container(self.client, container, self.logger)
                    return str(test_output_path), False
                
                # SWE-smith: restore test files after patch application
                if is_swesmith:
                    test_files = (f2p_files or []) + (p2p_files or [])
                    if test_files:
                        container.exec_run(
                            f"git checkout -- {' '.join(test_files)}",
                            workdir=DOCKER_WORKDIR,
                            user=DOCKER_USER,
                        )
                        self.logger.info(f"SWE-smith: reverted {len(test_files)} test files")

            # Build eval script
            eval_script = self._build_eval_script(
                test_command=test_command,
                test_directives=test_directives,
                test_patch=test_patch,
                base_commit=checkout_commit,
                is_swesmith=is_swesmith,
            )

            eval_file = log_dir / "eval.sh"
            eval_file.write_text(eval_script)
            copy_to_container(container, eval_file, Path("/eval.sh"))

            # Run tests
            test_output, timed_out, runtime = exec_run_with_timeout(
                container,
                "/bin/bash /eval.sh",
                timeout=self.timeout,
            )

            self.logger.info(f"Test runtime: {runtime:.2f} seconds")

            test_output_path = log_dir / LOG_TEST_OUTPUT
            with open(test_output_path, "w") as f:
                f.write(test_output)
                if timed_out:
                    f.write(f"\n\n{TESTS_TIMEOUT}: {self.timeout} seconds exceeded")

            cleanup_container(self.client, container, self.logger)
            return str(test_output_path), timed_out

        except Exception as e:
            error_msg = f"Error evaluating {instance_id}: {e}\n{traceback.format_exc()}"
            self.logger.error(error_msg)
            cleanup_container(self.client, container, self.logger)
            return None, False

    def _build_eval_script(
        self,
        test_command: str,
        test_directives: list[str] | None,
        test_patch: str | None,
        base_commit: str | None,
        is_swesmith: bool = False,
    ) -> str:
        """Build the evaluation script.
        
        For SWE-bench: activate conda, apply test_patch, run tests.
        For SWE-smith: test_command already includes conda activation, just run tests.
        """
        HEREDOC_DELIMITER = "EOF_114329324912"
        env_name = "testbed"
        repo_directory = DOCKER_WORKDIR
        
        # Build full test command with directives
        full_test_command = test_command
        if test_directives:
            full_test_command = f"{test_command} {' '.join(test_directives)}"
        
        # Build eval commands
        eval_commands = [
            "#!/bin/bash",
            "set -uxo pipefail",
            f"cd {repo_directory}",
        ]
        
        # For SWE-bench, activate conda (SWE-smith test_command already includes it)
        if not is_swesmith:
            eval_commands.insert(2, "source /opt/miniconda3/bin/activate")
            eval_commands.insert(3, f"conda activate {env_name}")
            eval_commands.append(f"git config --global --add safe.directory {repo_directory}")
            
            # Build reset and apply commands for test_patch (SWE-bench only)
            if test_patch and base_commit:
                test_files = get_modified_files(test_patch)
                if test_files:
                    eval_commands.append(f"git checkout {base_commit} {' '.join(test_files)}")
                    eval_commands.append(f"git apply -v - <<'{HEREDOC_DELIMITER}'\n{test_patch}\n{HEREDOC_DELIMITER}")
        
        # Run tests
        eval_commands.extend([
            f": '{TEST_OUTPUT_START}'",
            full_test_command,
            f": '{TEST_OUTPUT_END}'",
        ])
        
        return "\n".join(eval_commands) + "\n"
