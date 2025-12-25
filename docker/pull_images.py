import subprocess
import sys
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

def pull_image(image: str, index: int, total: int) -> tuple[str, bool]:
    print(f"[{index}/{total}] 正在拉取 {image} ...")
    try:
        subprocess.run(["docker", "pull", image], check=True, capture_output=True)
        print(f"[{index}/{total}] ✓ 拉取成功 {image}")
        return image, True
    except subprocess.CalledProcessError as e:
        print(f"[{index}/{total}] ✗ 拉取失败 {image}: {e}")
        return image, False

def main():
    task_dir = Path(__file__).parent
    docker_id_file = task_dir / "swesmith_docker.id"

    if not docker_id_file.exists():
        print(f"错误: 找不到文件 {docker_id_file}")
        sys.exit(1)

    # Read and filter empty lines
    images = [line.strip() for line in docker_id_file.read_text().splitlines() if line.strip()]
    # images = random.shuffle(images)
    # images = random.sample(images, 50)

    print(f"发现 {len(images)} 个镜像需要拉取。")

    max_workers = 6
    success_count = 0
    failed_images = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(pull_image, image, i + 1, len(images)): image
                for i, image in enumerate(images)
            }

            for future in as_completed(futures):
                image, success = future.result()
                if success:
                    success_count += 1
                else:
                    failed_images.append(image)

    except KeyboardInterrupt:
        print("\n操作已取消")
        sys.exit(1)

    print(f"\n完成: {success_count}/{len(images)} 个镜像拉取成功")
    if failed_images:
        print(f"失败的镜像: {len(failed_images)} 个")
        for img in failed_images:
            print(f"  - {img}")

if __name__ == "__main__":
    main()

