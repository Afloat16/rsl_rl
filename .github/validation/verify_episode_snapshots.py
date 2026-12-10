import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def cases(path):
    return list(ElementTree.parse(path).getroot().iter("testcase"))


mode = sys.argv[1]
if mode == "negative":
    assert int(os.environ["TEST_STATUS"]) == 1
    tests = cases(sys.argv[2])
    assert len(tests) == 2
    for test in tests:
        assert test.get("name", "").startswith("test_episode_metrics_snapshot_reused_environment_buffers[")
        assert test.find("error") is None and test.find("skipped") is None
        failure = test.find("failure")
        assert failure is not None
        message = failure.get("message", "") + (failure.text or "")
        assert "Expected 2.0 but got 6.0" in message, message
    print("Current main: both ownership regressions fail because the original scalar buffer was overwritten.")
elif mode == "suite":
    tests = cases(sys.argv[2])
    assert tests and all(test.find("failure") is None and test.find("error") is None for test in tests)
    snapshot = [test for test in tests if test.get("name", "").startswith(
        "test_episode_metrics_snapshot_reused_environment_buffers[")]
    image = [test for test in tests if test.get("name") == "test_latest_image_of_each_tag_is_logged_once"]
    assert len(snapshot) == 2 and len(image) == 1
    assert all(test.find("skipped") is None for test in snapshot + image)
    skipped = [test.get("name") for test in tests if test.find("skipped") is not None]
    print(json.dumps({"tests": len(tests), "passed": len(tests) - len(skipped), "skipped": skipped}))
elif mode == "benchmark":
    import torch
    from rsl_rl.utils.logger import Logger

    torch.set_num_threads(1)
    metric_count = 30
    num_envs = 4096
    steps = 24
    metrics = {f"metric_{i}": torch.tensor(float(i)) for i in range(metric_count)}
    dones = torch.zeros(num_envs, dtype=torch.bool)

    def logger():
        result = Logger(None, {"num_steps_per_env": steps}, {}, num_envs, False, 1, 0, "cpu")
        result.writer = object()
        return result

    def collect(instance, extras, count):
        for _ in range(count):
            instance.process_env_step(dones, extras, {})
        instance.ep_extras.clear()
        instance._pending_sums.clear()

    def operators(extras):
        instance = logger()
        with torch.inference_mode():
            collect(instance, extras, 5)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                instance.process_env_step(dones, extras, {})
        return {entry.key: entry.count for entry in profile.key_averages()}

    empty_ops = operators({})
    metric_ops = operators({"episode": metrics})
    instance = logger()
    samples = []
    with torch.inference_mode():
        collect(instance, {"episode": metrics}, 24)
        for _ in range(150):
            started = time.perf_counter_ns()
            collect(instance, {"episode": metrics}, steps)
            samples.append((time.perf_counter_ns() - started) / steps / 1000)

    result = {
        "source": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "logger_blob": git("hash-object", "rsl_rl/utils/logger.py"),
        "torch": torch.__version__,
        "python": sys.version,
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "metric_count": metric_count,
        "num_envs": num_envs,
        "steps_per_iteration": steps,
        "threads": torch.get_num_threads(),
        "median_cpu_us_per_step": statistics.median(samples),
        "min_cpu_us_per_step": min(samples),
        "max_cpu_us_per_step": max(samples),
        "operator_counts_with_metrics": metric_ops,
        "operator_counts_without_metrics": empty_ops,
        "metric_operator_delta": {key: metric_ops.get(key, 0) - empty_ops.get(key, 0)
                                  for key in ["aten::clone", "aten::copy_", "aten::stack", "aten::cat"]},
    }
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
elif mode == "compare":
    before = json.loads(Path(sys.argv[2]).read_text())
    after = json.loads(Path(sys.argv[3]).read_text())
    assert before["source"] == os.environ["MERGED_SOURCE"]
    assert after["source"] == os.environ["CANDIDATE"]
    for key in ["torch", "python", "device", "metric_count", "num_envs", "steps_per_iteration", "threads"]:
        assert before[key] == after[key], key
    old = before["metric_operator_delta"]
    new = after["metric_operator_delta"]
    assert old["aten::clone"] == before["metric_count"] == 30, old
    assert new["aten::clone"] == 0, new
    assert new["aten::stack"] == old["aten::stack"] + 1, (old, new)
    assert new["aten::copy_"] < old["aten::copy_"], (old, new)
    print(json.dumps({"before": old, "after": new,
                      "before_median_cpu_us": before["median_cpu_us_per_step"],
                      "after_median_cpu_us": after["median_cpu_us_per_step"],
                      "cuda_measured": False}, indent=2))
else:
    raise ValueError(mode)
