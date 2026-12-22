"""An outer memory ceiling for the test process itself, independent of the code under test.

The qualification sandbox bounds what candidates use, but a test of a deliberately broken sandbox (a mutant that drops
the cgroup scope, say) runs that broken code in this process. On 2026-12-22 such a mutant left a mocked Popen's stream
draining forever and the test runner grew to 23.5 GiB, exhausting swap and triggering a global OOM on Helix. This
lowers only the soft RLIMIT_AS of the test process (children inherit it and may lower it further; the sandbox's own
prlimit still applies), so a runaway test fails with MemoryError instead of taking the host down.

HAMLLM_TEST_AS_BYTES overrides the ceiling; 0 disables it.
"""
import os
import resource

CEILING = int(os.environ.get("HAMLLM_TEST_AS_BYTES", 8 << 30))


def apply(ceiling=CEILING):
    if ceiling <= 0:
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    target = ceiling if hard == resource.RLIM_INFINITY else min(ceiling, hard)
    if soft == resource.RLIM_INFINITY or soft > target:
        resource.setrlimit(resource.RLIMIT_AS, (target, hard))


apply()
