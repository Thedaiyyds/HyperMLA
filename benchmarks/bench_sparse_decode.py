import itertools
import statistics

import torch
import hypermla

from tests.upstream import lib


def benchmark(fn, warmup=20, repeat=100, rounds=5):
    # Warmup
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    times = []

    # Measurement
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(repeat):
            fn()

        end.record()
        end.synchronize()

        elapsed_ms = start.elapsed_time(end)
        times.append(elapsed_ms / repeat)

    return statistics.median(times)


@torch.inference_mode()
def run_case(b, s_q, topk):
    p = lib.RawTestParamForDecode(
        b=b,
        h_q=64,
        s_q=s_q,
        h_kv=1,
        s_kv=topk * 2,
        is_varlen=False,
        topk=topk,
        block_size=64,
        enable_attn_sink=False,
        have_topk_length=False,
        seed=0,
    ).to_test_param()

    # Generate inputs outside timing
    default_dtype = torch.get_default_dtype()

    try:
        torch.set_default_dtype(torch.bfloat16)

        with torch.device("cuda:0"):
            t = lib.generate_testcase_for_decode(p)
    finally:
        torch.set_default_dtype(default_dtype)

    q = t.q
    kv_cache = t.kv_scope.get_kvcache_for_flash_mla()
    indices = t.kv_scope.indices_in_kvcache

    def fn():
        return hypermla.sparse_decode(
            q,
            kv_cache,
            indices,
            t.sm_scale,
        )

    latency_ms = benchmark(fn)
    latency_s = latency_ms / 1000

    # Logical KV bytes
    kv_bytes = b * s_q * topk * 528

    # Useful QK + PV FLOPs
    flops = 4 * b * s_q * 64 * topk * 512

    bandwidth = kv_bytes / latency_s / 1e9
    tflops = flops / latency_s / 1e12

    print(
        f"{b:>4} "
        f"{s_q:>4} "
        f"{topk:>6} "
        f"{latency_ms * 1000:>12.2f} "
        f"{bandwidth:>12.2f} "
        f"{tflops:>12.3f}"
    )


def main():
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    print(
        f"{'B':>4} "
        f"{'Sq':>4} "
        f"{'TopK':>6} "
        f"{'Latency(us)':>12} "
        f"{'KV GB/s':>12} "
        f"{'TFLOPS':>12}"
    )

    for b, s_q, topk in itertools.product(
        [1, 4, 16, 64],
        [1, 4],
        [64, 128, 512, 2048],
    ):
        run_case(b, s_q, topk)


if __name__ == "__main__":
    main()