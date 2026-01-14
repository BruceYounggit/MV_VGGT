# gpu_reservation_lowprio.py
# Linux + PyTorch 2.4.1 + CUDA 12.1 友好/可抢占占位：限制进程上限 + SIGUSR1 释放 + 自动监测
import signal
import threading
import time
from typing import Dict, List, Optional, Tuple

import torch

G = 1024 ** 3


def _mem_info_bytes(device: int):
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return int(free), int(total)


def _safe_capacity_bytes(device: int, reserve_gb: float):
    free, _ = _mem_info_bytes(device)
    return max(0, free - int(reserve_gb * G))


def occupy_gpus_low_priority(
        total_gb: Optional[float] = None,  # 目标总占用(GB)，与 per_gpu_gb 选其一
        per_gpu_gb: Optional[float] = None,  # 每卡目标(GB)
        max_gpus: Optional[int] = None,  # 最多使用多少张卡
        min_free_gb_per_gpu: float = 1.0,  # 每卡保留安全余量
        pick_from: Optional[List[int]] = None,  # 仅在这些卡里挑
        chunk_mb: int = 256,  # 分配粒度(越小越稳)
        set_fraction: Optional[float] = 0.9,  # 限制本进程可用上限(0~1)，建议 0.8~0.95
        auto_preempt: bool = True,  # 自动监测显存紧张后释放
        low_mem_threshold_gb: float = 1.0,  # 任一选中卡可用 < 阈值(GB) -> 释放
        check_interval_sec: float = 1.0,  # 监测周期(s)
) -> Tuple[Dict[int, List[torch.Tensor]], callable]:
    assert torch.cuda.is_available(), "CUDA 不可用"
    n_dev = torch.cuda.device_count()
    candidates = list(range(n_dev)) if pick_from is None else list(pick_from)
    assert candidates, "没有可用 GPU"

    # 限制本进程 allocator 上限（友好，不吃满）
    if set_fraction is not None:
        for d in candidates:
            try:
                torch.cuda.set_per_process_memory_fraction(set_fraction, device=d)
            except Exception:
                pass  # 某些驱动组合可能不支持，忽略即可

    # 选择最空闲的卡
    caps = [(d, _safe_capacity_bytes(d, min_free_gb_per_gpu)) for d in candidates]
    caps.sort(key=lambda x: x[1], reverse=True)
    if max_gpus is not None:
        caps = caps[:max_gpus]
    assert caps, "无可安全占用显存"

    # 生成分配计划（字节）
    plan: Dict[int, int] = {}
    if total_gb is None and per_gpu_gb is None:
        raise ValueError("请指定 total_gb 或 per_gpu_gb")
    if total_gb is not None:
        remain = int(total_gb * G)
        total_safe = sum(cap for _, cap in caps)
        if total_safe == 0:
            raise RuntimeError("无可安全占用显存")
        for d, cap in caps:
            share = min(int(round(remain * (cap / total_safe))), cap)
            plan[d] = share
        # 细调到精确 remain
        diff = sum(plan.values()) - remain
        if diff > 0:
            for d, _ in caps:
                cut = min(plan[d], diff)
                plan[d] -= cut
                diff -= cut
                if diff == 0:
                    break
        elif diff < 0:
            for d, cap in caps:
                add = min(cap - plan[d], -diff)
                plan[d] += add
                diff += add
                if diff == 0:
                    break
    else:
        target = int(per_gpu_gb * G)
        for d, cap in caps:
            plan[d] = min(target, cap)

    allocations: Dict[int, List[torch.Tensor]] = {d: [] for d, _ in caps}
    chunk_bytes = max(int(chunk_mb * 1024 * 1024), 8 * 1024 * 1024)  # 最小8MB

    def _alloc_on(device: int, want: int) -> int:
        got, cur = 0, chunk_bytes
        while got < want and cur >= 8 * 1024 * 1024:
            need = want - got
            num = max(1, need // cur)
            for _ in range(int(num)):
                try:
                    with torch.cuda.device(device):
                        t = torch.empty(cur, dtype=torch.uint8, device=f"cuda:{device}")
                    allocations[device].append(t)
                    got += cur
                except RuntimeError:
                    break
            else:
                continue
            cur //= 2
        return got

    for d, _ in caps:
        got = _alloc_on(d, plan[d])
        print(f"[INFO] GPU{d}: plan {plan[d] / G:.2f}GB, got {got / G:.2f}GB")

    released = {"v": False}

    def release():
        if released["v"]:
            return
        released["v"] = True
        for d in list(allocations.keys()):
            for t in allocations[d]:
                del t
            allocations[d] = []
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize(d)
            except Exception:
                pass
        print("[INFO] reservations released")

    # SIGUSR1 抢占：kill -USR1 <pid>
    def _sig_handler(signum, frame):
        print("[PREEMPT] SIGUSR1 received -> releasing")
        release()

    signal.signal(signal.SIGUSR1, _sig_handler)

    # 自动监测：任一选中卡可用 < 阈值 -> 释放
    if auto_preempt:
        def _watch():
            while not released["v"]:
                for d, _ in caps:
                    free, _t = _mem_info_bytes(d)
                    if free < int(low_mem_threshold_gb * G):
                        print(f"[PREEMPT] low free on GPU{d}: {free / G:.2f}GB < {low_mem_threshold_gb}GB -> releasing")
                        release()
                        return
                time.sleep(check_interval_sec)

        threading.Thread(target=_watch, daemon=True).start()

    return allocations, release


def _parse_gpus(s: str):
    s = s.strip()
    if not s:
        return None
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return out or None


# 简单命令行演示：python gpu_reservation_lowprio.py 80
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("total_gb", type=float, nargs="?", default=0.0, help="占用总量(GB)，为0则使用 --per-gpu-gb")
    p.add_argument("--per-gpu-gb", type=float, default=400, help="每卡占用(GB)")
    p.add_argument("--max-gpus", type=int, default=8)
    p.add_argument("--reserve", type=float, default=1.0, help="每卡保留的安全余量(GB)")
    p.add_argument("--fraction", type=float, default=0.9, help="进程可用显存上限比例(0~1)")
    p.add_argument("--gpus", type=str, default="2,3,4,5,6,7",
                   help="指定设备号（逗号分隔），例如: --gpus 2,3,4,5,6,7")
    args = p.parse_args()
    pick_from = _parse_gpus(args.gpus)
    print(f'The process will be limited to use at most {args.fraction * 100:.1f}% of each GPU memory.'
          f'Running on GPUs: {pick_from if pick_from is not None else "all available ones"}')
    allocs, release = occupy_gpus_low_priority(
        total_gb=(args.total_gb if args.total_gb > 0 else None),
        per_gpu_gb=(args.per_gpu_gb if args.per_gpu_gb > 0 else None),
        max_gpus=args.max_gpus,
        min_free_gb_per_gpu=args.reserve,
        set_fraction=args.fraction,
        pick_from=pick_from
    )

    print("[INFO] occupying... press Ctrl+C to exit. Send SIGUSR1 to preempt.")
    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        pass
    finally:
        release()
