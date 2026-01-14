import argparse
import time
import torch


def occupy_gpu_memory(gpu_id: int, mem_gb: float, dtype: torch.dtype):
    torch.cuda.set_device(gpu_id)

    bytes_per_element = torch.tensor([], dtype=dtype).element_size()
    total_bytes = int(mem_gb * 1024 ** 3)
    num_elements = total_bytes // bytes_per_element

    print(
        f"[GPU {gpu_id}] Allocating ~{mem_gb} GB "
        f"({num_elements:,} elements, dtype={dtype})"
    )

    tensor = torch.empty(
        num_elements,
        device=f"cuda:{gpu_id}",
        dtype=dtype
    )

    # 做一次无意义计算，nvidia-smi 看起来更像“训练中”
    tensor = tensor * 1.0000001

    torch.cuda.synchronize()
    print(f"[GPU {gpu_id}] Allocation done")

    return tensor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Occupy GPU memory (for testing / locking GPUs)"
    )

    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        required=True,
        help="GPU ids, e.g. --gpus 0 1 2"
    )

    parser.add_argument(
        "--memory",
        type=float,
        nargs="+",
        required=True,
        help="Memory size in GB. Either one value or same length as --gpus"
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32"],
        help="Tensor dtype (default: float16)"
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Dummy compute interval (seconds), keep process alive"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if len(args.memory) == 1:
        mem_list = args.memory * len(args.gpus)
    elif len(args.memory) == len(args.gpus):
        mem_list = args.memory
    else:
        raise ValueError(
            "--memory must have length 1 or same length as --gpus"
        )

    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    holders = []
    for gpu_id, mem_gb in zip(args.gpus, mem_list):
        holders.append(occupy_gpu_memory(gpu_id, mem_gb, dtype))

    print("All allocations done. Process will stay alive.")
    print("Press Ctrl+C to exit and release GPU memory.")

    try:
        while True:
            # 定期做点计算，让 nvidia-smi 看起来像活跃进程
            for t in holders:
                t.add_(1e-6)
            torch.cuda.synchronize()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Exiting, releasing GPU memory...")

if __name__ == "__main__":
    main()
