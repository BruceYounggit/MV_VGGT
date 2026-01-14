#!/usr/bin/env bash
# gpu_preempt_watch.sh
set -euo pipefail

# 默认参数
PID=""
GPUS="4,5,6,7"                       # 形如 "0,1,2"; 为空则监控所有可见 GPU
INTERVAL="1"                  # 监测周期（秒）
FREE_TH_GB="3"                # 可用显存阈值（GB），<=0 表示禁用该条件
WHITELIST=""                  # 允许存在的其它进程 PIDs，形如 "123,456"
TRIGGER_ON_FOREIGN=1          # 1=有“外部进程”即触发；0=不看此条件
EXIT_AFTER_TRIGGER=0          # 1=触发后退出；0=持续监控（可反复触发）

usage() {
  cat <<EOF
Usage: $0 --pid <reservation_pid> [--gpus 0,1,2] [--interval 1] [--free-threshold-gb 1] [--whitelist 123,456] [--no-foreign-trigger] [--stay]
  --pid                 需要发 SIGUSR1 的占位进程 PID（必选）
  --gpus                监控的 GPU 列表（默认全部可见）
  --interval            监测周期秒，默认 1
  --free-threshold-gb   任一监控 GPU 可用显存 < 阈值则触发；<=0 关闭该条件，默认 1
  --whitelist           允许的其它进程 PIDs（逗号分隔）
  --no-foreign-trigger  不因外部进程出现而触发（仅按显存阈值触发）
  --stay                触发后不退出，继续守望（默认触发后退出）
EOF
}

# 解析参数
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pid) PID="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --interval) INTERVAL="$2"; shift 2;;
    --free-threshold-gb) FREE_TH_GB="$2"; shift 2;;
    --whitelist) WHITELIST="$2"; shift 2;;
    --no-foreign-trigger) TRIGGER_ON_FOREIGN=0; shift;;
    --stay) EXIT_AFTER_TRIGGER=0; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

[[ -z "$PID" ]] && { echo "ERROR: --pid is required"; exit 1; }
if ! ps -p "$PID" >/dev/null 2>&1; then
  echo "ERROR: process $PID not found"
  exit 1
fi

# 构造 GPU 过滤
GPU_FILTER=()
if [[ -n "$GPUS" ]]; then
  IFS=',' read -r -a GPU_ARR <<< "$GPUS"
  for g in "${GPU_ARR[@]}"; do GPU_FILTER+=("$g"); done
else
  # 读取全部可见 GPU 索引
  mapfile -t GPU_FILTER < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
fi

# 白名单集合
WL_SET="${WHITELIST//,/ }"

echo "[INFO] Watching GPUs: ${GPU_FILTER[*]}; pid=$PID; free_th=${FREE_TH_GB}GB; interval=${INTERVAL}s"
echo "[INFO] Whitelist PIDs: ${WL_SET}"

trigger_release() {
  echo "[PREEMPT] Trigger -> send SIGUSR1 to PID $PID"
  kill -USR1 "$PID" || true
  if [[ "$EXIT_AFTER_TRIGGER" -eq 1 ]]; then
    echo "[PREEMPT] Exit after trigger."
    exit 0
  fi
}

while true; do
  # 条件 A：外部进程出现（非白名单且非占位 PID）
  if [[ "$TRIGGER_ON_FOREIGN" -eq 1 ]]; then
    # 查询所有计算进程（全卡），可能重复 pid 多次；去重
    mapfile -t PIDS < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sort -u || true)
    for p in "${PIDS[@]:-}"; do
      [[ -z "$p" ]] && continue
      # 跳过自身和白名单
      skip=0
      if [[ "$p" == "$PID" ]]; then skip=1; fi
      for w in $WL_SET; do [[ "$p" == "$w" ]] && { skip=1; break; }; done
      # 仅检查监控的 GPU 上是否有该 pid（过滤到其它卡的无关进程）
      if [[ "$skip" -eq 0 ]]; then
        # 查询该 pid 正在使用的 GPU 索引
        mapfile -t P_GPUS < <(nvidia-smi pmon -c 1 2>/dev/null \
          | awk 'NR>2 && $1~/[0-9]+/ {print $1" "$2}' \
          | awk -v pid="$p" '{if($2==pid) print $1}' | sort -u || true)
        for pg in "${P_GPUS[@]:-}"; do
          for g in "${GPU_FILTER[@]}"; do
            if [[ "$pg" == "$g" ]]; then
              echo "[PREEMPT] foreign pid=$p detected on GPU$g"
              trigger_release
              break 3
            fi
          done
        done
      fi
    done
  fi

  # 条件 B：任一监控 GPU 的可用显存低于阈值
  if (( $(echo "$FREE_TH_GB > 0" | bc -l) )); then
    # 取可用显存（MiB），转换为 GiB
    mapfile -t FREE_MB < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ' || true)
    for g in "${GPU_FILTER[@]}"; do
      fm="${FREE_MB[$g]}"
      [[ -z "$fm" ]] && continue
      free_gb=$(awk -v mb="$fm" 'BEGIN{printf "%.2f", mb/1024.0}')
      comp=$(awk -v a="$free_gb" -v b="$FREE_TH_GB" 'BEGIN{print (a<b)?"1":"0"}')
      if [[ "$comp" -eq 1 ]]; then
        echo "[PREEMPT] GPU$g free=${free_gb}GB < ${FREE_TH_GB}GB"
        trigger_release
        break
      fi
    done
  fi

  sleep "$INTERVAL"
done
