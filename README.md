# GPU Hungarian：GPU 批次匈牙利演算法

用 CUDA（透過 CuPy）**同時求解大量的線性指派問題**（Hungarian／Kuhn-Munkres，O(n³) 最短增廣路徑版本）。

典型用途：有上千個 512×512 的雙隨機矩陣 P（例如 Sinkhorn 的輸出），要把每一個都轉成讓總機率最大的排列。
重點是**批次**：一個 CUDA block 負責一個矩陣，多個矩陣在 GPU 的各個 SM 上同時求解。

## 目錄結構

```
gpu_hungarian/                 函式庫
├── hungarian_batch_v2.py      ★ 主力 kernel：批次、暫存器 + shared memory、warp shuffle 歸約、支援 float32/float64
├── hungarian_parallel.py      solve_batch()：GPU／CPU 多執行緒／混合 (hybrid) 模式的統一介面
├── gpu_batch_blocks.py        v1 批次 kernel (一個 CUDA block 解一個矩陣) + 批次 Gumbel-Sinkhorn
├── hungarian_gpu.py           單一矩陣版本：一個 kernel、一個 block、1024 thread 平行找最小值
└── gumbel_hungarian_gpu.py    最早的版本：Gumbel-Sinkhorn + 教科書式 Hungarian (覆蓋線法，匹配部分在 CPU)

scripts/                       驗證與效能比較
├── verify_hungarian.py        正確性測試：合法性 + 最佳性 (小矩陣用暴力法、大矩陣和 SciPy 比對)
├── hungarian_single_block.py  解 1 個或少量 512×512 矩陣並逐一驗證，也可讀自己的 .npy
├── hungarian_2048.py          2048×2048 版本，依 GPU 剩餘記憶體自動分批
├── hungarian_2048_compare.py  2048×2048：CPU 多執行緒 vs GPU (多個 CUDA stream，讓傳輸與計算重疊)
└── hungarian_parallel_bench.py  512×512 效能比較：CPU 序列／多執行緒／多行程 vs GPU v1／v2
```

演進順序：`gumbel_hungarian_gpu` → `hungarian_gpu`（單一矩陣）→ `gpu_batch_blocks`（v1 批次）→ `hungarian_batch_v2`（最佳化批次）。

## 安裝

需要 NVIDIA GPU 與 CUDA 12.x。

```bash
pip install -r requirements.txt
```

## 使用

```python
import numpy as np
from gpu_hungarian import solve_batch

P = ...                                   # (B, n, m) 機率矩陣，n <= m
assign = solve_batch(-P)                  # 最小化 -P = 最大化總機率；assign[b, i] = 第 b 個矩陣第 i 列分到的行
assign = solve_batch(cost, mode="gpu")    # mode: "hybrid" (預設) / "gpu" / "cpu" / "seq"
```

直接呼叫 kernel：

```python
import cupy as cp
from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
assign = hungarian_batch_v2(cp.asarray(cost), dtype=cp.float32, threads=128)   # 回傳 cupy (B, n)
```

注意：GeForce 顯卡 float64 的速度只有 float32 的 1/64，建議用 float32。如果成本是機率，請用 `-P` 而不是 `1-P`，
否則 P 很小時 (例如 2048×2048 平均約 1/2048) 在 float32 下會失去精度。

## 執行腳本

在 repo 根目錄執行：

```bash
python -W ignore scripts/verify_hungarian.py                                   # 正確性測試 (共 45 項)
python -W ignore scripts/hungarian_single_block.py --blocks 20
python -W ignore scripts/hungarian_single_block.py --n 5 --blocks 10           # 小矩陣，會加上暴力法驗證
python -W ignore scripts/hungarian_2048.py --blocks 4
python -W ignore scripts/hungarian_2048_compare.py --blocks 40
python -W ignore scripts/hungarian_parallel_bench.py --blocks 1024
```

## 效能

`hungarian_parallel_bench.py --blocks 1024`：1024 個隨機 512×512 雙隨機矩陣，
環境為 RTX 3050 Ti Laptop (4 GB) + Intel i7-14700 (28 執行緒)：

| 方法 | 時間 (s) | blocks/s | 加速 |
|---|---:|---:|---:|
| CPU 序列 (SciPy) | 2.39 | 428 | 1.0× |
| **CPU 多執行緒 ×28** | **0.23** | **4533** | **10.6×** |
| CPU 多行程 ×20 | 2.47 | 414 | 1.0× |
| GPU v1 | 1.23 | 831 | 1.9× |
| GPU v2 float64 | 0.80 | 1285 | 3.0× |
| GPU v2 float32，256 threads | 0.45 | 2291 | 5.4× |

每種方法的結果都和 SciPy 的最佳總成本一致。

在這組隨機矩陣上，CPU 多執行緒比 GPU 快；如果矩陣比較難解 (增廣路徑長、每個矩陣要算比較久)，
GPU 批次的優勢會比較明顯。`solve_batch` 的 hybrid 模式讓 GPU 和 CPU 多執行緒同時分工 (預設 GPU 分 60%)，
最佳比例依硬體和矩陣而定，可以用 `gpu_fraction` 參數調整。
