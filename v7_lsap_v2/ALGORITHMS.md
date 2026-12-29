# 原理與程式碼說明

## 1. 共同原理

找排列使 Σ c[i,j] 最小。給每列一個數 u[i]、每欄一個數 v[j]，滿足：

1. 對所有 i、j：`c[i,j] - u[i] - v[j] >= 0`
2. 已配對的格子：`c[i,j] - u[i] - v[j] = 0`

由條件 1，任何排列的總成本都至少是 Σu + Σv；條件 2 讓目前的配對等於這個下界，所以最佳。
（長方形矩陣另需：沒配對的欄 v = 0，其餘 v <= 0。）

**最短增廣路徑** [1][2]：一次加入一列，用 Dijkstra 找最近的空欄，再沿路徑換配對。每一步是「讀一列成本 → 更新距離 → 找最近的欄」。

## 2. v7：`hungarian_batch_v7.py`

一個 CUDA block 解一個矩陣，很多矩陣同時算。主程式 `sap7`（114~250 行）：

| 行號 | 內容 |
|---|---|
| 128~137 | 決定列的處理順序 |
| 183~193 | 每個 thread 更新自己負責的欄：`r = x + (mv - u[i0] - v[j])` |
| 194~211 | 找最小值：先 warp 內、再跨 warp，每步只同步一次 |
| 213 | 從 `k` 拆出欄號和下一列 |
| 220~223 | 標記選中的欄 |
| 233~240 | 找到空欄後才一次更新 u、v |
| 242~245 | 沿 `way` 回溯，更新配對 |

| 設計 | 來源 |
|---|---|
| 最後才更新 u、v；同分時先選空欄 | SciPy [1] |
| 把（是否已配對、欄號、配對的列）包進一個 32 位元整數（172 行） | v4 的設計 |
| `__reduce_min_sync` 硬體歸約（59 行），float 先轉成保序整數（57 行） | [3][4] |
| 猶豫的列先處理：依（次佳 - 最佳）由小到大（64~94、128~136 行） | 沒有找到直接出處；50 個真實矩陣的平均步數，P 少 12%，分數少 3% |
| 16-bit 成本：每列縮放到 0~65535，讀取量減半（95~111 行） | 沒有找到出處 |
| 預取可能要讀的列到 L1（153~156、201 行） | 指令 [3]；隨意預取可能變慢 [5]，所以每個 SM 的矩陣少時才開 |

## 3. lsap_gpu_v2：`lsap_gpu_v2.py`

先用拍賣法 [6] 快速配好大部分，再精確收尾。拍賣法把列當買家、欄當商品：某列看到的「成本 + 價格」是 10、13、20 時，
它搶第一欄，並把價格提高 `(13 - 10) + eps`。eps 避免價格不動的無窮循環，由大縮到小會更快。

50 個真實 1728×1728 分數矩陣的中位數：

| 階段 | 做完後 | 時間 |
|---|---|---:|
| A 非同步拍賣 | 791 列通過檢查並保留 | 16.0 ms |
| B eps = 0 拍賣 | 剩 33 列沒配 | 3.7 ms |
| C 平行精確搜尋 | 全部配好 | 7.5 ms |

**前置（324 行）**：成本轉成 64 位元定點數。GeForce 的 float64 很慢，64 位元整數加法約快 13 倍。

**A. 非同步拍賣（`auction2`，103~158 行）**
- 每個 block 拿一列出價，擠掉誰就接手誰，互不等待。價格只漲不跌，讀到舊價格也不會出錯；非同步版的正確性有證明 [7]。
- 價格和擁有者放在同一個 64 位元字，用一次 CAS 更新（146 行）。
- 候選快取（128~141 行）：每列記住 32 個候選和其餘欄的下界，最小值不超過下界時不必重掃整列。
  原型是 Bertsekas 的 "third-best implementation" [8]（記住前 2 名和第 3 名的值），這裡擴充為 32 個。
- eps 每階段除以 7（351~359 行）。
- 這一階段只求近似價格。之後 `tight`（161~170 行）以完整精度重算 u，只保留符合條件 2 的配對，所以誤差不影響最後答案。

**B. eps = 0 同步拍賣（`bid0`、`deal0`，173~211 行）**
- 所有空列同時出價，每欄由漲價最多的得標，維持條件 1、2。
- `spread`：同分時先選空欄，每列從不同位置開始挑（186~190 行）。
- `steal`：不漲價也能換手（207 行）；最多 40 輪，且每 4 輪停用一次。實測平均沒有加速。
- eps = 0 可能陷入僵局是已知問題 [9]；這兩個對策沒有找到直接出處。

**C. 平行精確搜尋（`search`、`commit`，226~286 行）**，Balas 等人的方法 [10]
- 每個 block 各替一個空列找最短增廣路徑。
- 每欄價格採用所有搜尋中的最大降幅（258、266 行）。
- 路徑不重疊的全部採用，重疊的下一輪重做（279~284 行）。

## 4. 為什麼各有擅長

- 真實分數：v7 每個矩陣平均約 100 萬步，必須依序做。v2 約 5.4 萬次整列掃描、4 千次出價、9 千步搜尋，可以分給整張 GPU。
- P：v7 只要約 15 萬步，又能同時解很多個。

## 5. 參考文獻

核心演算法都來自既有文獻，這裡的工作是 GPU 實作與組合。沒有做完整文獻回顧，「沒有找到出處」不代表是新方法。
括號是整理時實際讀過的範圍。

1. D. F. Crouse, "On implementing 2D rectangular assignment algorithms," *IEEE Trans. Aerospace and Electronic Systems* 52(4):1679-1696, 2016. https://doi.org/10.1109/TAES.2016.140952 ；實作：[SciPy 原始碼](https://github.com/scipy/scipy/blob/main/scipy/optimize/rectangular_lsap/rectangular_lsap.cpp)（讀了原始碼）
2. R. Jonker, A. Volgenant, "A shortest augmenting path algorithm for dense and sparse linear assignment problems," *Computing* 38:325-340, 1987. https://link.springer.com/article/10.1007/BF02278710 （摘要）
3. NVIDIA, *PTX ISA*：`redux.sync`、`prefetch`. https://docs.nvidia.com/cuda/parallel-thread-execution/
4. NVIDIA, *CUDA C++ Programming Guide*, Warp Reduce Functions. https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
5. J. Lee et al., "Many-Thread Aware Prefetching Mechanisms for GPGPU Applications," MICRO 2010. https://faculty.cc.gatech.edu/~hyesoon/lee_micro10.pdf （摘要）
6. D. P. Bertsekas, "The auction algorithm: a distributed relaxation method for the assignment problem," *Annals of Operations Research* 14:105-123, 1988. https://www.mit.edu/~dimitrib/TheAuctionAP.pdf （部分）
7. D. P. Bertsekas, D. A. Castañon, "Parallel synchronous and asynchronous implementations of the auction algorithm," *Parallel Computing* 17:707-732, 1991. https://www.mit.edu/~dimitrib/Parauction.pdf （非同步一節）
8. D. P. Bertsekas, "Auction algorithms for network flow problems: a tutorial introduction," *Computational Optimization and Applications* 1:7-66, 1992, 10.1.3 節. https://www.mit.edu/~dimitrib/Auction_Survey.pdf （該節）
9. D. P. Bertsekas, 2023. https://arxiv.org/abs/2310.03159 （相關段落）
10. E. Balas, D. Miller, J. Pekny, P. Toth, "A parallel shortest augmenting path algorithm for the assignment problem," *J. ACM* 38(4):985-1004, 1991. https://doi.org/10.1145/115234.115349 （摘要與 [7] 的轉述）
