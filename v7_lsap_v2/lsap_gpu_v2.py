"""
scipy.optimize.linear_sum_assignment 的 GPU 版 v2：在 lsap_gpu.py 上加入「欄位競爭」的對策，介面相同，答案是最佳解。

  熱門欄 (大家搶同一欄)：cache  = 每列快取 32 個候選欄與其餘欄的下界；CAS 失敗或被擠掉後只重讀快取，多半不必重掃整列
  同分 (大家選同一個編號)：spread = 同分時空欄優先，且每列從不同位置開始選
  僵局 (同分欄都被佔)    ：steal  = 允許不漲價就換手，被換掉的列去找它自己的其他同分欄
  完整說明與實驗見 README_contention.md

    from lsap_gpu_v2 import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=False)

介面和 SciPy 相同 (長方形、maximize、inf = 不可配對、NaN / -inf 報錯、無解報錯)。numpy 進 numpy 出，cupy 進 cupy 出。
有多個同分的最佳解時，選到的配對可能和 SciPy 不同，總成本相同。三維輸入 (B, n, m) 視為一批矩陣，用 v7 求解。

單一矩陣分三階段，平行度由高到低：
  A. 非同步拍賣 (eps 由大到小)：每個 block 拿一個空列出價，擠掉誰就接手誰；block 之間從不互相等待。
     每欄的 (價格 48 位元, 擁有者 16 位元) 在同一個 64 位元字，用一次 CAS 更新。其他欄的價格讀到舊值也正確：
     價格只漲不跌，舊的次佳值 <= 真正的次佳值，出價只會偏保守。這一階段只求近似價格 (30 位元成本)。
  B. eps = 0 的同步拍賣：完整精度，所有空列同時出價，讓配對完全貼緊 (互補鬆弛)。
  C. 剩下的空列：每個 block 從同一份快照各做一個最短增廣路徑，價格取最大降幅，路徑不相交的全部採用 (Balas 等 1991 的作法)，
     相交的下一輪重做。
成本用 64 位元定點數：GeForce 的 float64 很慢，64 位元整數加法快約 13 倍。整數成本 (範圍 < 2^52) 完全精確。
需要 sm_80 以上，min(n, m) <= 32766。
"""
import time
import numpy as np
import cupy as cp

_SRC = r"""
#define CPT __CPT__
#define FULL 0xffffffffu
#define NONE 0xffffffffu
typedef long long I64;
typedef unsigned long long U64;
#define INF   (1ll << 60)                                     // 不可配對
#define FAR   (1ll << 62)
#define LIM   (1ll << 59)                                     // 小於這個值才算可到達
#define INF30 0x7fffffff
__device__ __forceinline__ I64 warp_min(I64 x) {              // 值都 >= 0
    const U64 u = (U64)x; const unsigned hi = __reduce_min_sync(FULL, (unsigned)(u >> 32));
    const unsigned lo = __reduce_min_sync(FULL, (unsigned)(u >> 32) == hi ? (unsigned)u : NONE);
    return (I64)(((U64)hi << 32) | lo);
}
// 整個 block 的最小值與編號 (同值取編號小的)；S 需 128 個 I64，b = 雙緩衝編號
__device__ __forceinline__ void block_min(I64& v, unsigned& k, I64* S, int b, int tid, int nw) {
    const int lane = tid & 31, w = tid >> 5;
    const I64 a = warp_min(v); k = __reduce_min_sync(FULL, v == a ? k : NONE); v = a;
    if (nw > 1) {
        I64* sv = S + b * 32; unsigned* sk = (unsigned*)(S + 64) + b * 32;
        if (lane == 0) { sv[w] = v; sk[w] = k; }
        __syncthreads();
        const I64 lv = lane < nw ? sv[lane] : FAR; const unsigned lk = lane < nw ? sk[lane] : NONE;
        v = warp_min(lv); k = __reduce_min_sync(FULL, lv == v ? lk : NONE);
    }
}
#define HASH(I, SEED) (((unsigned)(I) * 2654435761u ^ (unsigned)(SEED) * 0x9E3779B9u) * 2246822519u >> 12)
#define ROWMIN2(LOADM) \
    I64 m1 = FAR, m2 = FAR; unsigned k = NONE; \
    _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = j0 + c; if (j < m) { const I64 y = LOADM; \
        if (y < m1) { m2 = m1; m1 = y; k = j; } else if (y < m2) m2 = y; } } \
    const unsigned mine = k; const I64 mine1 = m1; \
    block_min(m1, k, S, b, t, nw); b ^= 1; \
    if (mine != k && mine1 < m2) m2 = mine1; \
    { unsigned d_ = 0; block_min(m2, d_, S, b, t, nw); b ^= 1; }

// ---- A. 非同步拍賣：word = 價格 << 16 | 擁有者 ----
extern "C" __global__ void auction(const int* __restrict__ C, volatile U64* W, int n, int m, I64 eps, I64 cap, int limit, int quit, volatile unsigned* NEXT, U64* STAT)
{                                                             // NEXT[0] = 下一列，NEXT[1] = 已收工的 block 數
    __shared__ I64 S[128]; __shared__ int row;
    const int t = threadIdx.x, nw = blockDim.x >> 5, j0 = t * CPT; int b = 0; U64 bids = 0;
    while (true) {
        if (t == 0) row = (int)atomicAdd((unsigned*)NEXT, 1u);
        __syncthreads();
        int i = row;
        __syncthreads();
        if (i >= n) break;
        while (i >= 0 && bids < (U64)limit) {
            ++bids;
            const int* a = C + (size_t)i * m; U64 seen[CPT];
            _Pragma("unroll") for (int c = 0; c < CPT; ++c) seen[c] = (j0 + c < m) ? W[j0 + c] : 0;
            ROWMIN2((a[j] == INF30 ? INF : (I64)a[j] + (I64)(seen[c] >> 16)))
            if (m1 >= INF) { i = -1; break; }                  // 這列沒有可用的欄，留給 C 判斷
            const I64 g = min(m2 - m1, cap) + eps;
            if ((int)k >= j0 && (int)k < j0 + CPT) {
                const U64 old = seen[k - j0], nu = (((old >> 16) + (U64)g) << 16) | (U64)i;
                const U64 got = atomicCAS((U64*)(W + k), old, nu);
                row = got != old ? i : (int)(old & 0xffff) == 0xffff ? -1 : (int)(old & 0xffff);
                if (row >= 0 && (bids & 7) == 0 && NEXT[1] >= (unsigned)quit) row = -1;     // 多數 block 已收工：剩下的列留給精確搜尋
            }
            __syncthreads();
            i = row;
            __syncthreads();
        }
        if (bids >= (U64)limit) break;
    }
    if (t == 0) { atomicAdd((unsigned*)NEXT + 1, 1u); atomicAdd(STAT, bids); }
}

// ---- A2. 非同步拍賣 + 每列的候選快取 ----
// 完整掃描時把所有欄依 (thread 編號 % 32) 分成 32 桶，每桶留最小的一欄，其餘的最小值當作下界 CB。
// 價格只漲不跌，所以沒被快取的欄之後的值永遠 >= CB：快取中的最小值 <= CB 時就確定是整列最佳，不必重掃。
// 平常只有 warp 0 在工作 (讀 32 個價格 + 1 次 CAS)，需要掃描時才叫醒其他 warp。CAS 失敗只要重讀 32 個價格。
extern "C" __global__ void auction2(const int* __restrict__ C, volatile U64* W, int n, int m, I64 eps, I64 cap, int limit, int quit, volatile unsigned* NEXT, U64* STAT,
                                    volatile int* CC, volatile unsigned short* CJ, volatile I64* CB)
{
    __shared__ I64 sv[256], s2[8]; __shared__ int sc[256], req; __shared__ unsigned short sj[256];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, nw = blockDim.x >> 5, T = blockDim.x;   // 欄 j 給 thread j % T：相鄰 (成本相近) 的欄分到不同桶
#define SCAN2(I) { const int* a = C + (size_t)(I) * m; I64 m1 = FAR, m2 = FAR; int jb = 0xffff, cb_ = INF30; \
        _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = t + c * T; if (j < m && a[j] != INF30) { const I64 y = (I64)a[j] + (I64)(W[j] >> 16); \
            if (y < m1) { m2 = m1; m1 = y; jb = j; cb_ = a[j]; } else if (y < m2) m2 = y; } } \
        m2 = warp_min(m2); if (lane == 0) s2[w] = m2; sv[t] = m1; sj[t] = (unsigned short)jb; sc[t] = cb_; }
    if (w) {
        while (true) { __syncthreads(); const int i = req; if (i < 0) return; SCAN2(i) __syncthreads(); }
    }
    U64 bids = 0, scans = 0, fails = 0;
    while (bids + scans < (U64)limit) {
        int i = 0;
        if (lane == 0) i = (int)atomicAdd((unsigned*)NEXT, 1u);
        i = __shfl_sync(FULL, i, 0);
        if (i >= n) break;
        while (i >= 0 && bids + scans < (U64)limit) {
            __threadfence();
            int cc = CC[(size_t)i * 32 + lane]; int cj = CJ[(size_t)i * 32 + lane]; I64 cb = CB[i];
            int next = -2;
            while (next == -2 && bids + scans < (U64)limit) {
                const U64 old = cj != 0xffff ? W[cj] : 0; const I64 y = cj != 0xffff ? (I64)cc + (I64)(old >> 16) : FAR;
                const I64 m1 = warp_min(y);
                if (m1 > cb) {                                 // 快取不能保證最佳：重掃整列
                    if (cb >= INF) { next = -1; break; }       // 整列都沒有可用的欄
                    ++scans;
                    if (lane == 0) req = i;
                    __syncthreads();
                    SCAN2(i)
                    __syncthreads();
                    I64 b1 = FAR, b2 = FAR; int q = 0;
                    for (int x = 0; x < nw; ++x) { const I64 z = sv[x * 32 + lane]; if (z < b1) { b2 = b1; b1 = z; q = x * 32 + lane; } else if (z < b2) b2 = z; if (s2[x] < b2) b2 = s2[x]; }
                    cj = b1 < FAR ? sj[q] : 0xffff; cc = b1 < FAR ? sc[q] : INF30; cb = warp_min(b2);
                    CC[(size_t)i * 32 + lane] = cc; CJ[(size_t)i * 32 + lane] = (unsigned short)cj; if (lane == 0) CB[i] = cb;
                    __threadfence();
                    continue;
                }
                const int k = __ffs(__ballot_sync(FULL, y == m1)) - 1;
                const I64 m2 = min(warp_min(lane == k ? FAR : y), cb);
                ++bids;
                if (lane == k) {
                    const U64 nu = (((old >> 16) + (U64)(min(m2 - m1, cap) + eps)) << 16) | (U64)i, got = atomicCAS((U64*)(W + cj), old, nu);
                    next = got != old ? -2 : (int)(old & 0xffff) == 0xffff ? -1 : (int)(old & 0xffff);
                }
                next = __shfl_sync(FULL, next, k);
                if (next == -2) ++fails;
            }
            i = next;
            if (i >= 0 && (bids & 7) == 0) { int stop = 0; if (lane == 0) stop = NEXT[1] >= (unsigned)quit; if (__shfl_sync(FULL, stop, 0)) i = -1; }
        }
    }
    if (lane == 0) { req = -1; atomicAdd((unsigned*)NEXT + 1, 1u); atomicAdd(STAT, bids); atomicAdd(STAT + 2, scans); atomicAdd(STAT + 3, fails); }
    __syncthreads();
}

// ---- 每列：u = min(c - v)，拍賣的配對貼緊就保留 ----
extern "C" __global__ void tight(const I64* __restrict__ C, const I64* __restrict__ V, const U64* W, int n, int m, I64* U, int* OWN, unsigned* TIES)
{
    __shared__ I64 S[128];
    const int t = threadIdx.x, nw = blockDim.x >> 5, j0 = t * CPT, i = blockIdx.x; int b = 0;
    const I64* a = C + (size_t)i * m;
    ROWMIN2((a[j] >= INF ? INF : a[j] - V[j]))
    if (t == 0) { U[i] = m1; if (m1 == m2 && m1 < INF) atomicAdd(TIES, 1u); }
    if (W != nullptr) { _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = j0 + c;
        if (j < m && (int)(W[j] & 0xffff) == i && a[j] < INF && a[j] - V[j] == m1) OWN[i] = j; } }
}

// ---- B. eps = 0 同步拍賣：出價 / 成交 ----
extern "C" __global__ void bid0(const I64* __restrict__ C, const I64* __restrict__ V, int n, int m, const int* FREE, const int* NF, unsigned* NEXT,
                                I64* GAP, U64* KEY, U64* STAT, const int* __restrict__ P, int spread, unsigned seed)
{
    __shared__ I64 S[128]; __shared__ int q;
    const int t = threadIdx.x, nw = blockDim.x >> 5, j0 = t * CPT; int b = 0; U64 cnt = 0;
    while (true) {
        if (t == 0) { const unsigned x = atomicAdd(NEXT, 1u); q = x < (unsigned)NF[0] ? FREE[x] : -1; }
        __syncthreads();
        const int i = q;
        __syncthreads();
        if (i < 0) break;
        ++cnt;
        const I64* a = C + (size_t)i * m;
        I64 m1 = FAR, m2 = FAR; unsigned k = NONE; const int rot = spread ? (int)(HASH(i, seed) % (unsigned)m) : 0;
        _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = j0 + c; if (j < m) {
            const I64 y = a[j] >= INF ? INF : a[j] - V[j]; const int r = j >= rot ? j - rot : j - rot + m;
            const unsigned kc = (spread && P[j] >= 0 ? 0x10000u : 0u) | (unsigned)r;       // 同分：空欄優先，再依這一列自己的順序
            if (y < m1) { m2 = m1; m1 = y; k = kc; } else { if (y < m2) m2 = y; if (y == m1 && kc < k) k = kc; } } }
        const unsigned mine = k; const I64 mine1 = m1;
        block_min(m1, k, S, b, t, nw); b ^= 1;
        if (mine != k && mine1 < m2) m2 = mine1;
        { unsigned d_ = 0; block_min(m2, d_, S, b, t, nw); b ^= 1; }
        if (t == 0 && m1 < INF) {
            int j = (int)(k & 0xffff) + rot; if (j >= m) j -= m;
            const I64 g = min(m2, INF) - m1; GAP[i] = m2 >= INF ? 0 : g;
            atomicMax(KEY + j, ((U64)(g >> 13) + 1) << 16 | (U64)i);
        }
    }
    if (t == 0) atomicAdd(STAT, cnt);
}
extern "C" __global__ void deal0(I64* V, int m, const I64* GAP, U64* KEY, int* P, int* OWN, unsigned* DONE, int steal)
{
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < m; j += blockDim.x * gridDim.x) if (KEY[j]) {
        const int i = (int)(KEY[j] & 0xffff), o = P[j]; const I64 g = GAP[i]; KEY[j] = 0;
        if (o >= 0 && g <= 0 && !steal) continue;                        // 平手不搶，避免無窮來回
        if (o >= 0) OWN[o] = -1;
        P[j] = i; OWN[i] = j; V[j] -= g; if (o < 0 || g > 0) atomicAdd(DONE, 1u);
    }
}
extern "C" __global__ void freelist(const int* OWN, int n, int* FREE, int* NF, unsigned* NEXT)
{
    __shared__ int cnt[1025];
    const int T = blockDim.x, t = threadIdx.x, per = (n + T - 1) / T, lo = t * per, hi = min(n, lo + per);
    int c = 0; for (int i = lo; i < hi; ++i) c += OWN[i] < 0;
    cnt[t] = c;
    __syncthreads();
    int o = 0; for (int q = 0; q < t; ++q) o += cnt[q];
    for (int i = lo; i < hi; ++i) if (OWN[i] < 0) FREE[o++] = i;
    if (t == T - 1) { NF[0] = o; NEXT[0] = 0; }
}

// ---- C. 每個 block 一個最短增廣路徑 ----
struct State { int head, count, infeasible, overflow, rounds, retry; U64 crit, total; int same_sink, wasted; };
extern "C" __global__ void search(const I64* __restrict__ C, const I64* __restrict__ U, const I64* __restrict__ V, const int* __restrict__ P, int m,
                                  const int* __restrict__ Q, const State* __restrict__ ST, I64* DROP, unsigned short* WAY, I64* D, int* SINK, int* STEP, int spread)
{
    __shared__ I64 S[128];
    const int t = threadIdx.x, nw = blockDim.x >> 5, j00 = t * CPT, w = blockIdx.x, at = ST->head + w;
    if (at >= ST->count) return;
    const int i = Q[at], rot = spread ? (int)(HASH(i, 7) % (unsigned)m) : 0; int b = 0, st = 0;
    I64 act[CPT], fin[CPT], nb[CPT]; int pj[CPT], wy[CPT];
    _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = j00 + c; act[c] = fin[c] = FAR; wy[c] = 0xffff;
        nb[c] = j < m ? -V[j] : 0; pj[c] = j < m ? P[j] : -1; }
    I64 mv = 0; int i0 = i, jp = 0xffff, sink = -1;
    __shared__ int owner[2];
    while (true) {
        ++st;
        const I64* a = C + (size_t)i0 * m; const I64 base = mv - U[i0];
        I64 bv = FAR; unsigned k = NONE;
        _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const int j = j00 + c; if (j < m) {
            const I64 r = a[j] >= INF ? FAR : a[j] + (base + nb[c]);
            const bool lt = r < act[c] && fin[c] == FAR; act[c] = lt ? r : act[c]; wy[c] = lt ? jp : wy[c];
            const unsigned kc = (pj[c] >= 0 ? 0x10000u : 0u) | (unsigned)(j >= rot ? j - rot : j - rot + m);      // 同分時先選空欄
            if (act[c] < bv || (act[c] == bv && kc < k)) { bv = act[c]; k = kc; } } }
        block_min(bv, k, S, b, t, nw);
        if (bv >= LIM) break;                                  // 沒有可到達的欄
        mv = bv; int j1 = (int)(k & 0xffff) + rot; if (j1 >= m) j1 -= m;
        if (j1 >= j00 && j1 < j00 + CPT) { _Pragma("unroll") for (int c = 0; c < CPT; ++c) if (j00 + c == j1) {
            fin[c] = act[c]; act[c] = FAR; WAY[(size_t)w * m + j1] = (unsigned short)wy[c]; owner[b] = pj[c]; } }
        jp = j1;
        if (!(k & 0x10000u)) { sink = j1; break; }
        __syncthreads();
        i0 = owner[b]; b ^= 1;
    }
    if (t == 0) { D[w] = mv; SINK[w] = sink; STEP[w] = st; }
    if (sink >= 0) _Pragma("unroll") for (int c = 0; c < CPT; ++c) if (fin[c] < mv) atomicMax(DROP + j00 + c, mv - fin[c]);
}
extern "C" __global__ void commit(I64* U, I64* V, int* P, int m, int* Q, State* ST, I64* DROP, const unsigned short* WAY, const I64* D,
                                  const int* SINK, const int* STEP, int* MARK, int nb)
{
    const int t = threadIdx.x, T = blockDim.x;
    if (ST->head >= ST->count) return;
    int bad = 0;
    for (int j = t; j < m; j += T) if (DROP[j]) { const I64 d = DROP[j]; DROP[j] = 0; V[j] -= d; if (P[j] >= 0) U[P[j]] += d; if (V[j] < -(LIM >> 1)) bad = 1; }
    if (bad) ST->overflow = 1;
    __syncthreads();
    if (t) return;
    const int h = ST->head, k = min(nb, ST->count - h), stamp = ++ST->rounds; int far = 0, back = h + k;
    static_assert(sizeof(State) == 48, "State");
    for (int w = 0; w < k; ++w) {
        far = max(far, STEP[w]); ST->total += STEP[w];
        const int i = Q[h + w];
        if (SINK[w] < 0) { ST->infeasible = 1; ST->head = ST->count; return; }
        U[i] += D[w];
    }
    // 兩條最短路徑只要經過同一欄，之後就會走到同一個最近空欄，所以相撞 = 終點相同 (終點不同的路徑必不相交)；採用順序不影響結果
    for (int w = k - 1; w >= 0; --w) {                         // 由後往前，重做的列寫回佇列前端時不會蓋到還沒讀的
        const unsigned short* way = WAY + (size_t)w * m; const int i = Q[h + w]; bool hit = false;
        for (int j = SINK[w]; j != 0xffff; j = way[j]) if (MARK[j] == stamp) { hit = true; break; }   // 同分時仍逐欄檢查，確保正確
        if (hit) { if (MARK[SINK[w]] == stamp) ++ST->same_sink; ST->wasted += STEP[w]; Q[--back] = i; ++ST->retry; continue; }
        for (int j = SINK[w]; ; ) { const int jp = way[j]; MARK[j] = stamp; if (jp == 0xffff) { P[j] = i; break; } P[j] = P[jp]; j = jp; }
    }
    ST->head = back; ST->crit += far;
}
"""
_mods = {}
_ST = np.dtype([("head", "i4"), ("count", "i4"), ("infeasible", "i4"), ("overflow", "i4"), ("rounds", "i4"), ("retry", "i4"), ("crit", "u8"), ("total", "u8"), ("same_sink", "i4"), ("wasted", "i4")])


def _tick(info, name):
    if "time" in info:                                        # 傳入 info={"time": {}} 才量各階段時間 (需要同步，會稍慢)
        cp.cuda.Device().synchronize(); t = time.perf_counter()
        info["time"][name] = (t - info.get("_t", t)) * 1e3; info["_t"] = t


def _fn(name, m, tmax):
    """依欄數選 thread 數 (32 的倍數)；暫存器不夠時自動減半"""
    T = min(tmax, 32 * ((m + 31) // 32))
    while True:
        cpt = (m + T - 1) // T
        if cpt not in _mods:
            _mods[cpt] = cp.RawModule(code=_SRC.replace("__CPT__", str(cpt)))
        f = _mods[cpt].get_function(name)
        if T <= f.max_threads_per_block or T <= 32:
            return f, T
        T = max(32, T // 2 // 32 * 32)


def _single(c, eps_end, ratio, rounds0, scaling, workers, tail, opt, info):
    """c：cupy float64 / float32，n <= m，最小化，沒有 NaN / -inf。回傳每列的欄 (cupy int32)，無解回傳 None"""
    n, m = c.shape
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    fin = cp.isfinite(c)
    lo, hi = (float(x) for x in cp.stack([cp.where(fin, c, cp.inf).min(), cp.where(fin, c, -cp.inf).max()]).get())
    if not lo <= hi:
        return None
    if hi - lo == np.inf:                                     # 範圍超過 double：先縮小
        return _single(c * 0.25, eps_end, ratio, rounds0, scaling, workers, tail, opt, info)
    e = int(np.frexp(hi - lo)[1]) if hi > lo else 0            # 範圍 < 2^e
    # 第二次 (價格溢位，通常是無解或近乎無解的矩陣)：位元數少且不拍賣，價格最多約 n * 範圍，保證不溢位
    for bits, scaling, rounds0 in ((52, scaling, rounds0), (57 - int(np.ceil(np.log2(n + 1))), False, 0)):
        C = cp.where(fin, cp.rint(cp.ldexp(c.astype(cp.float64) - lo, bits - e)), 0.0).astype(cp.int64)
        C[~fin] = 1 << 60
        r = _solve_int(C, bits, eps_end, ratio, rounds0, scaling, workers, tail, opt, sms, info)
        if not isinstance(r, str):
            return r
        if r == "infeasible":
            return None
    raise RuntimeError("定點數溢位")


def _solve_int(C, bits, eps_end, ratio, rounds0, scaling, workers, tail, opt, sms, info):
    _tick(info, 'prep'); n, m = C.shape
    i32, i64, null = np.int32, np.int64, np.uint64(0)
    V, U = cp.zeros(m, cp.int64), cp.zeros(n, cp.int64)
    P, own = cp.full(m, -1, cp.int32), cp.full(n, -1, cp.int32)
    cnt = cp.zeros(4, cp.uint32); live = cp.zeros(2, cp.uint32); nw = workers or 2 * sms; stat = cp.zeros(4, cp.uint64); cache, spread, steal = opt
    ti, Tt = _fn("tight", m, 256)
    # A. 非同步拍賣。長方形不做：eps 換階段會放掉已漲價的欄，未配對的欄價格必須是 0
    if scaling is None:
        ti((n,), (Tt,), (C, V, null, i32(n), i32(m), U, own, cnt[1:2]))
        scaling = n == m and n >= 64 and int(cnt[1]) * 4 < n   # 同分很多 (小整數) 時直接做 eps = 0
    if scaling and n == m:
        sh = bits - 30
        C30 = cp.where(C >= 1 << 60, 0x7fffffff, cp.minimum(C >> sh, 0x7ffffffe)).astype(cp.int32)
        W = cp.full(m, 0xffff, cp.uint64)
        au, Ta = _fn("auction2" if cache else "auction", m, 256)
        extra = (cp.empty((n, 32), cp.int32), cp.full((n, 32), 0xffff, cp.uint16), cp.full(n, -1, cp.int64)) if cache else ()   # 0xffff = 還沒有快取；不可用 empty，殘留值會被當成欄號
        eps, end = float(1 << 27), max(1.0, (1 << 30) / n * eps_end)
        while True:
            eps = max(eps, end)
            W |= cp.uint64(0xffff); live[:] = 0
            au((nw,), (Ta,), (C30, W, i32(n), i32(m), i64(int(eps)), i64(1 << 30), i32(4 * n + 2000), i32(max(1, round(nw * (1 - tail)))), live, stat, *extra))
            info["phases"] = info.get("phases", 0) + 1
            if eps <= end:
                break
            eps /= ratio
        del C30, extra
        V = -((W >> cp.uint64(16)).astype(cp.int64) << sh)
        if int(V.min()) < -(1 << 57):
            return "overflow"
        ti((n,), (Tt,), (C, V, W, i32(n), i32(m), U, own, cnt[2:3]))
        r = cp.arange(n, dtype=cp.int32)
        P[:] = -1; o = cp.where(own >= 0, own, m); tmp = cp.full(m + 1, -1, cp.int32); tmp[o] = r; P = tmp[:m].copy()
        info["kept"] = own >= 0
    _tick(info, 'A')
    # B. eps = 0 同步拍賣
    b0, Tb = _fn("bid0", m, 256); d0, _ = _fn("deal0", m, 256); fl, _ = _fn("freelist", m, 256)
    free, nf = cp.empty(n, cp.int32), cp.zeros(1, cp.int32)
    gap, key = cp.zeros(n, cp.int64), cp.zeros(m, cp.uint64)
    fl((1,), (256,), (own, i32(n), free, nf, cnt[0:1]))
    for q in range(rounds0):
        if q % 8 == 0:
            if int(nf[0]) == 0 or (q and int(cnt[3]) == 0):
                break
            cnt[3] = 0
        b0((4 * sms,), (Tb,), (C, V, i32(n), i32(m), free, nf, cnt[0:1], gap, key, stat[1:2], P, i32(spread), np.uint32(q)))
        d0(((m + 255) // 256,), (256,), (V, i32(m), gap, key, P, own, cnt[3:4], i32(steal and q % 4 != 3)))
        fl((1,), (256,), (own, i32(n), free, nf, cnt[0:1]))
    if rounds0 and int(V.min()) < -(1 << 57):
        return "overflow"
    ti((n,), (Tt,), (C, V, null, i32(n), i32(m), U, own, cnt[2:3])); _tick(info, 'B')
    # C. 平行精確搜尋
    f = int(nf[0]); info["free"] = f
    if "dump" in info:                                        # 研究用：取出進入 C 之前的狀態
        info["dump"] = tuple(cp.asnumpy(x) for x in (C, U, V, P))
    se, Ts = _fn("search", m, 1024); co, _ = _fn("commit", m, 256)
    k = min(max(f, 1), sms * (2 if Ts <= 512 else 1), 64)
    st0 = np.zeros(1, _ST); st0["count"] = f
    st = cp.asarray(st0.view(np.uint8))
    drop, way = cp.zeros(m, cp.int64), cp.empty((k, m), cp.uint16)
    D, sink, step, mark = cp.empty(k, cp.int64), cp.empty(k, cp.int32), cp.empty(k, cp.int32), cp.zeros(m, cp.int32)
    s = st0[0]
    while s["head"] < s["count"]:
        left = int(s["count"] - s["head"])
        for _ in range(max(1, min(16, left // k))):
            se((k,), (Ts,), (C, U, V, P, i32(m), free, st, drop, way, D, sink, step, i32(spread)))
            co((1,), (256,), (U, V, P, i32(m), free, st, drop, way, D, sink, step, mark, i32(k)))
        s = cp.asnumpy(st).view(_ST)[0]
        if s["overflow"]:
            return "overflow"
        if s["infeasible"]:
            return "infeasible"
    _tick(info, 'C')
    info.update({x: int(s[x]) for x in ("rounds", "retry", "crit", "total", "same_sink", "wasted")}, bids_eps=stat[0:1], bids_0=stat[1:2], scans=stat[2:3], fails=stat[3:4], searches=k, search_threads=Ts)
    tmp = cp.empty(n + 1, cp.int32); tmp[cp.where(P >= 0, P, n)] = cp.arange(m, dtype=cp.int32)
    info["U"], info["V"], info["C"] = U, V, C
    return tmp[:n]


def linear_sum_assignment(cost_matrix, maximize=False, *, eps_end=0.004, ratio=7.0, rounds0=40, scaling=None, workers=None, tail=0.1, cpu_below=512, cache=True, spread=True, steal=True, info=None):
    """
    前兩個參數和 SciPy 相同。其餘是調校用：
    eps_end : 拍賣最後一階段的 eps (單位：成本範圍 / n)      ratio   : 每階段 eps 縮小的倍數
    rounds0 : eps = 0 同步拍賣最多幾輪                        scaling : None = 自動；False = 不做非同步拍賣
    tail    : 這個比例的 block 還沒收工時就結束該階段，剩下的列交給精確搜尋
    cpu_below : numpy 輸入且 min(n, m) 小於這個值時直接用 SciPy (小矩陣 CPU 較快)；0 = 一律用 GPU
    cache, spread, steal : 三種欄位競爭對策，設為 False 可關閉比較
    info    : 傳入 dict 可取得各階段的統計
    """
    info = {} if info is None else info
    on_gpu = isinstance(cost_matrix, cp.ndarray)
    c = cost_matrix if on_gpu else np.asarray(cost_matrix)
    if c.ndim not in (2, 3):
        raise ValueError(f"expected a matrix (2-D array), got a {c.ndim} array")
    if c.dtype.kind not in "biuf":
        raise TypeError("Cannot cast array data to float64")
    if c.dtype not in (np.float32, np.float64):
        c = c.astype(np.float64)
    if not on_gpu and c.ndim == 2 and min(c.shape) < cpu_below:
        from scipy.optimize import linear_sum_assignment as lsa
        return lsa(c, maximize)
    c = cp.asarray(c)
    if maximize:
        c = -c
    if c.size and bool((cp.isnan(c) | (c == -cp.inf)).any()):
        raise ValueError("matrix contains invalid numeric entries")
    tr = c.shape[-1] < c.shape[-2]
    if tr:
        c = cp.ascontiguousarray(c.swapaxes(-1, -2))
    n, m = c.shape[-2:]
    if m > 32766:
        raise ValueError("最多支援 32766 欄")
    if c.ndim == 3:
        import hungarian_batch_v7 as v7
        x = v7.solve(c)
        if x.size and int(x.min()) < 0:
            raise ValueError("cost matrix is infeasible")
    elif n == 0:
        x = cp.empty(0, cp.int32)
    else:
        _tick(info, 'start')
        x = _single(cp.ascontiguousarray(c), eps_end, ratio, rounds0, scaling, workers, tail, (cache, spread, steal), info)
        if x is None:
            raise ValueError("cost matrix is infeasible")
    x = x.astype(cp.int64)
    r = cp.broadcast_to(cp.arange(n, dtype=cp.int64), x.shape)
    if tr:
        o = cp.argsort(x, axis=-1); r, x = cp.take_along_axis(x, o, -1), o.astype(cp.int64)
    return (cp.ascontiguousarray(r), x) if on_gpu else (cp.asnumpy(r), cp.asnumpy(x))
