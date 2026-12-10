# 编组站动态封路 · 本地机器码径路引擎 + 机车调车签发台

面向铁路货场编组站的批量主备径路求解与调车签发系统。固定规模
**22,000 个股道/节点、74,600 条有向加权径路、1,600 趟列车（每趟主径路 +
避开主路首瓶颈边的备选绕行，共 3,200 次 Dijkstra）**，中间穿插
**8 轮路段批量封锁/解封**；边权为正大整数，原生核心用 `int64` 距离 +
`__int128` 累加守卫，彻底消除旧版把路权挤进窄整型、重载长路上算出负值的
回绕缺陷。所有产出与纯 Python 解释器标准逐字段零偏差。

## 一键验收（净仓构建 → 测试 → 三边齐考 → 热测）

```bash
bash scripts/run_acceptance.sh
```

或分步：

```bash
make                      # 编译 native/yard_core.c -> yardnet/libyardcore.so
python3 -m pytest -q      # 10 个快速语义/场景测试（conftest 会自动补编译）
python3 -m yardnet.verify # 三边齐考，写 acceptance_report.json，失败则退出码 1
python3 -m yardnet.bench  # 五趟取中值热测，双布局 + 纯脚本基线 + 内存，写 bench_result.json
```

环境：Linux x86_64/aarch64、Python 3.11、GCC 12、NumPy 2（仅用于数组布局与
计时/内存观测；C 核心只依赖 libc）。无网络依赖。

## 目录结构

```
native/yard_core.h/.c      本地机器码径路核心（C11，radix-heap Dijkstra +
                           字母序号破并 + 首边禁行备选 + 步幅数组读取）
yardnet/
  dataset.py               种子锁定的 22k/74.6k 确定性网络、造型场景、
                           8 轮封锁计划、连续密排 / 步幅倒序两种数组布局
  model.py                 Leg/PairResult/Decision/状态码/判决词表
  reference.py             纯 Python 解释器标准（任意精度 int + 全序列破并），
                           同时充当“旧版纯脚本”十倍速基线
  native.py                ctypes 绑定：指针 + 字节步幅直传 C，零拷贝读视图；
                           NativeEngine 与 ReferenceEngine 同接口
  dispatch.py              机车调车签发台：路网代次核查、咽喉施工封锁表、
                           分场机车牵引配额、append-only 哈希链调车令档案
  verify.py                三边齐考（零偏差矩阵 / 落单场景 / 性能闸门）
  bench.py                 五趟中位数热测、刷新与算路耗时拆分、RSS
tests/test_yardnet.py      pytest 语义与真实数据场景测试
conftest.py / pytest.ini   根路径注入与缺库自动 make
verify.py / bench.py       根目录薄入口
scripts/run_acceptance.sh  净仓构建 + 全部验收
```

## 径路语义（原生与解释器共同遵守，零偏差的基准）

1. **边权**：正整数；数据集中单权 ≤ 1e11，任意简单路径和 < 2.2e15，
   落在 `int64` 内；C 侧每次松弛用 `__int128` 求和并检查 `INT64_MAX`，
   越界返回 `YARD_OVERFLOW`，绝不回绕。
2. **主径路**：从起站到讫站的最小总代价有向路径。
3. **等代价破并**：总代价打平时，按节点**字母序号**（固定宽标签
   `A0001…H2740`、`S0001…S0080` 的字典序名次 `rank`）组成的源→目标
   节点序列做字典序最小；节点序列完全相同（平行边）时再按边 id 序列破并。
   图节点 id 是 rank 的种子洗牌排列，因此引擎必须且确实使用 rank 数组，
   而不是原始 id（测试 `test_tie_break_uses_alphabetical_rank_not_node_id`
   专门构造“字母序更小的节点图 id 反而更大”的钻石图）。
4. **备选绕行**：主径路存在且含边时，以 `forbid = 主路第一条边
   （首瓶颈边/咽喉道岔边）` 再跑一次同规则 Dijkstra，取合规最优；
   主路不可达则主备均标不可达；主路在但禁首边后无路，备腿如实标
   `STATUS_NO_BACKUP(4)`（无合规绕行）。
5. **动态封锁**：8 轮计划每轮先解封上一批、再封新批；指定的 CUT 咽喉闸门
   在第 4 轮（idx 3）被封、第 7 轮（idx 6）解封，形成“断路→恢复”可核
   轨迹。轮次状态以规范边 id 的 uint8 标志数组维护，经 ctypes 整包同步进
   C（C 侧另建 CSR 槽位顺序的 `slot_blocked` 以保持局部性）。

## 两种数组布局

- **连续密排 `dense-contiguous`**：`np.ascontiguousarray` 的 int32 端点 /
  int64 权 / int32 查询数组，步幅 4/8。
- **步幅倒序 `strided-reverse`**：把逻辑序列反转后存入连续后备缓冲，再取
  `backing[::-1]` 视图——`ctypes.data` 指向逻辑首元素、`strides[0]` 为
  `-4/-8`。C 核心的所有数组读取都走
  `*(base + i*stride)`（有符号字节步幅，`memcpy` 取值），因此倒序视图下
  逻辑内容与密排完全一致；`yard_graph_new` 建图时即考验步幅正确性。

## 调车签发台判决（每趟委托恰好一个落单结果）

`DispatchDesk.decide(TrainDelegation)` 按固定顺序判定并写决策日志：

| 条件 | 判决 | 是否签令 |
|---|---|---|
| 引擎结果路网代次 `gen !=` 签发台当前代次（旧图未更新） | `HOLD_STALE_GRAPH` 挂起重算 | 否 |
| 主径路 `STATUS_NO_ROUTE`（封路令无路可达） | `REJECT_NO_ROUTE` 拒发无路（立即） | 否 |
| 主路首瓶颈边在**咽喉道岔施工封锁表**中且有合规备选 | `DISPATCH_BACKUP` 改派次优备选 | 是 |
| 咽喉命中但无合规备选 | `REJECT_NO_ROUTE`（咽喉无绕行） | 否 |
| 咽喉未命中、本卷扬机配额有余 | `DISPATCH_PRIMARY` 签主径路 | 是 |
| 本卷扬机配额耗尽 | `HOLD_QUOTA` 挂起候车 | 否 |

配额按 8 个编组场（A–H）独立台账；某场耗尽只影响该场列车，邻近有余力的
编组场照常派机车（验收中 A 场配额 1 耗尽 → A 车 `HOLD_QUOTA`，B 场仍签
`LOCO-B-001`）。咽喉表是签发台侧的独立施工叠加层：同一冻结的主备结果
（同 `gen`），咽喉表关闭签主路 `ORD-00001`，仅开启封锁即改签备选
`ORD-00002`，既有令保持不变。

**档案只读**：`ShuntingOrder` 为 frozen dataclass；`OrderArchive` 只暴露
元组快照与 `get()`，`__setitem__/__delitem__/clear` 一律抛
`ArchiveImmutableError`；每条令带前链哈希与载荷 SHA-256，
`verify_integrity()` 可校验整条链。

## 性能与验收指标（本机实测口径）

`python -m yardnet.bench` 单线程、五趟完整热测（每趟含 8 轮刷新 +
1,600 对主备批量计算 + 1,600 次签发落单）取中位数：

- 两种布局中位数均 **≤ 2.5 s**（radix-heap 原生核，实测约 1.9–2.1 s 量级，
  随机器负载波动，报告以当次 `bench_result.json` / `acceptance_report.json`
  为准）；
- 对纯 Python 解释器标准同负载基线（约 24–29 s）加速 **≥ 10×**；
- 进程峰值 RSS **< 120 MB**（原生图 CSR + 工作数组约数 MB，Python/NumPy
  运行时为主）；
- 耗时拆分为 `refresh`（封锁刷新+FFI 同步+C 标志重建，毫秒级）、
  `solve`（径路计算主体）、`dispatch`（签发落单，毫秒级）。

`yardnet.verify` 的 Side1 对全部 1,600 对 × 8 轮分区在**两种布局**下做
全路径逐字段比对（约 3.2k 次 Python 标准搜索 + 双布局原生全路径搜索），
并附加 20,000 边 × 3e9 权长链的大整数回归与 int32 回绕负值复现；
Side2 覆盖五类落单与档案篡改尝试；Side3 执行上述性能闸门。任一失败
`verify` 退出码为 1。

## 设计说明

- 原生扩展以纯 C ABI 共享库 + ctypes 接入（`native/yard_core.c` 不依赖
  Python 头文件），绑定层只传指针与步幅，批量 ABI
  `yard_solve_pairs_batch` 一轮 200 对一次跨界完成；诊断用全路径 ABI
  `yard_solve_one` 供零偏差比对。
- 热路径用 64 位单调 radix heap（惰性陈旧条目），等代价破并的链比较仅在
  真正打平时触发（22k/74.6k 随机大热权负载中打平为 0 次，造型钻石场景
  精确触发）。
- 数据生成、轮次、查询全部种子锁定（`SEED=20261210`），任何机器上
  `build_dataset()` 得到同一网络与同一期望结果。
