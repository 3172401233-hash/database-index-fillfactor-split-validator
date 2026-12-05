# index-path-audit：模拟索引页分裂状态机与 Rebuild 验证器

> **声明：本仓库中的所有 index page（根页、内部页、叶子页、新旧两代索引、
> 物理页号）全部是 Python 内存中的模拟对象，不连接任何真实数据库、不读写
> 真实索引文件。** 项目用于把“低 fillfactor → 频繁 page split → 树高增长”
> 与“在线 rebuild 替换旧父页、在途查询仍引用旧路径、旧页回收”这一类问题
> 变成可复现、可断言的状态机与审计流程。

目标运行环境为 **Python 3.8.2**（仅使用标准库；代码避免 3.9+ 语法与
`X | Y` 类型写法）。已在 CPython 3.8.20 与 Python 3.14 下运行全部测试。

## 要解决的问题

- 索引页 `fillfactor` 设置过低时，模拟状态机更早触发分裂，分裂次数与树高
  显著上升（测试中 `fillfactor=40/capacity=8/240` 个键产生 229 次分裂、
  树高 7；`fillfactor=90` 仅 75 次分裂、树高 4）。
- 在线 rebuild 构建新一代索引并在 `switch` 点原子切换 root/父页映射；
  `switch` 之前的旧快照查询必须继续走旧路径，且旧页只能在所有旧查询结束后
  回收。
- 重建窗口内的并发插入必须被新索引捕获；漏捕获、重复 TID 路径、错挂叶子、
  过早回收、旧父页引用、物理页号复用等都需要被显式检出。

## 快速运行

```bash
# 运行全部单元测试（任务要求的命令）
python -m unittest

# 运行内置健康/故障两个场景的人类可读报告 + 恢复闭环演示
python -m index_audit

# 审计自带 JSON 场景（健康场景退出码 0，故障场景退出码 1）
python -m index_audit scenarios/contention_healthy.json
python -m index_audit scenarios/contention_faulty.json --json

# 重新生成 scenarios/ 下的两份标准 JSON 输入
python -m index_audit.scenario_builder
```

也可以在 Python 中直接使用 API：

```python
from index_audit import Scenario, audit_scenario, build_recovery_plan, apply_recovery

scenario = Scenario.load("scenarios/contention_faulty.json")
report = audit_scenario(scenario)
print(report.ok, report.codes())
plan = build_recovery_plan(scenario, report)
repaired = apply_recovery(scenario, plan)
```

## 目录结构

```
index_audit/
  models.py            输入/输出数据模型与 JSON 序列化（Scenario/PageSpec/...）
  tree.py              B-tree 路由、分隔符约定、分区/高度纯函数
  split_fsm.py         页分裂有限状态机、执行器、页分配器
  audit.py             RebuildValidator/AuditEngine：时间线回放与全部检查
  recovery.py          恢复顺序规划器 + 可自动修复动作的应用器
  scenario_builder.py  标准健康/故障场景构造（同时生成 scenarios/*.json）
  cli.py / __main__.py 命令行入口
scenarios/
  contention_healthy.json   协议正确的 rebuild 竞争场景
  contention_faulty.json    含漏插入/过早回收/重复 TID 的故障场景
tests/
  test_split_fsm.py          页分裂状态机、fillfactor 频率/树高、记录校验
  test_rebuild_contention.py rebuild 竞争、捕获缺口、重复键、恢复计划
  test_query_snapshot.py     快照代际、旧路径、回收时机、页号复用、错路由
  test_recovery_cli.py       恢复闭环、JSON 契约、CLI 退出码、demo
```

## 输入格式（JSON）

顶层字段对应任务要求的全部输入：

| 字段 | 含义 |
| --- | --- |
| `fillfactor` / `capacity` | 默认填充率（分裂触发占用率，见下）与每页容量（条目/子页计数） |
| `key_min` / `key_max` | 允许的键范围，越界报 `KEY_OUT_OF_RANGE` |
| `unique` | 是否唯一索引；为 `true` 时同键不同 TID 报 `DUPLICATE_KEY` |
| `pages[]` | 父子页拓扑：`pid`（页实例唯一 id）、`page_no`（可回收复用的物理页号）、`kind`（`leaf`/`internal`）、`level`、`parent`、`entries[{key,tid,seq}]`、`separators[]`、`children[]`、`epoch`（`old` 或 rebuild id）、`born_seq`、`reclaimed_seq` |
| `inserts[]` | 并发插入事件 `{seq,key,tid,target_page?,epoch?}` |
| `splits[]` | split 事件 `{seq,page,new_page,separator,parent,moved_keys,new_root?,phase_trace?}` |
| `rebuilds[]` | rebuild 事件 `{id,start_seq,switch_seq,old_root,new_root,page_map{old_pid:new_pid},reclaim_seq?,reclaim_pages?}` |
| `reclaims[]` | 页回收事件 `{seq,pages[]}` |
| `queries[]` | 查询路径 `{id,target_key,path[pid...],snapshot_seq,start_seq?,end_seq?,expected_tid?}` |

分隔符约定（与 `tree.select_child_index` 一致）：
`children[0]` 覆盖 `key < separators[0]`；`children[i]` 覆盖
`separators[i-1] <= key < separators[i]`；`children[-1]` 覆盖
`key >= separators[-1]`，因此 `len(separators)+1 == len(children)`。

## 核心模型

### 页分裂状态机

每次分裂显式走过：

```
READY -> CHECKING_FILL -> SPLIT_REQUIRED -> ALLOCATING_PAGE
      -> REDISTRIBUTING -> UPDATE_PARENT -> COMMITTED
```

任何不变量被破坏都会进入 `FAILED` 并抛出 `SplitViolation`。插入路径在叶子
满后执行分裂；父页因此增加子指针并可能级联分裂，根分裂会分配新根并使树高
加一——这就是“频繁 split 使树高快速增加”的机制。

**fillfactor 建模说明（教学简化）**：本模拟器把 `fillfactor` 定义为分裂触发
占用率，`trigger = ceil(capacity * fillfactor / 100)`，占用达到 trigger 即
分裂。因此 fillfactor 越低，分裂越早、越频繁。真实数据库（如 PostgreSQL）
中 fillfactor 主要控制建索引/批量加载时的初始填充率，页通常在写满时才分裂；
本项目是面向题设因果链的模拟审计模型，不代表真实内核行为。所有页均为模拟。

### 时间线与查询快照视图

所有事件按 `seq` 排序回放（同序号按 insert → split → rebuild_start →
rebuild_switch → reclaim 的次序）。查询的快照代际选择规则：

- `snapshot_seq < switch_seq`：看到旧代索引，根为 `rebuild.old_root`，
  路径应属于 `old` epoch；
- `snapshot_seq >= switch_seq`：看到新代索引，根为 `rebuild.new_root`，
  路径应属于 rebuild id 对应的 epoch。

查询区间 `[start_seq, end_seq]` 用于判断路径上的页是否在查询期间被回收；
页以唯一 `pid` 标识，`page_no` 回收后可被新页实例复用（会输出
`PAGE_NUMBER_REUSED` 信息，重叠使用则报 `PAGE_NO_COLLISION`）。

### 每个 TID 的有效索引路径

审计器遍历每一代根树，为每个 `(key, tid)` 收集物理 root→leaf 链，并用分隔符
路由重新解析做交叉验证，输出 `effective_paths: {tid: [PathRecord...]}`。
每条路径带 `valid` 与 `reasons`（页已回收、路由到别的叶子、断链等）。旧代
副本在回收后对“新遍历”无效，但对回收前结束的旧快照查询仍然有效。

## 报告输出

`AuditReport.to_dict()/to_json()` 的顶层关键字段：

- `ok`：是否没有 error 级发现；
- `findings`：全部检查结果（`code/severity/message/seq/refs`）；
- `erroneous_paths`：错误路径，含查询 id、记录路径、期望路径、逐条 issue；
- `duplicate_keys`：重复键/重复 TID 路径分组（唯一约束冲突或同一 TID 在同一
  代内有多条路径；非唯一索引下同键不同 TID 属合法，不报重复）；
- `effective_paths`：每个 TID 的全部有效/失效路径；
- `query_paths`：每个查询的快照代际、期望链、命中 TID 与判定；
- `recovery_order`：有序恢复步骤（含 `automatable` 与可执行 `payload`）；
- `timeline`、`tree_heights`、`stats`。

主要错误码：`SPLIT_RECORD_VIOLATION`、`TREE_PARTITION_VIOLATION`、
`BROKEN_PARENT_LINK`、`INVALID_SEPARATORS`、`DUPLICATE_KEY`、
`DUPLICATE_TID_PATH`、`PATH_PAGE_RECLAIMED`、`STALE_GENERATION_PATH`、
`NEW_GENERATION_BEFORE_SWITCH`、`PATH_WRONG_CHILD`、`PATH_KEY_ABSENT`、
`PATH_MISMATCH`、`REBUILD_PAGE_MAP_INCOMPLETE`、
`REBUILD_MISSED_CONCURRENT_INSERT`、`RECLAIM_BEFORE_SWITCH`、
`RECLAIM_TOO_EARLY` 等。

### 恢复顺序

规划器按在线 rebuild 安全协议生成严格有序的步骤：

1. `PAUSE_WRITES` 冻结写入；
2. `DRAIN_OLD_SNAPSHOT_QUERIES` 排空旧快照查询并确立回收屏障
   （`safe_reclaim_seq = max(旧查询 finish_seq, switch_seq) + 1`）；
3. `DELAY_RECLAIM`（可自动）把回收事件改到屏障之后；
4. `REPLAY_CONCURRENT_INSERTS`（可自动）按 seq 顺序把漏捕获插入经分裂状态机
   重放到新代索引；
5. `REMOVE_DUPLICATE_ENTRIES`（可自动）保留路由正确叶子上的副本，删除冗余
   同 TID 条目；唯一键冲突需人工裁决（`RESOLVE_UNIQUE_DUPLICATE_KEYS`）；
6. `REPAIR_TREE_STRUCTURE` 人工修复结构损坏或重建该代索引；
7. `RETRY_STALE_QUERY_PATHS` 让客户端按新根重新规划；
8. `RECLAIM_OLD_PAGES_BOTTOM_UP` 按叶子→内部页→旧根的顺序回收；
9. `VERIFY_EFFECTIVE_PATHS` 重跑验证器作为门禁。

`recovery.recover_scenario()` 会执行可自动步骤并重新审计：自带故障场景从
6 个 error 修复到 0 个 error（测试 `test_recover_scenario_repairs_all_injected_defects`
覆盖此闭环）。

## 测试覆盖

`python -m unittest` 共 27 个用例（运行时数量以实际输出为准），覆盖：

- 页分裂：FSM 阶段序列、非法转移、fillfactor 对分裂次数/树高的影响、
  全量 TID 可达、路由正确性、显式分裂重分布、重复键阻塞分裂、篡改 split
  记录被检出；
- rebuild 竞争：健康协议零错误、四代查询快照代际、跨代 TID 路径、漏捕获插入、
  重复 TID 错挂叶子、过早回收、恢复计划顺序与 payload；
- 查询快照：旧快照查询在回收前完成有效、长查询跨越回收、切换后用旧父页报错、
  切换前用新页报错、物理页号回收复用、错误子路由；
- 恢复与 CLI：JSON 契约、退出码、`--out`、demo 闭环、修复后重审计干净。

## 依赖

仅 Python 标准库，无第三方依赖；无需安装步骤，在仓库根目录直接运行
`python -m unittest` 即可。
