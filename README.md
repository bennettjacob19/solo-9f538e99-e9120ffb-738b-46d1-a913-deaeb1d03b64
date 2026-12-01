# GPU 批处理队列调度演练

FastAPI 实现的调度演练：模拟 **2 个节点 × 每节点 2 张 GPU**，作业申请的卡必须
全部落在同一节点；演练时钟只能手动推进。

## 调度规则

1. **同机约束**：一个作业的 N 张卡必须在同一节点，不允许跨节点拆分。
2. **队首预约**：队列第一个作业（按提交顺序）当前放不下时，公布全集群
   “最早可开跑时刻”（`GET /state` 的 `head_reservation`）。预约只锁定
   **时刻**，不锁定节点——哪个节点先满足就上哪个。
3. **预约不推迟**：后续任何调度（回填、延长）都不得让队首的预约时刻变大；
   实现上对同一队首用 `min(旧预约, 新计算值)` 维护，并在每次试探后做
   “模拟占用 + 全节点可行性”校验。
4. **保守回填**：队首等待时，后续作业若能**现在**开跑、且不破坏队首预约，
   就立即启动；否则继续排队。
5. **延长裁决**：RUNNING 作业可申请延长。若延长会推迟队首预约则拒绝，
   作业沿用原结束时刻，裁决记录写入该作业的 `extension_log`；无排队作业时
   延长总是批准。
6. 时钟由 `POST /clock/advance` 显式推进；推进时先完工清理，再跑调度。

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开交互文档
open http://localhost:8000/docs      # Linux: xdg-open http://localhost:8000/docs
```

容器内跑自测：

```bash
docker compose run --rm api python -m pytest app/test_scheduler.py -v
```

## 本地（无 Docker）运行

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
python3 -m pytest app/test_scheduler.py -v
```

## API 一览（均在 /docs 可试）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/jobs` | 提交作业，body `{"gpus": 1~2, "duration": >0}`，返回作业与全量快照 |
| POST | `/clock/advance` | 推进演练时钟，body `{"ticks": >0}` |
| POST | `/jobs/{id}/extend` | 在跑作业申请延长，body `{"extra": >0}`，返回批准/拒绝裁决 |
| GET | `/state` | 时钟、节点实时占用、队首预约、全部作业时间线与投影开始时刻 |
| GET | `/jobs` / `/jobs/{id}` | 作业列表 / 单作业 |
| POST | `/reset` | 清空作业、时钟归零 |

`GET /state` 关键字段：

- `head_reservation`：队首预约。`earliest_start` 为队首预计开跑时刻，
  `projected_node` 为按现有规则实际会落到的节点，`node_candidates` 列出该
  时刻同样可行的全部节点（节点可换）；`projected_end` 为预计完工时刻。
- 每个作业的 `actual_start / actual_end / node`：实际时间线；
  QUEUED 作业另有 `projected_earliest_start / projected_node /
  projected_node_candidates` 预测。
- `nodes.*.running`：节点上的占用区间 `[start, end)` 与用卡数。

### 预测口径

排队作业的 `projected_*` 由影子调度器推演得到：复制当前时钟、作业、真实占用
与队首预约，**假定不再提交作业、不再申请延长**，每次只把时钟推进到下一次
完工（跳过没有作业变化的刻度），让同一套队首预约 / 保守回填 / 节点可换规则
继续跑，记录每个作业真正被启动的时刻与节点。因此预测会体现“后面的短作业先
被回填”“回填挤占后队首改走另一节点”等情况，而不是按提交顺序简单贪心。若从
快照出发逐次推进到下一次完工，实际结果与当时的预测一致。

每次变更接口（提交 / 推进 / 延长 / 重置）在**同一把锁内**完成状态变更并生成
回包快照，所以回包中的预测与时钟、占卡、预约必然对应同一份调度状态；查询期间
并发提交或申请延长不会让二者错位。

## 演练示例（curl）

```bash
curl -s -X POST localhost:8000/jobs -H 'Content-Type: application/json' \
  -d '{"gpus":1,"duration":10}'
curl -s -X POST localhost:8000/jobs -H 'Content-Type: application/json' \
  -d '{"gpus":2,"duration":10}'
curl -s -X POST localhost:8000/jobs -H 'Content-Type: application/json' \
  -d '{"gpus":2,"duration":4}'      # 队首，预约 t=10
curl -s localhost:8000/state | python3 -m json.tool
curl -s -X POST localhost:8000/clock/advance -H 'Content-Type: application/json' \
  -d '{"ticks":10}'
```

## 代码结构

```
app/
  scheduler.py       # 纯调度逻辑（无 Web 依赖），区间可行性 + 保守回填 + 预约约束 + 影子推演预测
  main.py            # FastAPI 路由与 Pydantic 校验
  test_scheduler.py  # 23 个自测：纯逻辑 + 预测一致性 + HTTP(ASGI TestClient)
Dockerfile
docker-compose.yml
requirements.txt
```
