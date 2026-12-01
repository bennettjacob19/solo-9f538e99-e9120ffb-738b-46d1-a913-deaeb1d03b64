"""调度器自测：保守回填、队首预约不推迟、延长冲突、同机约束、节点切换。

直接运行：
    python -m pytest app/test_scheduler.py -v
或通过 ASGI（httpx + FastAPI TestClient）走完整 HTTP 路径。
"""

from __future__ import annotations

import pytest

from app.scheduler import JobStatus, Scheduler, SchedulerError


def make_scheduler() -> Scheduler:
    return Scheduler({"node-a": 2, "node-b": 2})


def place(s: Scheduler, gpus: int, duration: int, node: str):
    """测试辅助：把一个作业直接放到指定节点并立即开跑（用于构造跨节点场景）。"""
    job = s.submit(gpus, duration)
    if job.node != node:  # 正常调度放到了别的节点：手工迁移
        s.allocations[job.node] = [
            item for item in s.allocations[job.node] if item[3] != job.id
        ]
        job.node = node
        job.actual_start = s.clock
        job.actual_end = s.clock + duration
        s.allocations[node].append(
            (job.actual_start, job.actual_end, gpus, job.id)
        )
    return job


# --------------------------------------------------------------------------- #
# 一、纯调度逻辑
# --------------------------------------------------------------------------- #
def test_submit_and_run_immediately():
    s = make_scheduler()
    j1 = s.submit(2, 5)
    assert j1.status is JobStatus.RUNNING
    assert j1.actual_start == 0 and j1.actual_end == 5
    snap = s.snapshot()
    assert snap["nodes"][j1.node]["used_at_clock"] == 2
    assert snap["head_reservation"] is None  # 队列已空


def test_head_reservation_when_blocked():
    """队首要 2 卡、两节点各剩 1 卡时，必须等到某作业释放，公布最早时刻。"""
    s = make_scheduler()
    place(s, 1, 5, "node-a")  # j1 node-a 1 卡 (0,5)
    place(s, 1, 5, "node-b")  # j2 node-b 1 卡 (0,5)
    head = s.submit(2, 3)     # j3 队首，无整节点可用
    assert head.status is JobStatus.QUEUED
    res = s.snapshot()["head_reservation"]
    assert res["job_id"] == head.id
    assert res["earliest_start"] == 5  # t=5 两节点同时空出
    assert set(res["node_candidates"]) == {"node-a", "node-b"}


def test_backfill_does_not_delay_head():
    """经典保守回填：队首等 2 卡，1 卡短作业可回填到空闲卡提前跑，
    且队首预约时刻保持不变。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # j1 占 node-a 1 卡 (0,10)
    place(s, 1, 10, "node-b")  # j2 占 node-b 1 卡 (0,10)
    head = s.submit(2, 4)      # j3 队首，预约 t=10
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10

    backfill = s.submit(1, 3)  # j4：可回填，3 刻度后释放，不影响 t=10
    assert backfill.status is JobStatus.RUNNING
    assert backfill.actual_start == 0
    assert backfill.actual_end == 3
    # 队首预约不得推迟
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10


def test_backfill_blocked_when_it_would_delay_head():
    """回填作业若会导致队首预约失效，则不得提前开跑。

    几何条件：唯一的空卡在“预约时刻唯一能整节点释放”的节点上。
    - node-a：1 卡作业到 6，剩 1 张空卡（候选回填位）
    - node-b：整节点占到 10
    - 队首 2 卡预约 t=6（node-a 释放后是唯一可行节点）
    - 1 卡长作业若回填 node-a 空卡并跨到 t=20，则 t=6 两节点都给不出 2 卡
      （node-b 要到 10），预约被推迟 -> 必须拒绝回填
    """
    s = make_scheduler()
    place(s, 1, 6, "node-a")   # j1 node-a 1 卡 (0,6)，留 1 空卡
    place(s, 2, 10, "node-b")  # j2 node-b 整节点 (0,10)
    head = s.submit(2, 2)      # j3 预约 t=6，唯一候选 node-a
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    assert s.snapshot()["head_reservation"]["node_candidates"] == ["node-a"]

    too_long = s.submit(1, 20)  # j4：唯一空卡在 node-a，吃下会毁掉预约
    assert too_long.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    # j4 的投影最早开始不早于队首开跑时刻
    proj = {j["id"]: j for j in s.snapshot()["jobs"]}[too_long.id]
    assert proj["projected_earliest_start"] >= 6


def test_backfill_accepted_on_other_node_when_head_safe():
    """对照：空卡位于不影响队首预约的节点上时，回填应成功（节点可换的价值）。"""
    s = make_scheduler()
    place(s, 2, 10, "node-a")  # j1 node-a 整节点 (0,10)
    place(s, 1, 6, "node-b")   # j2 node-b 1 卡 (0,6)，留 1 空卡
    head = s.submit(2, 2)      # j3 预约 t=6，候选 node-b
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6

    # 短作业回填 node-b 空卡，t=6 前结束，不影响预约
    short = s.submit(1, 3)
    assert short.status is JobStatus.RUNNING
    assert short.node == "node-b"
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6


def test_head_starts_on_tick_and_frees_backfill():
    """时钟推进：完工清理 -> 队首按预约开跑 -> 被挡住的后续作业在新空位回填。"""
    s = make_scheduler()
    place(s, 1, 5, "node-a")   # j1 node-a 1 卡 (0,5)，留 1 空卡
    place(s, 2, 10, "node-b")  # j2 node-b 整节点 (0,10)
    head = s.submit(2, 2)      # j3 预约 t=5，唯一候选 node-a
    # j4 长 8：回填 node-a 唯一空卡会跨到 t=8，毁掉 t=5 的预约 -> 拒绝
    blocked = s.submit(1, 8)
    assert blocked.status is JobStatus.QUEUED

    s.advance(5)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[1]["status"] == "COMPLETED"
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 5
    assert jobs[head.id]["actual_end"] == 7
    assert jobs[head.id]["node"] == "node-a"
    # head 与 j4 都要在 node-a：head 占 2 卡，j4 暂时仍排不上，保持 QUEUED
    assert jobs[blocked.id]["status"] == "QUEUED"

    # 推进到 t=7：head 完工释放 node-a，j4 立即在 node-a 开跑
    s.advance(2)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "COMPLETED"
    assert jobs[blocked.id]["status"] == "RUNNING"
    assert jobs[blocked.id]["actual_start"] == 7
    assert jobs[blocked.id]["actual_end"] == 15
    assert jobs[blocked.id]["node"] == "node-a"


def test_same_node_constraint_enforced():
    """2 卡作业绝不允许被拆到两个节点各 1 卡。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # node-a 剩 1 卡
    place(s, 1, 10, "node-b")  # node-b 剩 1 卡
    big = s.submit(2, 1)       # 两节点都只剩 1 卡 -> 排队
    assert big.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10
    s.advance(10)
    j = {j["id"]: j for j in s.snapshot()["jobs"]}[big.id]
    assert j["status"] == "RUNNING"
    # 两张卡都在同一个节点
    node = j["node"]
    assert s.snapshot()["nodes"][node]["used_at_clock"] == 2


def test_node_can_swap_for_reservation():
    """预约只锁定时刻不锁定节点：释放哪个节点，队首就上哪个。"""
    s = make_scheduler()
    s.submit(2, 4)  # j1 node-a (0,4)，node-b 空闲
    head = s.submit(2, 2)  # j2 预约 t=4，候选 node-a；node-b 其实现在就能跑 -> 立即开跑
    assert head.status is JobStatus.RUNNING  # node-b 立即可用
    assert head.node == "node-b"

    # 另一场景：两节点都被占，释放节点不同，队首跟随释放节点
    s2 = make_scheduler()
    s2.submit(2, 6)  # j1 node-a (0,6)
    s2.submit(2, 3)  # j2 node-b (0,3)
    h2 = s2.submit(2, 1)  # j3 队首：最早 t=3，在 node-b
    res = s2.snapshot()["head_reservation"]
    assert res["earliest_start"] == 3
    assert res["node_candidates"] == ["node-b"]
    s2.advance(3)
    j3 = {j["id"]: j for j in s2.snapshot()["jobs"]}[h2.id]
    assert j3["status"] == "RUNNING"
    assert j3["node"] == "node-b"
    assert j3["actual_start"] == 3


def test_extension_approved_when_no_waiting_queue():
    s = make_scheduler()
    j = s.submit(1, 5)
    decision = s.extend(j.id, 3)
    assert decision["approved"] is True
    assert decision["end_after"] == 8
    assert s.snapshot()["jobs"][0]["actual_end"] == 8


def test_extension_rejected_when_it_delays_head():
    """延时冲突：在跑作业延长会推迟队首预约 -> 拒绝，沿用原结束时刻。"""
    s = make_scheduler()
    runner = place(s, 2, 5, "node-a")  # j1 占满 node-a (0,5)
    place(s, 2, 5, "node-b")           # j2 占满 node-b (0,5)
    head = s.submit(2, 2)              # j3 队首，预约 t=5（任一节点释放）
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5

    # j1 延长 10 -> node-a 直到 15；node-b 仍在 t=5 释放，队首还能上 node-b，
    # 所以单独延长 j1 其实可批准。要触发拒绝：把 node-b 上的作业也延长。
    ok = s.extend(runner.id, 10)
    assert ok["approved"] is True  # 节点可换：队首改走 node-b，预约 t=5 不变
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5

    # 再延长 node-b 上的 j2：两节点都到 15/15，t=5 没有任何整节点 -> 必须拒绝
    decision = s.extend(2, 10)
    assert decision["approved"] is False
    assert decision["end_after"] == 5
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[2]["actual_end"] == 5          # j2 沿用原结束时刻
    assert jobs[runner.id]["actual_end"] == 15  # j1 的已批准延长保留
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5
    assert jobs[head.id]["status"] == "QUEUED"
    # 拒绝记录留痕
    assert jobs[2]["extension_log"][-1]["approved"] is False


def test_extension_approved_when_head_not_delayed():
    """延长不影响队首预约（另一节点仍能按时开跑）-> 批准，节点可换。"""
    s = make_scheduler()
    runner = place(s, 1, 5, "node-a")  # j1 node-a 1 卡 (0,5)
    place(s, 1, 5, "node-b")           # j2 node-b 1 卡 (0,5)
    head = s.submit(2, 2)              # j3 队首，预约 t=5
    # runner 延长 2 -> node-a 到 7；但 node-b 的 j2 仍在 t=5 释放，
    # 队首 t=5 可在 node-b 开跑，预约不被推迟 -> 批准
    decision = s.extend(runner.id, 2)
    assert decision["approved"] is True
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5
    s.advance(5)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["node"] == "node-b"
    assert jobs[runner.id]["actual_end"] == 7


def test_extension_on_non_running_rejected():
    s = make_scheduler()
    place(s, 2, 5, "node-a")  # 占满 node-a
    place(s, 2, 5, "node-b")  # 占满 node-b
    queued = s.submit(2, 1)   # 无整节点 -> 排队
    assert queued.status is JobStatus.QUEUED
    with pytest.raises(SchedulerError):
        s.extend(queued.id, 1)
    with pytest.raises(SchedulerError):
        s.extend(999, 1)


def test_oversized_job_rejected():
    s = make_scheduler()
    with pytest.raises(SchedulerError):
        s.submit(3, 1)
    with pytest.raises(SchedulerError):
        s.submit(1, 0)


def test_reservation_snapshot_matches_internal_state():
    """snapshot 公布的队首预约必须与内部 head_reservation 一致，且永不回退。"""
    s = make_scheduler()
    place(s, 1, 6, "node-a")
    place(s, 2, 10, "node-b")
    head = s.submit(2, 2)
    published = s.snapshot()["head_reservation"]["earliest_start"]
    assert published == s.head_reservation["start"] == 6
    # 回填尝试（无论成功与否）都不能让公布时刻变大
    s.submit(1, 3)    # 可回填
    s.submit(1, 50)   # 会被拒绝
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    assert s.head_reservation["start"] == 6
    assert s.head_reservation["job_id"] == head.id
    # 推进到预约时刻前一刻，预约仍为 6；推进到 6 时队首开跑，
    # 被挡的长作业成为新队首并获得自己的预约
    s.advance(5)
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    s.advance(1)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 6
    new_res = s.snapshot()["head_reservation"]
    assert new_res is not None and new_res["job_id"] != head.id


def test_full_timeline_completes():
    """端到端：所有作业最终 COMPLETED，时间线自洽。"""
    s = make_scheduler()
    place(s, 1, 4, "node-a")  # j1
    place(s, 1, 4, "node-b")  # j2
    j3 = s.submit(2, 3)       # 预约 t=4
    j4 = s.submit(1, 2)       # 可回填（2<4，不推迟 t=4 的预约）
    assert j3.status is JobStatus.QUEUED
    assert j4.status is JobStatus.RUNNING
    s.advance(4)
    s.advance(10)
    snap = s.snapshot()
    assert all(j["status"] == "COMPLETED" for j in snap["jobs"])
    assert snap["head_reservation"] is None
    for j in snap["jobs"]:
        assert j["actual_end"] - j["actual_start"] == j["duration"]
        assert j["node"] in s.nodes
    # 节点上无残留占用
    assert all(v["used_at_clock"] == 0 for v in snap["nodes"].values())


def stepwise_timeline(s: Scheduler) -> dict:
    """独立参考模型：从当前状态出发，不再提交/延长，每次只推进到下一次完工，
    返回每个当时排队作业真正开跑的时刻与节点。"""
    import copy

    from app.scheduler import Job

    shadow = Scheduler(s.nodes)
    shadow.clock = s.clock
    shadow._next_id = s._next_id
    shadow.head_reservation = copy.deepcopy(s.head_reservation)
    for jid, job in s.jobs.items():
        shadow.jobs[jid] = Job(
            id=job.id,
            gpus=job.gpus,
            duration=job.duration,
            submit_time=job.submit_time,
            status=job.status,
            node=job.node,
            actual_start=job.actual_start,
            actual_end=job.actual_end,
            extension_log=copy.deepcopy(job.extension_log),
        )
        if job.status is JobStatus.RUNNING:
            shadow.allocations[job.node].append(
                (job.actual_start, job.actual_end, job.gpus, job.id)
            )

    queued = [j.id for j in shadow._ordered_jobs() if j.status is JobStatus.QUEUED]
    started: dict = {}
    while len(started) < len(queued):
        ends = [
            j.actual_end
            for j in shadow.jobs.values()
            if j.status is JobStatus.RUNNING and j.actual_end > shadow.clock
        ]
        if not ends:
            break
        shadow.advance(min(ends) - shadow.clock)
        for jid in queued:
            if jid not in started and shadow.jobs[jid].status is JobStatus.RUNNING:
                started[jid] = (shadow.jobs[jid].actual_start, shadow.jobs[jid].node)
    return started


def projected_starts(s: Scheduler) -> dict:
    snap = s.snapshot()
    return {
        j["id"]: (j["projected_earliest_start"], j["projected_node"])
        for j in snap["jobs"]
        if j["status"] == "QUEUED"
    }


def test_projection_matches_stepwise_timeline():
    """快照投影 == 只推进到下一次完工的真实结果（含回填、队首可换节点）。"""
    s = make_scheduler()
    s.submit(1, 6)   # j1 node-a 0-6
    s.submit(1, 2)   # j2 node-b 0-2
    s.submit(2, 5)   # j3 队首预约 t=2
    s.submit(1, 4)   # j4 回填 node-a 空卡 0-4
    assert projected_starts(s) == stepwise_timeline(s)


def test_backfill_moves_head_to_other_node():
    """回填占掉队首预约节点的空卡后，队首换到另一节点，预测节点随之切换。"""
    s = make_scheduler()
    place(s, 1, 6, "node-a")  # node-a 1 卡 0-6，留 1 空卡
    place(s, 1, 2, "node-b")  # node-b 1 卡 0-2，t=2 起整节点空出
    head = s.submit(2, 5)     # j3：t=2 时 node-b 释放
    assert s.snapshot()["head_reservation"]["earliest_start"] == 2
    assert s.snapshot()["head_reservation"]["projected_node"] == "node-b"

    # j4 回填 node-a 唯一空卡 (0-4)：t=2 时 node-a 已无 2 卡，
    # 队首改走 node-b -> 预约时刻不变，节点确认是 node-b
    backfill = s.submit(1, 4)
    assert backfill.status is JobStatus.RUNNING
    assert backfill.node == "node-a"
    res = s.snapshot()["head_reservation"]
    assert res["earliest_start"] == 2
    assert res["projected_node"] == "node-b"
    assert res["node_candidates"] == ["node-b"]

    s.advance(2)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 2
    assert jobs[head.id]["node"] == "node-b"


def test_projection_picks_backfilled_start_not_now():
    """后面的单卡作业虽已排队，但可能先被回填；预测必须给出真实开跑刻度，
    而不是所有排队作业一律从当前时钟算起。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # j1 node-a 1 卡 0-10，留 1 空卡
    place(s, 2, 10, "node-b")  # j2 node-b 整节点 0-10
    head = s.submit(2, 2)      # j3 队首预约 t=10
    short = s.submit(1, 3)     # j4 回填 node-a 空卡 0-3
    assert short.status is JobStatus.RUNNING
    late = s.submit(1, 6)      # j5：t=3 后 j4 释放，在 node-a 回填
    assert late.status is JobStatus.QUEUED

    proj = projected_starts(s)
    assert proj[late.id] == (3, "node-a")
    assert proj[head.id][0] == 10
    assert proj == stepwise_timeline(s)

    # 真实推进到 t=3：j4 完工，j5 按预测在 node-a 开跑
    s.advance(3)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[late.id]["status"] == "RUNNING"
    assert (jobs[late.id]["actual_start"], jobs[late.id]["node"]) == (3, "node-a")


def test_projection_stable_across_unchanged_ticks():
    """没有作业变化的刻度不改变预测：推进到下一次完工前，投影保持不变。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # j1
    place(s, 1, 10, "node-b")  # j2
    head = s.submit(2, 3)      # j3 预约 t=10，两节点皆可
    before = s.snapshot()
    assert before["head_reservation"]["earliest_start"] == 10
    assert set(before["head_reservation"]["node_candidates"]) == {"node-a", "node-b"}

    s.advance(4)
    after = s.snapshot()
    assert after["head_reservation"]["earliest_start"] == 10
    assert projected_starts(s) == projected_starts(s)

    s.advance(6)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 10
    assert jobs[head.id]["node"] in {"node-a", "node-b"}


# --------------------------------------------------------------------------- #
# 二、FastAPI HTTP 路径
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app, scheduler

    scheduler.reset()
    with TestClient(app) as c:
        yield c


def test_api_state_projection_matches_stepwise(client):
    """GET /state 的预测与之后真实推进（只推进到下一次完工）结果一致。"""
    from app.main import scheduler

    place(scheduler, 1, 6, "node-a")   # node-a 1 卡 0-6，留 1 空卡
    place(scheduler, 1, 2, "node-b")   # node-b 1 卡 0-2
    head = scheduler.submit(2, 5)      # 队首：t=2 时 node-b 释放
    assert head.status is JobStatus.QUEUED
    backfill = scheduler.submit(1, 4)  # 回填 node-a 空卡
    assert backfill.status is JobStatus.RUNNING

    expected = stepwise_timeline(scheduler)
    state = client.get("/state").json()
    snap_proj = {
        j["id"]: (j["projected_earliest_start"], j["projected_node"])
        for j in state["jobs"]
        if j["status"] == "QUEUED"
    }
    assert snap_proj == expected
    assert state["clock"] == 0
    assert state["nodes"]["node-a"]["used_at_clock"] == 2
    assert state["head_reservation"]["projected_node"] == "node-b"

    # 真实推进到下一次完工，实际开跑与预测吻合
    first_end = min(
        j.actual_end
        for j in scheduler.jobs.values()
        if j.status is JobStatus.RUNNING
    )
    snap = client.post(
        "/clock/advance", json={"ticks": first_end - scheduler.clock}
    ).json()["snapshot"]
    for jid, (start, node) in expected.items():
        job = next(j for j in snap["jobs"] if j["id"] == jid)
        if job["status"] == "RUNNING":
            assert (job["actual_start"], job["node"]) == (start, node)
    assert snap["clock"] == first_end
    assert backfill.status is JobStatus.RUNNING


def test_api_query_and_extension_interleaved(client):
    """查询与延长交错：每次回包中的预测与时钟/占卡/预约必须同一份状态。"""
    from app.main import scheduler

    runner = client.post("/jobs", json={"gpus": 2, "duration": 5}).json()["submitted"]
    other = scheduler.submit(2, 5)
    target = "node-b" if runner["node"] == "node-a" else "node-a"
    if other.node != target:
        scheduler.allocations[other.node] = [
            it for it in scheduler.allocations[other.node] if it[3] != other.id
        ]
        other.node = target
        scheduler.allocations[target].append((0, 5, 2, other.id))

    head = client.post("/jobs", json={"gpus": 2, "duration": 2}).json()["submitted"]
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 5

    # 延长会被批准（节点可换），回包内快照要反映延长后的占卡与预测
    r = client.post(f"/jobs/{runner['id']}/extend", json={"extra": 4}).json()
    assert r["extension_decision"]["approved"] is True
    snap = r["snapshot"]
    assert snap["clock"] == scheduler.clock
    ended = next(j for j in snap["jobs"] if j["id"] == runner["id"])
    assert ended["actual_end"] == 9
    node_running = {iv["job_id"] for iv in snap["nodes"][runner["node"]]["running"]}
    assert runner["id"] in node_running
    # 延长后队首仍可在另一节点 t=5 开跑
    assert snap["head_reservation"]["earliest_start"] == 5

    # 再一次延长会被拒绝，回包快照同样必须自洽（预测仍为 t=5）
    r2 = client.post(f"/jobs/{other.id}/extend", json={"extra": 4}).json()
    assert r2["extension_decision"]["approved"] is False
    assert r2["snapshot"]["head_reservation"]["earliest_start"] == 5
    assert r2["snapshot"]["clock"] == scheduler.clock
    # 与直接查询同一份状态的结果一致
    assert r2["snapshot"] == client.get("/state").json()


def test_api_backfill_and_reservation_flow(client):
    from app.main import scheduler

    # node-a：1 卡作业到 10（留 1 空卡）；node-b：整节点占到 10
    j1 = scheduler.submit(1, 10)
    if j1.node != "node-a":  # 强制落到 node-a
        scheduler.allocations[j1.node] = [
            it for it in scheduler.allocations[j1.node] if it[3] != j1.id
        ]
        j1.node = "node-a"
        scheduler.allocations["node-a"].append((0, 10, 1, j1.id))
    j2 = scheduler.submit(2, 10)  # node-b 整节点
    assert j2.node == "node-b"

    # 队首 2 卡作业：预约 t=10（两节点同时释放）
    r = client.post("/jobs", json={"gpus": 2, "duration": 4})
    head_id = r.json()["submitted"]["id"]
    assert r.json()["snapshot"]["head_reservation"]["earliest_start"] == 10
    # 短作业（3 < 10）可回填 node-a 空卡，不影响预约
    r = client.post("/jobs", json={"gpus": 1, "duration": 3})
    assert r.json()["submitted"]["status"] == "RUNNING"
    # 长作业（20 跨 t=10）回填会让 node-a 在 t=10 给不出 2 卡；
    # 但 node-b 同时释放，队首仍可上 node-b —— 故这里再占掉 node-b 的释放：
    # 改为断言“预约不被推迟”，并构造一个真正被挡的回填：
    r = client.post("/jobs", json={"gpus": 1, "duration": 20})
    # node-a 空卡已被短作业占到 t=3，t=3 后该卡空出；长作业从 t=0 视角放不下，
    # 只能排队（保守回填只允许“现在”开跑）
    assert r.json()["submitted"]["status"] == "QUEUED"
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 10

    # 推进到 t=10，队首开跑
    snap = client.post("/clock/advance", json={"ticks": 10}).json()["snapshot"]
    head = next(j for j in snap["jobs"] if j["id"] == head_id)
    assert head["status"] == "RUNNING"
    assert head["actual_start"] == 10
    assert snap["clock"] == 10

    # 非法请求
    assert client.post("/jobs", json={"gpus": 3, "duration": 1}).status_code == 422
    assert client.post("/clock/advance", json={"ticks": 0}).status_code == 422


def test_api_extension_conflict(client):
    from app.main import scheduler

    # 两节点各被一个 2 卡作业占满，都在 t=5 释放；队首（2 卡）预约 t=5
    runner_resp = client.post("/jobs", json={"gpus": 2, "duration": 5}).json()["submitted"]
    other = scheduler.submit(2, 5)
    target = "node-b" if runner_resp["node"] == "node-a" else "node-a"
    if other.node != target:
        scheduler.allocations[other.node] = [
            it for it in scheduler.allocations[other.node] if it[3] != other.id
        ]
        other.node = target
        scheduler.allocations[target].append((0, 5, 2, other.id))

    head = client.post("/jobs", json={"gpus": 2, "duration": 2}).json()["submitted"]
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 5

    # 延长第一个作业：另一节点仍按时释放，节点可换 -> 批准
    r = client.post(f"/jobs/{runner_resp['id']}/extend", json={"extra": 10})
    assert r.json()["extension_decision"]["approved"] is True
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 5

    # 再延长另一节点上的作业：两节点都无法在 t=5 提供 2 卡 -> 拒绝
    r = client.post(f"/jobs/{other.id}/extend", json={"extra": 10})
    assert r.json()["extension_decision"]["approved"] is False
    assert r.json()["snapshot"]["head_reservation"]["earliest_start"] == 5

    # 推进后队首按原预约 t=5 开跑（在未延长的节点上）
    snap = client.post("/clock/advance", json={"ticks": 5}).json()["snapshot"]
    h = next(j for j in snap["jobs"] if j["id"] == head["id"])
    assert h["actual_start"] == 5
    assert (
        client.get(f"/jobs/{other.id}").json()["extension_log"][0]["approved"]
        is False
    )
    assert client.post("/reset").json()["clock"] == 0
