import asyncio
import uuid
from collections.abc import Callable

from sqlalchemy.ext.asyncio import AsyncEngine

from .config import Settings
from .conversation_context import estimate_tokens
from .db import check_database, create_schema
from .on_demand_audit import OnDemandAuditService
from .repository import ResearchRepository
from .schemas import OnDemandAuditResult, RunEventResult, RunStatus
from .worker import ResearchWorker
from .workflow import ResearchWorkflow

TERMINAL_STATUSES = {
    "completed",
    "needs_revision",
    "insufficient_evidence",
    "failed",
    "cancelled",
}

VISIBLE_EVENTS = {
    "route_selected",
    "routing",
    "planning",
    "interpreting",
    "searching",
    "fetching",
    "checkpoint_resumed",
    "coverage_assessing",
    "synthesizing",
    "writing",
    "rewriting",
    "editing",
    "answering",
    "verifying",
    "writer_citation_retry",
    "run_retry_scheduled",
    "stage_degraded",
    "verification_degraded",
}


async def ensure_local_database(engine: AsyncEngine) -> None:
    """Start the Compose PostgreSQL service when the configured database is unavailable."""
    try:
        await check_database(engine)
    except Exception:
        try:
            process = await asyncio.create_subprocess_exec(
                "docker",
                "compose",
                "up",
                "-d",
                "postgres",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Docker CLI 未安装或不在 PATH 中。") from exc
        _stdout, stderr = await process.communicate()
        if process.returncode != 0:
            detail = stderr.decode(errors="replace").strip()
            raise RuntimeError(
                "无法启动 PostgreSQL。请先打开 Docker Desktop。"
                + (f" Docker: {detail}" if detail else "")
            ) from None
        for _ in range(30):
            try:
                await check_database(engine)
                break
            except Exception:
                await asyncio.sleep(1)
        else:
            raise RuntimeError("PostgreSQL 启动后 30 秒内仍不可连接。")
    await create_schema(engine)


class InteractiveChat:
    def __init__(
        self,
        settings: Settings,
        repository: ResearchRepository,
        workflow: ResearchWorkflow,
        worker: ResearchWorker,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._workflow = workflow
        self._worker = worker
        self._input = input_fn
        self._output = output_fn
        self.conversation_id: uuid.UUID | None = None
        self.mode = "auto"
        self.last_content: str | None = None
        self.last_status: RunStatus | None = None

    async def run(self) -> None:
        self._output("Evidence Research Agent 交互模式。输入 /help 查看命令。")
        while True:
            label = str(self.conversation_id)[:8] if self.conversation_id else "new"
            try:
                content = (
                    await asyncio.to_thread(self._input, f"\n[{label} | {self.mode}] 你: ")
                ).strip()
            except (EOFError, KeyboardInterrupt):
                self._output("\n已退出。")
                return
            if not content:
                continue
            if content.startswith("/"):
                if await self._handle_command(content):
                    return
                continue
            await self._submit(content)

    async def _handle_command(self, command: str) -> bool:
        name, _, argument = command.partition(" ")
        name = name.lower()
        argument = argument.strip()
        if name in {"/quit", "/exit"}:
            self._output("已退出。")
            return True
        if name == "/help":
            self._output(
                "/new 新会话  /resume 恢复会话  /mode <auto|research|answer|rewrite>\n"
                "/context 查看会话记忆  /audit <问题> 查看报告论断依据\n"
                "/retry 重试上一条输入  /show 重显结果  /quit 退出"
            )
            return False
        if name == "/new":
            self.conversation_id = None
            self.last_content = None
            self.last_status = None
            self._output("已切换到新会话。")
            return False
        if name == "/mode":
            if argument not in {"auto", "research", "answer", "rewrite"}:
                self._output("可选 mode：auto、research、answer、rewrite。")
            else:
                self.mode = argument
                self._output(f"当前 mode：{self.mode}")
            return False
        if name == "/resume":
            await self._resume()
            return False
        if name == "/context":
            if self.conversation_id is None:
                self._output("当前是新会话，还没有会话记忆。")
            else:
                summary, memory = await self._repository.get_conversation_memory(
                    self.conversation_id
                )
                self._output(f"会话摘要：{summary or '暂无'}")
                self._output(f"当前主题：{memory.get('active_topic') or '暂无'}")
                preferences = memory.get("writing_preferences") or []
                self._output("写作偏好：" + ("；".join(preferences) if preferences else "暂无"))
                snapshot = await self._repository.get_latest_memory_snapshot(
                    self.conversation_id
                )
                messages = await self._repository.list_conversation_messages(
                    self.conversation_id
                )
                tokens = sum(estimate_tokens(item.content) for item in messages)
                trigger = int(
                    self._settings.context_window_tokens
                    * self._settings.context_compaction_trigger_ratio
                )
                self._output(
                    f"上下文：约 {tokens} tokens / {trigger} 压缩阈值 "
                    f"({min(100, round(tokens / max(1, trigger) * 100))}%)；"
                    f"摘要版本 v{snapshot.version if snapshot else 0}"
                )
            return False
        if name == "/audit":
            if self.conversation_id is None:
                self._output("当前是新会话，还没有报告可审计。")
            elif not argument:
                self._output("用法：/audit <关于当前报告的自然语言问题>")
            else:
                try:
                    result = await OnDemandAuditService(
                        self._settings,
                        self._repository,
                    ).audit(self.conversation_id, argument)
                    self._display_audit(result)
                except ValueError as exc:
                    self._output(f"无法审计：{exc}")
            return False
        if name == "/retry":
            if self.last_content is None:
                self._output("当前没有可重试的输入。")
            else:
                await self._submit(self.last_content)
            return False
        if name == "/show":
            if self.last_status is None:
                self._output("当前没有可显示的结果。")
            else:
                self._display_result(self.last_status)
            return False
        self._output("未知命令。输入 /help 查看可用命令。")
        return False

    async def _resume(self) -> None:
        conversations = await self._repository.list_conversations(limit=10)
        if not conversations:
            self._output("还没有历史会话。")
            return
        self._output("最近会话：")
        for index, item in enumerate(conversations, start=1):
            last = " ".join((item.last_message or "暂无消息").split())[:70]
            timestamp = item.updated_at.astimezone().strftime("%m-%d %H:%M")
            self._output(f"  {index}. {timestamp}  {item.title[:50]}  ({item.message_count} 条)")
            self._output(f"     {last}")
        try:
            choice = (await asyncio.to_thread(self._input, "选择编号，回车取消: ")).strip()
            selected = int(choice) - 1
        except (ValueError, EOFError, KeyboardInterrupt):
            return
        if selected < 0 or selected >= len(conversations):
            self._output("编号无效。")
            return
        self.conversation_id = conversations[selected].conversation_id
        self.last_content = None
        self.last_status = None
        self._output(f"已恢复：{conversations[selected].title}")

    async def _submit(self, content: str) -> None:
        queued = await self._workflow.enqueue_message(content, self.conversation_id, mode=self.mode)
        self.conversation_id = queued.conversation_id
        self.last_content = content
        self._output(f"任务已提交：{str(queued.run_id)[:8]}")
        self.last_status = await self._execute_with_progress(queued.run_id)
        self._display_result(self.last_status)

    async def _execute_with_progress(self, run_id: uuid.UUID) -> RunStatus:
        async def process_until_terminal() -> None:
            while True:
                status = await self._repository.get_run_status(run_id)
                if status.status in TERMINAL_STATUSES:
                    return
                await self._worker.run_target(run_id)
                await asyncio.sleep(self._settings.worker_poll_seconds)

        task = asyncio.create_task(process_until_terminal())
        after_id = 0
        try:
            while not task.done():
                events = await self._repository.list_run_events(run_id, after_id)
                after_id = self._display_events(events, after_id)
                await asyncio.sleep(0.5)
            await task
            events = await self._repository.list_run_events(run_id, after_id)
            self._display_events(events, after_id)
        finally:
            if not task.done():
                task.cancel()
        return await self._repository.get_run_status(run_id)

    def _display_events(self, events: list[RunEventResult], after_id: int) -> int:
        for event in events:
            after_id = max(after_id, event.id)
            if event.kind in VISIBLE_EVENTS:
                self._output(f"  · {event.message}")
        return after_id

    def _display_result(self, status: RunStatus) -> None:
        self._output("")
        if status.status == "failed":
            self._output(f"本轮执行失败，但会话仍可继续：{status.error or '未知错误'}")
            self._output("可输入 /retry，或调整请求后继续。")
            return
        if status.status == "cancelled":
            self._output("本轮已取消，会话仍可继续。")
            return
        if status.quality_status in {"needs_revision", "insufficient_evidence"}:
            self._output(f"【质量提示】{status.quality_warning or '结果需要进一步修正。'}")
        if status.response_text:
            self._output("Agent:\n")
            self._output(status.response_text.rstrip())
        if status.report_path:
            self._output(f"\n报告文件：{status.report_path}")
        if status.audit_path:
            self._output(f"审计文件：{status.audit_path}")

    def _display_audit(self, result: OnDemandAuditResult) -> None:
        self._output(f"\n报告 v{result.report_version} 按需审计：")
        if result.research_required:
            self._output("该问题超出已保存证据审计范围，需要显式发起 research。")
        labels = {
            "directly_supported": "直接支持",
            "partially_supported": "部分支持",
            "jointly_supported": "多来源联合支持",
            "inferred": "综合推断",
            "unsupported": "缺少支撑",
        }
        for claim in result.claims:
            self._output(f"\n- 论断：{claim.claim}")
            self._output(
                f"  结论：{labels[claim.support_status]}；{claim.explanation}"
            )
            for evidence in claim.evidence:
                self._output(f"  证据：{evidence.title} — {evidence.url}")
                excerpt = " ".join(evidence.excerpt.split())[:260]
                self._output(f"        {excerpt}")
        for warning in result.warnings:
            self._output(f"提示：{warning}")
