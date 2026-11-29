"""Ограниченный исполнитель. Состоянием очереди владеет один event loop."""

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

from school_lab.errors import AnalysisFailure
from school_lab.jobs import AnalysisJob, JobStatus, Limits, now
from school_lab.models import AnalysisReport

Work = Callable[[], Awaitable[AnalysisReport]]
Save = Callable[[AnalysisJob, AnalysisReport | None], None]


@dataclass(slots=True)
class Entry:
    job: AnalysisJob
    work: Work


class JobExecutor:
    """Выполняет задания независимо и освобождает место после остановки адаптера."""

    def __init__(self, limits: Limits, save: Save) -> None:
        self.limits = limits
        self.save = save
        self._waiting: OrderedDict[str, Entry] = OrderedDict()
        self._active: dict[str, asyncio.Task[AnalysisReport]] = {}
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False

    def check_capacity(self) -> None:
        if self._closed:
            raise AnalysisFailure("closed", "Исполнитель остановлен")
        if (
            len(self._active) >= self.limits.concurrency_limit
            and len(self._waiting) >= self.limits.queue_limit
        ):
            raise AnalysisFailure("queue_full", "Очередь заполнена")

    def submit(self, job: AnalysisJob, work: Work) -> None:
        self.check_capacity()
        if job.job_id in self._active or job.job_id in self._waiting:
            raise AnalysisFailure("conflict", "Задание уже поставлено")
        self.save(job, None)
        self._idle.clear()
        self._waiting[job.job_id] = Entry(job, work)
        self._dispatch()

    def _dispatch(self) -> None:
        while self._waiting and len(self._active) < self.limits.concurrency_limit:
            key, entry = self._waiting.popitem(last=False)
            task = asyncio.create_task(self._run(entry))
            self._active[key] = task
            task.add_done_callback(partial(self._finish, entry))

    async def _run(self, entry: Entry) -> AnalysisReport:
        entry.job = entry.job.model_copy(update={"status": "running", "started_at": now()})
        self.save(entry.job, None)
        async with asyncio.timeout(self.limits.timeout_seconds):
            return await entry.work()

    def _terminal(
        self, job: AnalysisJob, status: JobStatus, error: str | None, report: AnalysisReport | None = None
    ) -> None:
        self.save(
            job.model_copy(update={"status": status, "finished_at": now(), "error_code": error}), report
        )

    def _finish(self, entry: Entry, task: asyncio.Task[AnalysisReport]) -> None:
        del self._active[entry.job.job_id]
        try:
            report = task.result()
        except asyncio.CancelledError:
            self._terminal(entry.job, "cancelled", "cancelled")
        except TimeoutError:
            self._terminal(entry.job, "timed_out", "timeout")
        except ConnectionError:
            self._terminal(entry.job, "failed", "adapter_unavailable")
        except AnalysisFailure as exc:
            self._terminal(entry.job, "timed_out" if exc.code == "timeout" else "failed", exc.code)
        except Exception:
            self._terminal(entry.job, "failed", "adapter_error")
        else:
            try:
                self._terminal(entry.job, "succeeded", None, report)
            except Exception:
                self._terminal(entry.job, "failed", "storage_error")
        finally:
            self._dispatch()
            if not self._active:
                self._idle.set()

    def cancel(self, job_id: str) -> None:
        waiting = self._waiting.pop(job_id, None)
        if waiting is not None:
            self._terminal(waiting.job, "cancelled", "cancelled")
        elif (task := self._active.get(job_id)) is not None and not task.cancelling():
            task.cancel()

    async def join(self) -> None:
        await self._idle.wait()

    async def cancel_and_wait(self, job_id: str) -> None:
        self.cancel(job_id)
        if (task := self._active.get(job_id)) is not None:
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))

    async def close(self) -> None:
        self._closed = True
        for job_id in [*self._waiting, *self._active]:
            self.cancel(job_id)
        await self.join()
