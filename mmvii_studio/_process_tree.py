"""Private process ownership: POSIX sessions and Windows kill-on-close jobs.

Windows children start suspended, so they cannot spawn outside the job before
assignment. Only the new process's initial thread is resumed (documented Win32
Tool Help/ResumeThread APIs). No shell or external process-killing command.
Hosts that run this process inside a silent-breakaway job (store-packaged
Python, CI agents) let every descendant escape ours, so the job continuously
adopts live descendants back through Win32 parent links, and close() waits
for the whole tree - not just the root - to release its inherited handles.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time


class ProcessTree:
    def __init__(self):
        self.job = _WindowsJob() if os.name == "nt" else None
        self._root_pid = 0
        self._next_watch = 0.0
        self._watch_gap = 0.01

    def start(self, cmd, **kwargs):
        try:
            if self.job:
                proc = subprocess.Popen(cmd, creationflags=0x4, **kwargs)  # CREATE_SUSPENDED
                try:
                    self.job.assign_and_resume(proc.pid)
                except BaseException:
                    proc.kill()
                    proc.wait()
                    raise
            else:
                proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
            self._root_pid = proc.pid
            return proc
        except BaseException:
            if self.job:
                self.job.close()
            raise

    def watch(self):
        """Adopt live descendants back into the job while their ancestry links them.

        Silent-breakaway hosts spawn every descendant outside our job. Adoption
        is kernel-tracked, immune to pid reuse, and works through launcher hops.
        Poll frequently at first: short jobs build their whole process tree in
        the first ~100 ms, and once an intermediate exits, a late spawn is no
        longer linkable to the root.
        """
        if self.job is None or not self._root_pid:
            return
        now = time.monotonic()
        if now < self._next_watch:
            return
        self._next_watch = now + self._watch_gap
        self._watch_gap = min(0.5, self._watch_gap * 1.4)
        self.job.adopt_descendants(self._root_pid)

    def close(self, proc):
        """Reap the parent and kill remaining descendants, even if parent exited first."""
        if self.job:
            # Kill-on-close only reaches processes inside the job. Adopt any
            # late or escaped descendants, then wait for the tree so callers
            # may delete log files that dying children still hold open.
            self.job.close_tree(proc.pid)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            # Do not skip this when the parent exited: a child may ignore SIGTERM.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait(timeout=5)


class _WindowsJob:
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w

        class BasicLimits(c.Structure):
            _fields_ = [("per_process", c.c_int64), ("per_job", c.c_int64),
                        ("flags", w.DWORD), ("min_ws", c.c_size_t), ("max_ws", c.c_size_t),
                        ("active", w.DWORD), ("affinity", c.c_size_t),
                        ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class IO(c.Structure):
            _fields_ = [(n, c.c_uint64) for n in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class ExtendedLimits(c.Structure):
            _fields_ = [("basic", BasicLimits), ("io", IO), ("process_memory", c.c_size_t),
                        ("job_memory", c.c_size_t), ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]

        class ThreadEntry(c.Structure):
            _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("tid", w.DWORD),
                        ("pid", w.DWORD), ("base_priority", w.LONG),
                        ("delta_priority", w.LONG), ("flags", w.DWORD)]

        class ProcessEntry(c.Structure):
            _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD),
                        ("heap_base", c.c_size_t), ("module_id", w.DWORD),
                        ("threads", w.DWORD), ("parent_pid", w.DWORD),
                        ("base_priority", w.LONG), ("flags", w.DWORD),
                        ("name", w.WCHAR * 260)]

        self.c, self.w, self.ThreadEntry = c, w, ThreadEntry
        self.ProcessEntry = ProcessEntry
        self.k = c.WinDLL("kernel32", use_last_error=True)
        prototypes = {
            "CreateJobObjectW": ([w.LPVOID, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD], w.BOOL),
            "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
            "OpenProcess": ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            "CreateToolhelp32Snapshot": ([w.DWORD, w.DWORD], w.HANDLE),
            "Thread32First": ([w.HANDLE, c.POINTER(ThreadEntry)], w.BOOL),
            "Thread32Next": ([w.HANDLE, c.POINTER(ThreadEntry)], w.BOOL),
            "Process32FirstW": ([w.HANDLE, c.POINTER(ProcessEntry)], w.BOOL),
            "Process32NextW": ([w.HANDLE, c.POINTER(ProcessEntry)], w.BOOL),
            "OpenThread": ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            "ResumeThread": ([w.HANDLE], w.DWORD),
            "WaitForSingleObject": ([w.HANDLE, w.DWORD], w.DWORD),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, restype) in prototypes.items():
            fn = getattr(self.k, name)
            fn.argtypes, fn.restype = args, restype
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        self._handles = []
        self._adopted_pids: set[int] = set()
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            self.close()
            raise error

    def assign_and_resume(self, pid):
        c, k = self.c, self.k
        process = k.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
        if not process:
            raise c.WinError(c.get_last_error())
        try:
            if not k.AssignProcessToJobObject(self.handle, process):
                raise c.WinError(c.get_last_error())
        finally:
            k.CloseHandle(process)
        snapshot = k.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
        if snapshot == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        try:
            entry = self.ThreadEntry()
            entry.size = c.sizeof(entry)
            more = k.Thread32First(snapshot, c.byref(entry))
            while more:
                if entry.pid == pid:
                    thread = k.OpenThread(0x2, False, entry.tid)  # THREAD_SUSPEND_RESUME
                    if not thread:
                        raise c.WinError(c.get_last_error())
                    try:
                        if k.ResumeThread(thread) == 0xFFFFFFFF:
                            raise c.WinError(c.get_last_error())
                        return
                    finally:
                        k.CloseHandle(thread)
                more = k.Thread32Next(snapshot, c.byref(entry))
            raise OSError("Cannot find suspended MMVII initial thread")
        finally:
            k.CloseHandle(snapshot)

    def adopt_descendants(self, root_pid) -> int:
        """Pull live descendants of `root_pid` into the job; returns how many.

        Traverses Win32 parent links from the process we launched, including
        launcher hops, so descendants land in the job even when the host lets
        children silently break away. Because open handles in ``_handles`` pin
        adopted PIDs against kernel reuse until ``close_tree()``, seeding the
        walk with ``_adopted_pids`` also links late grandchildren whose parent
        exited between polls while skipping redundant re-assignments. Processes
        that cannot be opened are skipped, never guessed from the image name.
        """
        if not self.handle:
            return 0
        k = self.k
        snapshot = k.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if snapshot == self.c.c_void_p(-1).value:
            return 0
        entry = self.ProcessEntry()
        entry.size = self.c.sizeof(entry)
        parents: dict[int, int] = {}
        more = k.Process32FirstW(snapshot, self.c.byref(entry))
        while more:
            parents[entry.pid] = entry.parent_pid
            more = k.Process32NextW(snapshot, self.c.byref(entry))
        k.CloseHandle(snapshot)
        todo = [int(root_pid), *self._adopted_pids]
        seen = set(todo)
        adopted = 0
        while todo:
            parent = todo.pop()
            for pid, ppid in parents.items():
                if ppid != parent or pid in seen:
                    continue
                seen.add(pid)
                todo.append(pid)
                if pid in self._adopted_pids:
                    continue
                process = k.OpenProcess(0x0100 | 0x0001 | 0x00100000, False, pid)  # SET_QUOTA | TERMINATE | SYNCHRONIZE
                if not process:
                    continue  # already gone, or not ours to touch
                if k.AssignProcessToJobObject(self.handle, process):
                    adopted += 1
                    self._adopted_pids.add(pid)
                    self._handles.append(process)
                else:
                    k.CloseHandle(process)
        return adopted

    def close_tree(self, root_pid, *, wait_s: float = 3.0):
        """Adopt late descendants, close the job (kills the whole tree), then wait.

        Waiting matters on Windows: kill-on-close only initiates termination,
        and a caller must not delete a log file while a dying descendant still
        holds an inherited handle to it.
        """
        self.adopt_descendants(root_pid)
        self.close()
        deadline = time.monotonic() + wait_s
        for process in self._handles:
            left = max(0.0, deadline - time.monotonic())
            self.k.WaitForSingleObject(process, int(left * 1000))
        for process in self._handles:
            self.k.CloseHandle(process)
        self._handles = []
        self._adopted_pids.clear()

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle = None
