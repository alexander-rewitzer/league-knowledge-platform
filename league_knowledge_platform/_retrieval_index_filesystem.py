"""Only index maintenance ownership and atomic explicit-rebuild replacement."""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import stat

from .retrieval_index_models import RetrievalIndexError, require


def check_path(path):
    path = Path(path).absolute()
    for part in path.parts[1:]:
        stem=part.split(".")[0].upper()
        require(not part.endswith(("."," ")) and stem not in {"CON","PRN","AUX","NUL","CONIN$","CONOUT$"}
                and not (len(stem)==4 and stem[:3] in ("COM","LPT") and stem[3].isdigit()), "INDEX_PATH")
    for part in (path, *path.parents):
        try: info = part.lstat()
        except FileNotFoundError: continue
        require(not stat.S_ISLNK(info.st_mode)
                and not getattr(info, "st_file_attributes", 0) & 0x400, "INDEX_LINK_PATH")
    return path


@contextmanager
def maintenance_guard(path):
    check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = check_path(path.with_name(path.name + ".maintenance.lock"))
    with lock.open("a+b") as handle:
        acquired = False
        try:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                elif os.name == "posix":
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else: raise RetrievalIndexError("UNSUPPORTED_FILESYSTEM")
                acquired = True
            except OSError as e:
                if e.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise RetrievalIndexError("INDEX_BUSY") from None
                raise
            yield
        finally:
            if acquired:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            # Retain one stable lock inode; queries never touch this file.


def replace_database(temporary, final):
    check_path(temporary)
    check_path(final)
    require(temporary.parent == final.parent, "INDEX_PATH")
    with temporary.open("r+b") as handle: os.fsync(handle.fileno())
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        if not move(str(temporary), str(final), 0x1 | 0x8): raise ctypes.WinError(ctypes.get_last_error())
    elif os.name == "posix":
        os.replace(temporary, final)
        fd = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    else: raise RetrievalIndexError("UNSUPPORTED_FILESYSTEM")
