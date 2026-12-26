"""Shared bounded reads, atomic private writes and public-safe errors for review adapters."""

import errno
import os
import stat
from pathlib import Path


def flags(*names):
    """The named os.open flags, without those this system lacks."""
    return sum(getattr(os, name, 0) for name in names)


# Windows has none of the Unix flags, and without O_BINARY it would translate newlines.
OPEN_FLAGS = os.O_RDONLY | flags("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_BINARY")
DIR_FLAGS = os.O_RDONLY | flags("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC")
NOFOLLOW = hasattr(os, "O_NOFOLLOW")
FOLDER_HANDLES = (
    NOFOLLOW and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd
)
WINDOWS = os.name == "nt"
JUNCTION = 0xA0000003  # stat.IO_REPARSE_TAG_MOUNT_POINT, which only Windows defines


class ReviewError(Exception):
    """The folders or files cannot be used; the message is safe to print."""


class Unsupported(ReviewError):
    """This system cannot keep a review folder private."""


class Invalid(Exception):
    """A save that does not fit the current evidence. The message is safe to show."""


class Malformed(Invalid):
    """A save request with unknown, missing or mistyped fields."""


class Conflict(Exception):
    """The page's revision is not the saved one."""


def need_private_folders():
    """Refuse where a folder cannot be opened, checked and written through one handle."""
    if not FOLDER_HANDLES:
        raise Unsupported(
            "Private review folders are not available on this system: they need Unix "
            "folder handles and permissions. Use Linux, macOS or WSL for reviews."
        )


def file_identity(st):
    """Identity and change stamp of a file, the same from stat() and fstat(). A replaced or
    changed file gets another one.

    From Python 3.12 on Windows, stat() gives the creation time as st_ctime and fstat() the time
    of the last change, so there the creation time counts: a rewrite that keeps the size and
    puts the old modification time back goes unseen."""
    changed = st.st_ctime_ns
    if WINDOWS:
        changed = getattr(st, "st_birthtime_ns", changed)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, changed)


def is_link(path):
    """A symbolic link or a Windows junction, which is_symlink() does not report.

    Only a missing path is no link. Any other failure to look is raised, so nothing is written
    through a path that could not be checked."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == JUNCTION


def open_file(path):
    """A read-only descriptor that never comes from a link; OSError ELOOP for one.

    Without O_NOFOLLOW the path is checked first and the opened file must be the one checked,
    so a link put there in between is refused too.
    """
    if NOFOLLOW:
        return os.open(path, OPEN_FLAGS)
    seen = os.lstat(path)
    if stat.S_ISLNK(seen.st_mode):
        raise OSError(errno.ELOOP, "Link refused")
    if not stat.S_ISREG(seen.st_mode):
        raise OSError(errno.EINVAL, "Not a regular file")
    fd = os.open(path, OPEN_FLAGS)
    try:
        if not os.path.samestat(seen, os.fstat(fd)):
            raise OSError(errno.ELOOP, "File replaced while opening")
    except BaseException:
        os.close(fd)
        raise
    return fd


def safe_folder(folder):
    return (
        folder.is_absolute()
        and not folder.is_symlink()
        and folder.is_dir()
        and folder.resolve() == folder
        and folder != Path(folder.anchor)
    )


def read_private(path, limit):
    """Bytes of a regular, non-symlinked file, or None if it does not exist."""
    try:
        fd = open_file(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ReviewError(f"{path.name} must not be a symlink.") from None
        raise ReviewError(f"{path.name} cannot be read.") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise ReviewError(f"{path.name} is not a regular file within the limit.")
        with os.fdopen(os.dup(fd), "rb") as f:
            data = f.read(limit + 1)
    finally:
        os.close(fd)
    if len(data) > limit:
        raise ReviewError(f"{path.name} is not a regular file within the limit.")
    return data


def save_private(review, filename, payload):
    """Temp file in the same folder, fsync, rename, fsync the folder. Mode 600, folder 700.

    The folder is opened once without following a symlink; every step goes through that descriptor.
    """
    need_private_folders()
    dir_fd = os.open(review, DIR_FLAGS)
    try:
        os.fchmod(dir_fd, 0o700)
        write_in(dir_fd, filename, payload)
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def write_in(dir_fd, filename, payload):
    tmp = f".review-{os.urandom(8).hex()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(tmp, flags, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        raise


def checked_dir(path, label):
    path = Path(path)
    if not safe_folder(path):
        raise ReviewError(
            f"The {label} must be an absolute, resolved, non-symlinked folder."
        )
    return path
