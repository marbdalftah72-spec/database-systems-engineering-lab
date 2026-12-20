"""Inode filesystem simulation: dirs, hard/soft links, bitmap allocation,
write-ahead journaling with crash recovery, and fsck. Pure stdlib.

Model
-----
* Fixed-size blocks on a simulated disk (``bytearray`` per block).
* A block-allocation bitmap (1 = in use). Block 0 is reserved (superblock).
* Inodes hold metadata + direct block pointers (+ one single-indirect block
  pointer, itself allocated from the bitmap, for large files).
* Directories are inodes whose ``entries`` map name -> inode number, always
  containing ``.`` and ``..``.
* Hard links are extra directory entries for the same inode (link_count).
  Symlinks are inodes storing a target path; resolution follows them with
  loop detection (ELOOP after MAX_SYMLINKS).
* Journaling: every mutating operation runs inside a transaction. The
  journal records redo entries (full snapshots of affected inodes/blocks/
  bitmap) and a commit record. ``crash()`` discards in-memory state back to
  the last checkpoint; ``recover()`` replays committed transactions and
  discards uncommitted ones. ``checkpoint()`` folds the journal into the
  durable image.
* fsck cross-checks bitmap vs. inode block pointers, link counts vs.
  directory references, dangling entries, orphan inodes, and blocks owned
  by two inodes; optionally repairs.
"""
from __future__ import annotations

import copy
import errno
from dataclasses import dataclass, field

MAX_SYMLINKS = 40
DIRECT_BLOCKS = 12


class FSError(OSError):
    def __init__(self, err: int, msg: str = ""):
        super().__init__(err, msg or errno.errorcode.get(err, "error"))
        self.errno = err


@dataclass
class Inode:
    ino: int
    kind: str                      # 'file' | 'dir' | 'symlink'
    size: int = 0
    blocks: list[int] = field(default_factory=list)   # data blocks
    indirect: int | None = None    # single-indirect pointer block
    link_count: int = 1
    mode: int = 0o644
    owner: str = "root"
    mtime: int = 0                 # logical clock ticks
    entries: dict[str, int] = field(default_factory=dict)  # dirs only
    target: str = ""               # symlinks only

    def all_blocks(self) -> list[int]:
        out = list(self.blocks)
        if self.indirect is not None:
            out.append(self.indirect)
        return out


@dataclass
class Stat:
    ino: int
    kind: str
    size: int
    link_count: int
    mode: int
    owner: str
    mtime: int
    blocks: int


@dataclass
class FsckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        lines = [f"fsck: {'clean' if self.ok else f'{len(self.errors)} error(s)'}"]
        lines += [f"  ERROR {e}" for e in self.errors]
        lines += [f"  WARN  {w}" for w in self.warnings]
        lines += [f"  FIXED {r}" for r in self.repaired]
        return "\n".join(lines)


class FileSystem:
    def __init__(self, total_blocks: int = 1024, block_size: int = 64):
        if total_blocks < 16:
            raise ValueError("need at least 16 blocks")
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._clock = 0
        self._next_ino = 1
        self._next_txn = 1
        self.inodes: dict[int, Inode] = {}
        self.bitmap = bytearray(total_blocks)     # 1 = allocated
        self.disk: list[bytearray] = [bytearray(block_size) for _ in range(total_blocks)]
        self.bitmap[0] = 1                        # superblock
        root = self._new_inode("dir", mode=0o755)
        root.entries = {".": root.ino, "..": root.ino}
        root.link_count = 2
        self.root_ino = root.ino
        # Journal: list of dicts {txn, op, redo, committed}
        self.journal: list[dict] = []
        self._active_txn: int | None = None
        self._txn_redo: list = []
        # Durable image = state at last checkpoint (for crash simulation).
        self._durable = self._snapshot()
        self.journal_enabled = True

    # -- internals ---------------------------------------------------------
    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _new_inode(self, kind: str, mode: int = 0o644) -> Inode:
        ino = self._next_ino
        self._next_ino += 1
        node = Inode(ino=ino, kind=kind, mode=mode, mtime=self._tick())
        self.inodes[ino] = node
        return node

    def _snapshot(self):
        return (copy.deepcopy(self.inodes), bytearray(self.bitmap),
                [bytearray(b) for b in self.disk], self._next_ino, self._clock)

    def _restore(self, snap) -> None:
        inodes, bitmap, disk, next_ino, clock = snap
        self.inodes = copy.deepcopy(inodes)
        self.bitmap = bytearray(bitmap)
        self.disk = [bytearray(b) for b in disk]
        self._next_ino, self._clock = next_ino, clock

    # bitmap allocation (first-fit)
    def alloc_block(self) -> int:
        for i in range(self.total_blocks):
            if not self.bitmap[i]:
                self.bitmap[i] = 1
                self.disk[i] = bytearray(self.block_size)
                return i
        raise FSError(errno.ENOSPC, "no space left on device")

    def free_block(self, blk: int) -> None:
        if blk == 0:
            raise FSError(errno.EINVAL, "cannot free superblock")
        self.bitmap[blk] = 0
        self.disk[blk] = bytearray(self.block_size)

    @property
    def free_blocks(self) -> int:
        return self.bitmap.count(0)

    @property
    def used_blocks(self) -> int:
        return self.bitmap.count(1)

    def df(self) -> dict:
        return {"total_blocks": self.total_blocks, "used": self.used_blocks,
                "free": self.free_blocks, "block_size": self.block_size,
                "capacity_bytes": self.total_blocks * self.block_size,
                "free_bytes": self.free_blocks * self.block_size,
                "inodes": len(self.inodes)}

    # -- journaling --------------------------------------------------------
    def begin(self) -> int:
        if self._active_txn is not None:
            raise FSError(errno.EINVAL, "transaction already active")
        self._active_txn = self._next_txn
        self._next_txn += 1
        # Redo image: full pre-state is kept for rollback; the journal entry
        # stores the post-state snapshot at commit (redo logging).
        self._txn_undo = self._snapshot()
        return self._active_txn

    def commit(self) -> None:
        if self._active_txn is None:
            raise FSError(errno.EINVAL, "no active transaction")
        if self.journal_enabled:
            self.journal.append({"txn": self._active_txn, "committed": True,
                                 "redo": self._snapshot()})
        self._active_txn = None

    def abort(self) -> None:
        if self._active_txn is None:
            raise FSError(errno.EINVAL, "no active transaction")
        self._restore(self._txn_undo)
        if self.journal_enabled:
            self.journal.append({"txn": self._active_txn, "committed": False,
                                 "redo": None})
        self._active_txn = None

    def _transact(self, fn):
        """Run fn() atomically: implicit txn if none active; rollback on error."""
        if self._active_txn is not None:
            return fn()
        self.begin()
        try:
            result = fn()
        except Exception:
            self.abort()
            raise
        self.commit()
        return result

    def checkpoint(self) -> int:
        """Fold journal into durable image; returns entries checkpointed."""
        n = len(self.journal)
        self._durable = self._snapshot()
        self.journal.clear()
        return n

    def crash(self) -> None:
        """Simulate power loss: volatile state reverts to durable image,
        but the journal (on disk) survives for recovery."""
        journal = self.journal
        self._restore(self._durable)
        self.journal = journal
        self._active_txn = None

    def recover(self) -> dict:
        """Replay committed journal transactions in order; discard the rest."""
        replayed = discarded = 0
        for entry in self.journal:
            if entry["committed"] and entry["redo"] is not None:
                self._restore(entry["redo"])
                replayed += 1
            else:
                discarded += 1
        self.journal.clear()
        self._durable = self._snapshot()
        return {"replayed": replayed, "discarded": discarded}

    def crash_and_recover(self) -> dict:
        self.crash()
        return self.recover()

    # -- path resolution ---------------------------------------------------
    @staticmethod
    def _split(path: str) -> list[str]:
        return [p for p in path.split("/") if p not in ("",)]

    def resolve(self, path: str, follow_final: bool = True) -> Inode:
        """Resolve a path to an inode, following symlinks (loop-checked)."""
        if not path:
            raise FSError(errno.ENOENT, "empty path")
        parts = self._split(path)
        cur = self.inodes[self.root_ino]
        hops = 0
        i = 0
        while i < len(parts):
            part = parts[i]
            if cur.kind != "dir":
                raise FSError(errno.ENOTDIR, f"not a directory: {part}")
            if part not in cur.entries:
                raise FSError(errno.ENOENT, f"no such file: {path}")
            node = self.inodes.get(cur.entries[part])
            if node is None:
                raise FSError(errno.ENOENT, f"dangling entry: {part}")
            last = i == len(parts) - 1
            if node.kind == "symlink" and (follow_final or not last):
                hops += 1
                if hops > MAX_SYMLINKS:
                    raise FSError(errno.ELOOP, "too many levels of symbolic links")
                target_parts = self._split(node.target)
                if node.target.startswith("/"):
                    cur = self.inodes[self.root_ino]
                # else: relative to containing directory (cur stays)
                parts = target_parts + parts[i + 1:]
                i = 0
                if not parts:
                    return cur
                continue
            cur = node
            i += 1
        return cur

    def _parent_and_name(self, path: str) -> tuple[Inode, str]:
        parts = self._split(path)
        if not parts:
            raise FSError(errno.EINVAL, "root has no parent entry")
        name = parts[-1]
        if name in (".", ".."):
            raise FSError(errno.EINVAL, f"invalid name {name!r}")
        parent_path = "/" + "/".join(parts[:-1])
        parent = self.resolve(parent_path)
        if parent.kind != "dir":
            raise FSError(errno.ENOTDIR, "parent is not a directory")
        return parent, name

    # -- operations --------------------------------------------------------
    def mkdir(self, path: str, mode: int = 0o755) -> int:
        def op():
            parent, name = self._parent_and_name(path)
            if name in parent.entries:
                raise FSError(errno.EEXIST, path)
            node = self._new_inode("dir", mode)
            node.entries = {".": node.ino, "..": parent.ino}
            node.link_count = 2
            parent.entries[name] = node.ino
            parent.link_count += 1          # child's ..
            parent.mtime = self._tick()
            return node.ino
        return self._transact(op)

    def makedirs(self, path: str) -> None:
        parts = self._split(path)
        cur = ""
        for p in parts:
            cur += "/" + p
            try:
                self.mkdir(cur)
            except FSError as e:
                if e.errno != errno.EEXIST:
                    raise

    def create(self, path: str, data: bytes = b"", mode: int = 0o644) -> int:
        def op():
            parent, name = self._parent_and_name(path)
            if name in parent.entries:
                raise FSError(errno.EEXIST, path)
            node = self._new_inode("file", mode)
            parent.entries[name] = node.ino
            parent.mtime = self._tick()
            if data:
                self._write_inode(node, data, offset=0)
            return node.ino
        return self._transact(op)

    def _ensure_blocks(self, node: Inode, nbytes: int) -> None:
        need = (nbytes + self.block_size - 1) // self.block_size
        while len(node.blocks) < need:
            node.blocks.append(self.alloc_block())
        if len(node.blocks) > DIRECT_BLOCKS and node.indirect is None:
            node.indirect = self.alloc_block()
        while len(node.blocks) > need:      # shrink
            self.free_block(node.blocks.pop())
        if len(node.blocks) <= DIRECT_BLOCKS and node.indirect is not None:
            self.free_block(node.indirect)
            node.indirect = None

    def _write_inode(self, node: Inode, data: bytes, offset: int) -> int:
        end = offset + len(data)
        self._ensure_blocks(node, max(end, node.size))
        pos = offset
        while pos < end:
            blk = node.blocks[pos // self.block_size]
            off = pos % self.block_size
            chunk = min(self.block_size - off, end - pos)
            self.disk[blk][off:off + chunk] = data[pos - offset:pos - offset + chunk]
            pos += chunk
        node.size = max(node.size, end)
        node.mtime = self._tick()
        return len(data)

    def write(self, path: str, data: bytes, offset: int = 0) -> int:
        def op():
            node = self.resolve(path)
            if node.kind != "file":
                raise FSError(errno.EISDIR if node.kind == "dir" else errno.EINVAL, path)
            return self._write_inode(node, data, offset)
        return self._transact(op)

    def append(self, path: str, data: bytes) -> int:
        node = self.resolve(path)
        return self.write(path, data, offset=node.size)

    def read(self, path: str, offset: int = 0, length: int | None = None) -> bytes:
        node = self.resolve(path)
        if node.kind != "file":
            raise FSError(errno.EISDIR if node.kind == "dir" else errno.EINVAL, path)
        if offset < 0:
            raise FSError(errno.EINVAL, "negative offset")
        end = node.size if length is None else min(node.size, offset + length)
        out = bytearray()
        pos = offset
        while pos < end:
            blk = node.blocks[pos // self.block_size]
            off = pos % self.block_size
            chunk = min(self.block_size - off, end - pos)
            out += self.disk[blk][off:off + chunk]
            pos += chunk
        return bytes(out)

    def truncate(self, path: str, size: int = 0) -> None:
        def op():
            node = self.resolve(path)
            if node.kind != "file":
                raise FSError(errno.EINVAL, path)
            self._ensure_blocks(node, size)
            node.size = size
            node.mtime = self._tick()
        self._transact(op)

    def link(self, src: str, dst: str) -> int:
        """Hard link: new directory entry for the same inode."""
        def op():
            node = self.resolve(src, follow_final=False)
            if node.kind == "dir":
                raise FSError(errno.EPERM, "hard link to directory not allowed")
            parent, name = self._parent_and_name(dst)
            if name in parent.entries:
                raise FSError(errno.EEXIST, dst)
            parent.entries[name] = node.ino
            node.link_count += 1
            parent.mtime = self._tick()
            return node.ino
        return self._transact(op)

    def symlink(self, target: str, path: str) -> int:
        def op():
            parent, name = self._parent_and_name(path)
            if name in parent.entries:
                raise FSError(errno.EEXIST, path)
            node = self._new_inode("symlink", mode=0o777)
            node.target = target
            node.size = len(target)
            parent.entries[name] = node.ino
            parent.mtime = self._tick()
            return node.ino
        return self._transact(op)

    def readlink(self, path: str) -> str:
        node = self.resolve(path, follow_final=False)
        if node.kind != "symlink":
            raise FSError(errno.EINVAL, "not a symlink")
        return node.target

    def _release_inode(self, node: Inode) -> None:
        for blk in node.all_blocks():
            if self.bitmap[blk]:
                self.free_block(blk)
        del self.inodes[node.ino]

    def unlink(self, path: str) -> None:
        def op():
            parent, name = self._parent_and_name(path)
            if name not in parent.entries:
                raise FSError(errno.ENOENT, path)
            node = self.inodes[parent.entries[name]]
            if node.kind == "dir":
                raise FSError(errno.EISDIR, path)
            del parent.entries[name]
            parent.mtime = self._tick()
            node.link_count -= 1
            if node.link_count <= 0:
                self._release_inode(node)
        self._transact(op)

    def rmdir(self, path: str) -> None:
        def op():
            node = self.resolve(path, follow_final=False)
            if node.kind != "dir":
                raise FSError(errno.ENOTDIR, path)
            if node.ino == self.root_ino:
                raise FSError(errno.EBUSY, "cannot remove root")
            if set(node.entries) - {".", ".."}:
                raise FSError(errno.ENOTEMPTY, path)
            parent, name = self._parent_and_name(path)
            del parent.entries[name]
            parent.link_count -= 1
            parent.mtime = self._tick()
            self._release_inode(node)
        self._transact(op)

    def rename(self, src: str, dst: str) -> None:
        def op():
            sparent, sname = self._parent_and_name(src)
            if sname not in sparent.entries:
                raise FSError(errno.ENOENT, src)
            node = self.inodes[sparent.entries[sname]]
            dparent, dname = self._parent_and_name(dst)
            if node.kind == "dir":
                # cannot move a directory into its own subtree
                p = dparent
                while True:
                    if p.ino == node.ino:
                        raise FSError(errno.EINVAL, "cannot move dir into itself")
                    if p.ino == self.root_ino:
                        break
                    p = self.inodes[p.entries[".."]]
            if dname in dparent.entries:
                victim = self.inodes[dparent.entries[dname]]
                if victim.kind == "dir" and node.kind != "dir":
                    raise FSError(errno.EISDIR, dst)
                if victim.kind != "dir" and node.kind == "dir":
                    raise FSError(errno.ENOTDIR, dst)
                if victim.kind == "dir" and set(victim.entries) - {".", ".."}:
                    raise FSError(errno.ENOTEMPTY, dst)
                del dparent.entries[dname]
                if victim.kind == "dir":
                    dparent.link_count -= 1
                    self._release_inode(victim)
                else:
                    victim.link_count -= 1
                    if victim.link_count <= 0:
                        self._release_inode(victim)
            del sparent.entries[sname]
            dparent.entries[dname] = node.ino
            if node.kind == "dir" and sparent.ino != dparent.ino:
                node.entries[".."] = dparent.ino
                sparent.link_count -= 1
                dparent.link_count += 1
            sparent.mtime = dparent.mtime = self._tick()
        self._transact(op)

    def stat(self, path: str, follow: bool = True) -> Stat:
        node = self.resolve(path, follow_final=follow)
        return Stat(node.ino, node.kind, node.size, node.link_count,
                    node.mode, node.owner, node.mtime, len(node.all_blocks()))

    def lstat(self, path: str) -> Stat:
        return self.stat(path, follow=False)

    def exists(self, path: str, follow: bool = True) -> bool:
        try:
            self.resolve(path, follow_final=follow)
            return True
        except FSError:
            return False

    def listdir(self, path: str = "/") -> list[str]:
        node = self.resolve(path)
        if node.kind != "dir":
            raise FSError(errno.ENOTDIR, path)
        return sorted(n for n in node.entries if n not in (".", ".."))

    def walk(self, path: str = "/"):
        """Yield (dirpath, dirnames, filenames) top-down, like os.walk."""
        node = self.resolve(path)
        if node.kind != "dir":
            raise FSError(errno.ENOTDIR, path)
        dirs, files = [], []
        for name in self.listdir(path):
            child = self.inodes[node.entries[name]]
            (dirs if child.kind == "dir" else files).append(name)
        yield path, dirs, files
        for d in dirs:
            yield from self.walk(path.rstrip("/") + "/" + d)

    def chmod(self, path: str, mode: int) -> None:
        def op():
            self.resolve(path).mode = mode
        self._transact(op)

    def tree(self, path: str = "/") -> str:
        lines = [path]
        def rec(p: str, prefix: str):
            names = self.listdir(p)
            for idx, name in enumerate(names):
                last = idx == len(names) - 1
                child_path = p.rstrip("/") + "/" + name
                st = self.lstat(child_path)
                suffix = "/" if st.kind == "dir" else (
                    f" -> {self.readlink(child_path)}" if st.kind == "symlink" else "")
                lines.append(f"{prefix}{'└── ' if last else '├── '}{name}{suffix}")
                if st.kind == "dir":
                    rec(child_path, prefix + ("    " if last else "│   "))
        rec(path, "")
        return "\n".join(lines)

    # -- fsck --------------------------------------------------------------
    def fsck(self, repair: bool = False) -> FsckReport:
        rep = FsckReport()
        # 1. Directory references -> expected link counts / reachability.
        refs: dict[int, int] = {}
        for node in list(self.inodes.values()):
            if node.kind != "dir":
                continue
            for name, ino in list(node.entries.items()):
                if ino not in self.inodes:
                    rep.errors.append(f"dangling entry {name!r} in dir {node.ino} -> missing inode {ino}")
                    if repair:
                        del node.entries[name]
                        rep.repaired.append(f"removed dangling entry {name!r} from dir {node.ino}")
                    continue
                refs[ino] = refs.get(ino, 0) + 1
            if node.entries.get(".") != node.ino:
                rep.errors.append(f"dir {node.ino}: '.' does not point to itself")
                if repair:
                    node.entries["."] = node.ino
                    rep.repaired.append(f"fixed '.' in dir {node.ino}")
            if ".." not in node.entries:
                rep.errors.append(f"dir {node.ino}: missing '..'")
                if repair:
                    node.entries[".."] = self.root_ino
                    rep.repaired.append(f"restored '..' in dir {node.ino}")
        # 2. Orphans + link counts.
        for node in list(self.inodes.values()):
            expected = refs.get(node.ino, 0)
            if expected == 0 and node.ino != self.root_ino:
                rep.errors.append(f"orphan inode {node.ino} ({node.kind}) unreachable")
                if repair:
                    self._release_inode(node)
                    rep.repaired.append(f"freed orphan inode {node.ino}")
                continue
            if node.link_count != expected:
                rep.errors.append(
                    f"inode {node.ino}: link_count {node.link_count} != references {expected}")
                if repair:
                    node.link_count = expected
                    rep.repaired.append(f"fixed link_count of inode {node.ino} to {expected}")
        # 3. Block ownership vs bitmap.
        owner: dict[int, int] = {}
        for node in self.inodes.values():
            for blk in node.all_blocks():
                if not (0 < blk < self.total_blocks):
                    rep.errors.append(f"inode {node.ino}: block {blk} out of range")
                    continue
                if blk in owner:
                    rep.errors.append(
                        f"block {blk} owned by both inode {owner[blk]} and {node.ino}")
                owner[blk] = node.ino
                if not self.bitmap[blk]:
                    rep.errors.append(f"inode {node.ino}: block {blk} marked free in bitmap")
                    if repair:
                        self.bitmap[blk] = 1
                        rep.repaired.append(f"marked block {blk} allocated")
        for blk in range(1, self.total_blocks):
            if self.bitmap[blk] and blk not in owner:
                rep.errors.append(f"block {blk} allocated in bitmap but owned by no inode (leak)")
                if repair:
                    self.bitmap[blk] = 0
                    rep.repaired.append(f"freed leaked block {blk}")
        if not self.bitmap[0]:
            rep.errors.append("superblock block 0 marked free")
            if repair:
                self.bitmap[0] = 1
                rep.repaired.append("marked superblock allocated")
        # 4. File size vs blocks.
        for node in self.inodes.values():
            if node.kind == "file":
                need = (node.size + self.block_size - 1) // self.block_size
                if len(node.blocks) < need:
                    rep.errors.append(
                        f"file inode {node.ino}: size {node.size} needs {need} blocks, has {len(node.blocks)}")
        if repair and rep.repaired:
            # Repairs are themselves journaled as one transaction.
            self.journal.append({"txn": self._next_txn, "committed": True,
                                 "redo": self._snapshot()})
            self._next_txn += 1
        return rep
