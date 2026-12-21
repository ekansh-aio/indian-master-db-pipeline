"""
Local test harness: swaps Azure Data Lake for a folder on disk.

Activated only when LOCAL_ADLS_ROOT is set and this folder is on PYTHONPATH:

    $env:PYTHONPATH = "tests/local"
    $env:LOCAL_ADLS_ROOT = "D:/tmp/fake_adls"      # <root>/<container>/<path>

Every `from azure.storage.filedatalake import DataLakeServiceClient` then gets
FakeDataLakeServiceClient. Subprocesses inherit the env, so they are patched too.
Elasticsearch is not patched here: point ES_URL at tests/local/fake_es_server.py.
"""

import os

_ROOT = os.environ.get("LOCAL_ADLS_ROOT")

if _ROOT:
    import io
    import threading
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
    import azure.storage.filedatalake as _dl

    _ROOT_PATH = Path(_ROOT).resolve()
    _LOCK = threading.Lock()
    _LOG = os.environ.get("LOCAL_ADLS_LOG")  # optional: append every write/delete here

    def _log(op: str, container: str, path: str) -> None:
        if _LOG:
            with _LOCK, open(_LOG, "a", encoding="utf-8") as f:
                f.write(f"{op}\t{container}\t{path}\n")

    def _norm(p) -> str:
        return str(p or "").replace("\\", "/").strip("/")

    class _PathItem:
        def __init__(self, name, is_directory, content_length, last_modified):
            self.name = name
            self.is_directory = is_directory
            self.content_length = content_length
            self.last_modified = last_modified

        def __getitem__(self, k):  # PathProperties also supports dict-style access
            return getattr(self, k)

    class _FileProps(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError:
                raise AttributeError(k)

    class _Downloader:
        def __init__(self, data: bytes):
            self._data = data
            self.size = len(data)

        def readall(self) -> bytes:
            return self._data

        def readinto(self, stream) -> int:
            stream.write(self._data)
            return len(self._data)

        def chunks(self):
            yield self._data

    class FakeFileClient:
        def __init__(self, fs, path):
            self._fs = fs
            self.path_name = _norm(path)
            self._p = fs._dir / self.path_name

        def exists(self, **kw) -> bool:
            return self._p.is_file()

        def upload_data(self, data, length=None, overwrite=False, **kw):
            if isinstance(data, str):
                data = data.encode(kw.get("encoding") or "utf-8")
            elif hasattr(data, "read"):
                data = data.read()
            elif not isinstance(data, (bytes, bytearray)):
                data = b"".join(data)  # iterable of chunks
            if length is not None:
                data = data[:length]
            if self._p.exists() and not overwrite:
                raise ResourceExistsError(f"The specified path already exists: {self.path_name}")
            self._p.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._p.with_name(f".{self._p.name}.{uuid.uuid4().hex}.tmp")
            tmp.write_bytes(bytes(data))
            os.replace(tmp, self._p)
            _log("PUT", self._fs.file_system_name, self.path_name)
            return {"etag": uuid.uuid4().hex, "last_modified": datetime.now(timezone.utc)}

        def download_file(self, offset=None, length=None, **kw):
            if not self._p.is_file():
                raise ResourceNotFoundError(f"The specified path does not exist: {self.path_name}")
            data = self._p.read_bytes()
            if offset is not None:
                data = data[offset: (offset + length) if length else None]
            return _Downloader(data)

        def get_file_properties(self, **kw):
            if not self._p.is_file():
                raise ResourceNotFoundError(f"The specified path does not exist: {self.path_name}")
            st = self._p.stat()
            return _FileProps(
                name=self.path_name, size=st.st_size,
                last_modified=datetime.fromtimestamp(st.st_mtime, timezone.utc),
                content_settings=_FileProps(content_type=None),
            )

        def delete_file(self, **kw):
            if not self._p.is_file():
                raise ResourceNotFoundError(f"The specified path does not exist: {self.path_name}")
            self._p.unlink()
            _log("DEL", self._fs.file_system_name, self.path_name)

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    class FakeDirectoryClient:
        def __init__(self, fs, path):
            self._fs = fs
            self.path_name = _norm(path)
            self._p = fs._dir / self.path_name

        def exists(self, **kw) -> bool:
            return self._p.is_dir()

        def create_directory(self, **kw):
            self._p.mkdir(parents=True, exist_ok=True)
            return {}

        def get_file_client(self, name):
            return FakeFileClient(self._fs, f"{self.path_name}/{_norm(name)}")

        def get_sub_directory_client(self, name):
            return FakeDirectoryClient(self._fs, f"{self.path_name}/{_norm(name)}")

        def close(self):
            pass

    class FakeFileSystemClient:
        def __init__(self, name):
            self.file_system_name = name
            self._dir = _ROOT_PATH / name
            self._dir.mkdir(parents=True, exist_ok=True)

        def exists(self, **kw):
            return True

        def get_file_system_properties(self, **kw):
            return _FileProps(name=self.file_system_name, metadata={})

        def get_file_client(self, file_path=None, **kw):
            return FakeFileClient(self, file_path if file_path is not None else kw.get("file"))

        def get_directory_client(self, directory=None, **kw):
            return FakeDirectoryClient(self, directory)

        def get_paths(self, path=None, recursive=True, max_results=None, **kw):
            base = self._dir / _norm(path) if path else self._dir
            if not base.is_dir():
                raise ResourceNotFoundError(f"The specified path does not exist: {_norm(path)}")
            it = base.rglob("*") if recursive else base.iterdir()
            for p in sorted(it):
                if p.name.startswith(".") and p.name.endswith(".tmp"):
                    continue
                st = p.stat()
                yield _PathItem(
                    name=p.relative_to(self._dir).as_posix(),
                    is_directory=p.is_dir(),
                    content_length=0 if p.is_dir() else st.st_size,
                    last_modified=datetime.fromtimestamp(st.st_mtime, timezone.utc),
                )

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    class FakeDataLakeServiceClient:
        def __init__(self, account_url=None, credential=None, **kw):
            self.url = "local://" + str(_ROOT_PATH)

        @classmethod
        def from_connection_string(cls, *a, **kw):
            return cls()

        def get_file_system_client(self, file_system):
            name = getattr(file_system, "name", file_system)
            return FakeFileSystemClient(name)

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    _dl.DataLakeServiceClient = FakeDataLakeServiceClient
    _dl.FileSystemClient = FakeFileSystemClient
    _dl.DataLakeFileClient = FakeFileClient
    _dl.DataLakeDirectoryClient = FakeDirectoryClient
    print(f"[local-harness] ADLS -> {_ROOT_PATH}", flush=True)
