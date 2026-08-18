from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request


class StorageError(RuntimeError):
    pass


@dataclass(frozen=True)
class ObjectMetadata:
    key: str
    size_bytes: int
    content_type: str | None


class LocalBlobStore:
    """Filesystem adapter used only by the single-instance local deployment."""

    def __init__(self, root: Path, upload_secret: str) -> None:
        self.root = root
        self.upload_secret = upload_secret.encode()

    async def initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def create_upload_token(self, analysis_id: str, expires_at: int) -> str:
        payload = f"{analysis_id}:{expires_at}".encode()
        signature = hmac.new(self.upload_secret, payload, hashlib.sha256).hexdigest()
        return f"{expires_at}.{signature}"

    def verify_upload_token(self, analysis_id: str, token: str) -> None:
        try:
            expires_raw, provided_signature = token.split(".", 1)
            expires_at = int(expires_raw)
        except (ValueError, TypeError) as error:
            raise StorageError("Invalid upload token") from error

        if expires_at < int(time.time()):
            raise StorageError("Upload token expired")

        expected = self.create_upload_token(analysis_id, expires_at).split(".", 1)[1]
        if not hmac.compare_digest(expected, provided_signature):
            raise StorageError("Invalid upload token")

    async def write_request(
        self,
        key: str,
        request: Request,
        max_bytes: int,
    ) -> ObjectMetadata:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(f"{path.suffix}.uploading")
        size = 0
        try:
            with temporary_path.open("wb") as destination:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_bytes:
                        raise StorageError("Upload exceeds configured size limit")
                    await asyncio.to_thread(destination.write, chunk)
            await asyncio.to_thread(temporary_path.replace, path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        return ObjectMetadata(
            key=key,
            size_bytes=size,
            content_type=request.headers.get("content-type"),
        )

    async def head(self, key: str) -> ObjectMetadata:
        path = self._path_for(key)
        if not path.is_file():
            raise StorageError("Object does not exist")
        stat = await asyncio.to_thread(path.stat)
        return ObjectMetadata(key=key, size_bytes=stat.st_size, content_type=None)

    def local_path(self, key: str) -> Path:
        path = self._path_for(key)
        if not path.is_file():
            raise StorageError("Object does not exist")
        return path

    def path_for_output(self, key: str) -> Path:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    async def put_json(self, key: str, payload: object) -> ObjectMetadata:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(f"{path.suffix}.uploading")
        encoded = json.dumps(payload, separators=(",", ":")).encode()
        await asyncio.to_thread(temporary_path.write_bytes, encoded)
        await asyncio.to_thread(temporary_path.replace, path)
        return ObjectMetadata(key=key, size_bytes=len(encoded), content_type="application/json")

    async def read_json(self, key: str) -> object:
        path = self._path_for(key)
        if not path.is_file():
            raise StorageError("Object does not exist")
        raw = await asyncio.to_thread(path.read_text)
        return json.loads(raw)

    async def delete_prefix(self, key_prefix: str) -> None:
        path = self._path_for(key_prefix)
        if path.is_dir():
            await asyncio.to_thread(shutil.rmtree, path)
        elif path.exists():
            await asyncio.to_thread(path.unlink)

    def _path_for(self, key: str) -> Path:
        candidate = (self.root / key).resolve()
        root = self.root.resolve()
        if root not in candidate.parents:
            raise StorageError("Invalid object key")
        return candidate
