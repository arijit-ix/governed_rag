"""Versioned Collection registry (`index_versions`, specs/04 §3)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db import get_session_factory
from src.tenancy import DEFAULT_TENANT_ID, normalize_tenant_id

VALID_STATUSES = ("building", "gated_failed", "active", "archived")
_UNSET: Any = object()


class IndexVersionNotFoundError(LookupError):
    pass


class IndexVersionNotPromotableError(ValueError):
    pass


@dataclass(frozen=True)
class IndexVersion:
    version_id: UUID
    domain_name: str
    collection_id: str
    ann_index_id: str | None
    config_version: str
    chunking_config: dict[str, Any]
    quality_report: dict[str, Any]
    status: str
    is_active: bool
    created_at: datetime
    tenant_id: str = DEFAULT_TENANT_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": str(self.version_id),
            "tenant_id": self.tenant_id,
            "domain_name": self.domain_name,
            "collection_id": self.collection_id,
            "ann_index_id": self.ann_index_id,
            "config_version": self.config_version,
            "chunking_config": self.chunking_config,
            "quality_report": self.quality_report,
            "status": self.status,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat(),
        }


@runtime_checkable
class IndexRegistry(Protocol):
    async def create_version(
        self,
        *,
        version_id: UUID,
        domain_name: str,
        collection_id: str,
        config_version: str,
        chunking_config: dict[str, Any],
        ann_index_id: str | None = None,
        quality_report: dict[str, Any] | None = None,
        status: str = "building",
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> IndexVersion: ...

    async def update_version(
        self,
        version_id: UUID,
        *,
        status: str | None = None,
        quality_report: dict[str, Any] | None = None,
        ann_index_id: str | None | Any = _UNSET,
    ) -> IndexVersion: ...

    async def get_version(self, version_id: UUID) -> IndexVersion | None: ...

    async def get_active(
        self, domain_name: str, tenant_id: str = DEFAULT_TENANT_ID
    ) -> IndexVersion | None: ...

    async def list_versions(
        self, domain_name: str | None = None, tenant_id: str | None = DEFAULT_TENANT_ID
    ) -> list[IndexVersion]: ...

    async def promote(self, version_id: UUID) -> IndexVersion: ...

    async def rollback(self, version_id: UUID) -> IndexVersion: ...


def _decode_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        decoded = json.loads(value)
        return decoded if isinstance(decoded, dict) else {}
    return {}


class PostgresIndexRegistry:
    """Async SQLAlchemy implementation backed by the `index_versions` table."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession] | None = None) -> None:
        self._session_factory = session_factory

    def _factory(self) -> async_sessionmaker[AsyncSession]:
        return self._session_factory or get_session_factory()

    @staticmethod
    def _row_to_version(row: Any) -> IndexVersion:
        mapping = row._mapping
        return IndexVersion(
            version_id=mapping["version_id"],
            domain_name=mapping["domain_name"],
            collection_id=mapping["collection_id"],
            ann_index_id=mapping["ann_index_id"],
            config_version=mapping["config_version"],
            chunking_config=_decode_json(mapping["chunking_config"]),
            quality_report=_decode_json(mapping["quality_report"]),
            status=mapping["status"],
            is_active=bool(mapping["is_active"]),
            created_at=mapping["created_at"],
            tenant_id=normalize_tenant_id(mapping.get("tenant_id")),
        )

    async def create_version(
        self,
        *,
        version_id: UUID,
        domain_name: str,
        collection_id: str,
        config_version: str,
        chunking_config: dict[str, Any],
        ann_index_id: str | None = None,
        quality_report: dict[str, Any] | None = None,
        status: str = "building",
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> IndexVersion:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid index version status: {status!r}")
        tenant_id = normalize_tenant_id(tenant_id)
        async with self._factory()() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            INSERT INTO index_versions (
                                version_id, tenant_id, domain_name, collection_id, ann_index_id,
                                config_version, chunking_config, quality_report, status,
                                is_active
                            )
                            VALUES (
                                :version_id, :tenant_id, :domain_name, :collection_id, :ann_index_id,
                                :config_version, CAST(:chunking_config AS JSONB),
                                CAST(:quality_report AS JSONB), :status, FALSE
                            )
                            RETURNING *
                            """
                        ),
                        {
                            "version_id": version_id,
                            "tenant_id": tenant_id,
                            "domain_name": domain_name,
                            "collection_id": collection_id,
                            "ann_index_id": ann_index_id,
                            "config_version": config_version,
                            "chunking_config": json.dumps(chunking_config),
                            "quality_report": json.dumps(quality_report or {}),
                            "status": status,
                        },
                    )
                ).one()
        return self._row_to_version(row)

    async def update_version(
        self,
        version_id: UUID,
        *,
        status: str | None = None,
        quality_report: dict[str, Any] | None = None,
        ann_index_id: str | None | Any = _UNSET,
    ) -> IndexVersion:
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid index version status: {status!r}")
        params: dict[str, Any] = {"version_id": version_id}
        assignments: list[str] = []
        if status is not None:
            assignments.append("status = :status")
            params["status"] = status
        if quality_report is not None:
            assignments.append("quality_report = CAST(:quality_report AS JSONB)")
            params["quality_report"] = json.dumps(quality_report)
        if ann_index_id is not _UNSET:
            assignments.append("ann_index_id = :ann_index_id")
            params["ann_index_id"] = ann_index_id
        async with self._factory()() as session:
            async with session.begin():
                if not assignments:
                    row = (
                        await session.execute(
                            text("SELECT * FROM index_versions WHERE version_id = :version_id"),
                            {"version_id": version_id},
                        )
                    ).one_or_none()
                else:
                    row = (
                        await session.execute(
                            text(
                                f"UPDATE index_versions SET {', '.join(assignments)} "
                                "WHERE version_id = :version_id RETURNING *"
                            ),
                            params,
                        )
                    ).one_or_none()
        if row is None:
            raise IndexVersionNotFoundError(f"Unknown index version: {version_id}")
        return self._row_to_version(row)

    async def get_version(self, version_id: UUID) -> IndexVersion | None:
        async with self._factory()() as session:
            row = (
                await session.execute(
                    text("SELECT * FROM index_versions WHERE version_id = :version_id"),
                    {"version_id": version_id},
                )
            ).one_or_none()
        return self._row_to_version(row) if row is not None else None

    async def get_active(
        self, domain_name: str, tenant_id: str = DEFAULT_TENANT_ID
    ) -> IndexVersion | None:
        async with self._factory()() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT * FROM index_versions
                        WHERE domain_name = :domain_name AND tenant_id = :tenant_id
                          AND is_active = TRUE
                        """
                    ),
                    {
                        "domain_name": domain_name,
                        "tenant_id": normalize_tenant_id(tenant_id),
                    },
                )
            ).one_or_none()
        return self._row_to_version(row) if row is not None else None

    async def list_versions(
        self, domain_name: str | None = None, tenant_id: str | None = DEFAULT_TENANT_ID
    ) -> list[IndexVersion]:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if domain_name is not None:
            clauses.append("domain_name = :domain_name")
            params["domain_name"] = domain_name
        if tenant_id is not None:
            clauses.append("tenant_id = :tenant_id")
            params["tenant_id"] = normalize_tenant_id(tenant_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._factory()() as session:
            rows = (
                await session.execute(
                    text(f"SELECT * FROM index_versions {where} ORDER BY created_at DESC"),
                    params,
                )
            ).all()
        return [self._row_to_version(row) for row in rows]

    async def _activate(self, version_id: UUID) -> IndexVersion:
        async with self._factory()() as session:
            async with session.begin():
                target = (
                    await session.execute(
                        text(
                            "SELECT * FROM index_versions WHERE version_id = :version_id "
                            "FOR UPDATE"
                        ),
                        {"version_id": version_id},
                    )
                ).one_or_none()
                if target is None:
                    raise IndexVersionNotFoundError(f"Unknown index version: {version_id}")
                if target._mapping["status"] == "gated_failed":
                    raise IndexVersionNotPromotableError(
                        "gated_failed index versions cannot be activated"
                    )
                if not target._mapping["is_active"]:
                    domain_name = target._mapping["domain_name"]
                    tenant_id = normalize_tenant_id(target._mapping.get("tenant_id"))
                    await session.execute(
                        text(
                            """
                            UPDATE index_versions
                            SET is_active = FALSE, status = 'archived'
                            WHERE domain_name = :domain_name AND tenant_id = :tenant_id
                              AND is_active = TRUE
                            """
                        ),
                        {"domain_name": domain_name, "tenant_id": tenant_id},
                    )
                    target = (
                        await session.execute(
                            text(
                                """
                                UPDATE index_versions
                                SET is_active = TRUE, status = 'active'
                                WHERE version_id = :version_id
                                RETURNING *
                                """
                            ),
                            {"version_id": version_id},
                        )
                    ).one()
        return self._row_to_version(target)

    async def promote(self, version_id: UUID) -> IndexVersion:
        return await self._activate(version_id)

    async def rollback(self, version_id: UUID) -> IndexVersion:
        return await self._activate(version_id)


class InMemoryIndexRegistry:
    """Credential-free registry for unit tests and local demos."""

    def __init__(self) -> None:
        self._versions: dict[UUID, IndexVersion] = {}

    async def create_version(
        self,
        *,
        version_id: UUID,
        domain_name: str,
        collection_id: str,
        config_version: str,
        chunking_config: dict[str, Any],
        ann_index_id: str | None = None,
        quality_report: dict[str, Any] | None = None,
        status: str = "building",
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> IndexVersion:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid index version status: {status!r}")
        tenant_id = normalize_tenant_id(tenant_id)
        if version_id in self._versions:
            raise ValueError(f"Duplicate version_id: {version_id}")
        if any(item.collection_id == collection_id for item in self._versions.values()):
            raise ValueError(f"Duplicate collection_id: {collection_id}")
        version = IndexVersion(
            version_id=version_id,
            domain_name=domain_name,
            collection_id=collection_id,
            ann_index_id=ann_index_id,
            config_version=config_version,
            chunking_config=dict(chunking_config),
            quality_report=dict(quality_report or {}),
            status=status,
            is_active=False,
            created_at=datetime.now(UTC),
            tenant_id=tenant_id,
        )
        self._versions[version_id] = version
        return version

    async def update_version(
        self,
        version_id: UUID,
        *,
        status: str | None = None,
        quality_report: dict[str, Any] | None = None,
        ann_index_id: str | None | Any = _UNSET,
    ) -> IndexVersion:
        current = self._versions.get(version_id)
        if current is None:
            raise IndexVersionNotFoundError(f"Unknown index version: {version_id}")
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid index version status: {status!r}")
        updated = replace(
            current,
            status=status if status is not None else current.status,
            quality_report=(
                dict(quality_report) if quality_report is not None else current.quality_report
            ),
            ann_index_id=current.ann_index_id if ann_index_id is _UNSET else ann_index_id,
        )
        self._versions[version_id] = updated
        return updated

    async def get_version(self, version_id: UUID) -> IndexVersion | None:
        return self._versions.get(version_id)

    async def get_active(
        self, domain_name: str, tenant_id: str = DEFAULT_TENANT_ID
    ) -> IndexVersion | None:
        tenant_id = normalize_tenant_id(tenant_id)
        for version in self._versions.values():
            if (
                version.domain_name == domain_name
                and version.tenant_id == tenant_id
                and version.is_active
            ):
                return version
        return None

    async def list_versions(
        self, domain_name: str | None = None, tenant_id: str | None = DEFAULT_TENANT_ID
    ) -> list[IndexVersion]:
        normalized = normalize_tenant_id(tenant_id) if tenant_id is not None else None
        versions = [
            version
            for version in self._versions.values()
            if (domain_name is None or version.domain_name == domain_name)
            and (normalized is None or version.tenant_id == normalized)
        ]
        versions.sort(key=lambda item: item.created_at, reverse=True)
        return versions

    async def _activate(self, version_id: UUID) -> IndexVersion:
        target = self._versions.get(version_id)
        if target is None:
            raise IndexVersionNotFoundError(f"Unknown index version: {version_id}")
        if target.status == "gated_failed":
            raise IndexVersionNotPromotableError(
                "gated_failed index versions cannot be activated"
            )
        if not target.is_active:
            for other_id, other in list(self._versions.items()):
                if (
                    other.domain_name == target.domain_name
                    and other.tenant_id == target.tenant_id
                    and other.is_active
                ):
                    self._versions[other_id] = replace(other, is_active=False, status="archived")
            target = replace(target, is_active=True, status="active")
            self._versions[version_id] = target
        return target

    async def promote(self, version_id: UUID) -> IndexVersion:
        return await self._activate(version_id)

    async def rollback(self, version_id: UUID) -> IndexVersion:
        return await self._activate(version_id)


def build_index_registry() -> IndexRegistry:
    return PostgresIndexRegistry()


__all__ = [
    "DEFAULT_TENANT_ID",
    "IndexRegistry",
    "IndexVersion",
    "IndexVersionNotFoundError",
    "IndexVersionNotPromotableError",
    "InMemoryIndexRegistry",
    "PostgresIndexRegistry",
    "VALID_STATUSES",
    "build_index_registry",
    "uuid4",
]
