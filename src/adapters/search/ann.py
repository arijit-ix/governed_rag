"""Optional ANN Index provisioning / teardown CLI (specs/04 §2.1, specs/05 §6).

Exact KNN is the zero-idle-cost default. For latency benchmarking or corpora above ~100k Data
Objects, `ann_up` creates a ScaNN Index with the configured single-replica bounds and records
its id on the `index_versions` row; `ann_down` deletes only the Index and clears the pointer,
leaving the Collection and its Data Objects untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any
from uuid import UUID

from src.config import DomainConfig, load_domain_config, load_dotenv
from src.registry import IndexRegistry


async def _resolve_version(
    registry: IndexRegistry,
    domain_name: str,
    version_id: str | None,
    *,
    require_ann: bool = False,
) -> Any:
    if version_id:
        try:
            parsed = UUID(str(version_id))
        except ValueError as exc:
            raise ValueError(f"Invalid version_id: {version_id!r}") from exc
        version = await registry.get_version(parsed)
        if version is None:
            raise LookupError(f"Unknown index version: {version_id}")
        return version
    active = await registry.get_active(domain_name)
    if active is not None:
        return active
    if require_ann:
        for candidate in await registry.list_versions(domain_name):
            if candidate.ann_index_id:
                return candidate
    raise LookupError(
        f"No active index version for domain {domain_name!r}. Ingest and promote one first."
    )


async def ann_up(
    config: DomainConfig,
    *,
    registry: IndexRegistry,
    search: Any,
    version_id: str | None = None,
    index_id: str | None = None,
) -> dict[str, Any]:
    """Create an ANN Index on the target Collection and persist `ann_index_id`."""
    if not hasattr(search, "create_ann_index"):
        raise TypeError(
            "Configured search backend does not support ANN indexes (use backends.search=agent_retrieval)."
        )
    version = await _resolve_version(registry, config.domain.name, version_id)
    created_id = await search.create_ann_index(version.collection_id, index_id=index_id)
    updated = await registry.update_version(version.version_id, ann_index_id=created_id)
    return {
        "status": "created",
        "tenant_id": updated.tenant_id,
        "version_id": str(updated.version_id),
        "collection_id": updated.collection_id,
        "ann_index_id": updated.ann_index_id,
        "config_version": updated.config_version,
    }


async def ann_down(
    config: DomainConfig,
    *,
    registry: IndexRegistry,
    search: Any,
    version_id: str | None = None,
) -> dict[str, Any]:
    """Delete the ANN Index attached to the target Collection and clear `ann_index_id`."""
    version = await _resolve_version(
        registry, config.domain.name, version_id, require_ann=True
    )
    if not version.ann_index_id:
        return {
            "status": "absent",
            "tenant_id": version.tenant_id,
            "version_id": str(version.version_id),
            "collection_id": version.collection_id,
            "ann_index_id": None,
            "config_version": version.config_version,
        }
    if not hasattr(search, "delete_ann_index"):
        raise TypeError(
            "Configured search backend does not support ANN indexes (use backends.search=agent_retrieval)."
        )
    await search.delete_ann_index(version.ann_index_id, collection_id=version.collection_id)
    updated = await registry.update_version(version.version_id, ann_index_id=None)
    return {
        "status": "deleted",
        "tenant_id": updated.tenant_id,
        "version_id": str(updated.version_id),
        "collection_id": updated.collection_id,
        "ann_index_id": updated.ann_index_id,
        "config_version": updated.config_version,
    }


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    from src.adapters.search.factory import build_search_backend
    from src.registry import build_index_registry

    load_dotenv()
    config = load_domain_config(args.config)
    registry = build_index_registry()
    search = build_search_backend(config)
    if args.command == "up":
        return await ann_up(
            config,
            registry=registry,
            search=search,
            version_id=args.version_id,
            index_id=args.index_id,
        )
    return await ann_down(
        config,
        registry=registry,
        search=search,
        version_id=args.version_id,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Provision or tear down the optional Agent Retrieval ScaNN ANN Index."
    )
    parser.add_argument("command", choices=["up", "down"])
    parser.add_argument("--config", default="configs/regulatory_accounting.yaml")
    parser.add_argument("--version-id", default=None)
    parser.add_argument("--index-id", default=None, help="Custom Index ID for `up`")
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(_run_cli(args))
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean CLI error
        raise SystemExit(f"ANN {args.command} failed: {type(exc).__name__}: {exc}") from exc
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
