"""Supabase database client for CRUD operations and queries.

All operations are automatically scoped to the current tenant (via
``tenant_id`` from settings).  Callers do not need to pass or filter
by ``tenant_id`` — it is injected transparently.
"""

from __future__ import annotations

import logging
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

try:
    from supabase import create_client, Client
    from postgrest.exceptions import APIError
except ImportError:
    raise ImportError(
        "Supabase client not installed. Run: uv add supabase"
    )

logger = logging.getLogger("pile_of_information.db")

# Retry decorator for transient errors (connection resets, timeouts).
# APIError (e.g. constraint violations) is NOT retried.
_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
    reraise=True,
)


class SupabaseDB:
    """Supabase database client wrapper for easy CRUD operations.

    All CRUD methods and RPC calls automatically include ``tenant_id``
    scoping so callers never need to handle it explicitly.

    Example::

        db = SupabaseDB()
        db.insert("users", {"name": "John", "email": "john@example.com"})
        users = db.select("users", filters={"name": "John"})
    """

    def __init__(
        self,
        url: str | None = None,
        key: str | None = None,
        tenant_id: str | None = None,
    ):
        from .settings import get_settings
        s = get_settings()
        self.url = url or s.supabase_url
        self.key = key or s.supabase_service_key
        self.tenant_id = tenant_id or s.tenant_id

        if not self.url:
            raise ValueError(
                "Supabase URL must be provided either as parameter or via SUPABASE_URL environment variable"
            )
        if not self.key:
            raise ValueError(
                "Supabase key must be provided either as parameter or via SUPABASE_SERVICE_KEY environment variable"
            )

        self.client: Client = create_client(self.url, self.key)

    @_retry
    def insert(
        self,
        table: str,
        data: dict[str, Any] | list[dict[str, Any]],
        returning: bool = True,
    ) -> dict[str, Any]:
        """Insert one or more rows into a table."""
        if isinstance(data, list):
            for row in data:
                row.setdefault("tenant_id", self.tenant_id)
        else:
            data.setdefault("tenant_id", self.tenant_id)
        try:
            query = self.client.table(table).insert(data)
            response = query.execute()
            return response.data if returning else {"success": True}
        except APIError as e:
            raise Exception(f"Insert operation failed: {e}") from e

    @_retry
    def upsert(
        self,
        table: str,
        data: dict[str, Any] | list[dict[str, Any]],
        on_conflict: str = "id",
        returning: bool = True,
    ) -> dict[str, Any]:
        """Insert or update rows, resolving conflicts on *on_conflict* column(s).

        Args:
            table: Table name.
            data: Row(s) to upsert.
            on_conflict: Comma-separated column(s) for conflict resolution.
            returning: Whether to return the upserted data.
        """
        if isinstance(data, list):
            for row in data:
                row.setdefault("tenant_id", self.tenant_id)
        else:
            data.setdefault("tenant_id", self.tenant_id)
        try:
            query = self.client.table(table).upsert(
                data, on_conflict=on_conflict,
            )
            response = query.execute()
            return response.data if returning else {"success": True}
        except APIError as e:
            raise Exception(f"Upsert operation failed: {e}") from e

    @_retry
    def select(
        self,
        table: str,
        columns: str = "*",
        filters: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict[str, Any]]:
        """Select rows from a table.

        Args:
            table: Table name.
            columns: Columns to select (default ``"*"``).
            filters: Equality filters. Lists/tuples become ``IN`` clauses.
            order_by: Column name, append ``.desc`` for descending.
            limit: Maximum rows.
            offset: Rows to skip.
        """
        filters = dict(filters) if filters else {}
        filters.setdefault("tenant_id", self.tenant_id)
        try:
            query = self.client.table(table).select(columns)

            for column, value in filters.items():
                if isinstance(value, (list, tuple)):
                    query = query.in_(column, value)
                else:
                    query = query.eq(column, value)

            if order_by:
                if order_by.endswith(".desc"):
                    column = order_by.replace(".desc", "")
                    query = query.order(column, desc=True)
                else:
                    query = query.order(order_by)

            if limit:
                query = query.limit(limit)
            if offset:
                query = query.offset(offset)

            response = query.execute()
            return response.data
        except APIError as e:
            raise Exception(f"Select operation failed: {e}") from e

    @_retry
    def update(
        self,
        table: str,
        data: dict[str, Any],
        filters: dict[str, Any] | None = None,
        returning: bool = True,
    ) -> dict[str, Any]:
        """Update rows matching *filters*."""
        filters = dict(filters) if filters else {}
        filters.setdefault("tenant_id", self.tenant_id)
        try:
            query = self.client.table(table).update(data)

            for column, value in filters.items():
                if isinstance(value, (list, tuple)):
                    query = query.in_(column, value)
                else:
                    query = query.eq(column, value)

            response = query.execute()
            return response.data if returning else {"success": True}
        except APIError as e:
            raise Exception(f"Update operation failed: {e}") from e

    @_retry
    def delete(
        self,
        table: str,
        filters: dict[str, Any] | None = None,
        returning: bool = True,
    ) -> dict[str, Any]:
        """Delete rows matching *filters*."""
        filters = dict(filters) if filters else {}
        filters.setdefault("tenant_id", self.tenant_id)
        try:
            query = self.client.table(table).delete()

            for column, value in filters.items():
                if isinstance(value, (list, tuple)):
                    query = query.in_(column, value)
                else:
                    query = query.eq(column, value)

            response = query.execute()
            return response.data if returning else {"success": True}
        except APIError as e:
            raise Exception(f"Delete operation failed: {e}") from e

    def custom_query(self, table: str) -> Any:
        """Return the raw Supabase query builder for complex queries."""
        return self.client.table(table)

    @_retry
    def call_rpc(
        self,
        function_name: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Call a PostgreSQL function via Supabase RPC.

        Args:
            function_name: Name of the Postgres function.
            params: Parameters to pass to the function.
        """
        params = dict(params) if params else {}
        params.setdefault("p_tenant_id", self.tenant_id)
        try:
            response = self.client.rpc(function_name, params).execute()
            return response.data
        except APIError as e:
            raise Exception(f"RPC call failed: {e}") from e

    # Backwards-compatible alias
    execute_sql = call_rpc


def get_db_client(
    url: str | None = None,
    key: str | None = None,
    tenant_id: str | None = None,
) -> SupabaseDB:
    """Create and return a SupabaseDB client instance."""
    return SupabaseDB(url=url, key=key, tenant_id=tenant_id)
