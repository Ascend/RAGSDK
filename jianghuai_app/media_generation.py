"""视觉索引每个文件的生效版本；使用已有知识库 SQLite 文件。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .runtime import WORK_DIR


class StaleMediaGeneration(RuntimeError):
    """较新的重处理或删除已经使本次写入失效。"""


class MediaGenerationStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = str(db_path or Path(WORK_DIR) / "knowledge_store_sql.db")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_generation (
                    knowledge_name TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    latest_generation INTEGER NOT NULL,
                    active_generation INTEGER,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (knowledge_name, source_file)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_generation_v2 (
                    knowledge_name TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    latest_generation INTEGER NOT NULL,
                    active_generation INTEGER,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (knowledge_name, collection_name, source_file)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_collection (
                    knowledge_name TEXT PRIMARY KEY,
                    latest_revision INTEGER NOT NULL,
                    active_collection TEXT NOT NULL,
                    pending_collection TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_retired_collection (
                    knowledge_name TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    PRIMARY KEY (knowledge_name, collection_name)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_legacy_migration (
                    knowledge_name TEXT PRIMARY KEY,
                    collection_name TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS visual_media_schema (
                    knowledge_name TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    vector_dim INTEGER NOT NULL,
                    model_hash TEXT NOT NULL,
                    fingerprint_version TEXT NOT NULL,
                    PRIMARY KEY (knowledge_name, collection_name)
                )
            """)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def migrate_legacy(self, knowledge_name: str, collection_name: str) -> None:
        """把旧版未分集合的版本指针幂等复制到基础集合。"""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            migrated = connection.execute("""
                SELECT 1 FROM visual_media_legacy_migration
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()
            if migrated:
                return
            connection.execute("""
                INSERT OR IGNORE INTO visual_media_generation_v2
                    (knowledge_name, collection_name, source_file, latest_generation,
                     active_generation, deleted)
                SELECT knowledge_name, ?, source_file, latest_generation,
                       active_generation, deleted
                FROM visual_media_generation WHERE knowledge_name = ?
            """, (collection_name, knowledge_name))
            connection.execute("""
                INSERT INTO visual_media_legacy_migration
                    (knowledge_name, collection_name) VALUES (?, ?)
            """, (knowledge_name, collection_name))

    def schema_info(self, knowledge_name: str, collection_name: str) -> tuple | None:
        with self._connect() as connection:
            return connection.execute("""
                SELECT vector_dim, model_hash, fingerprint_version FROM visual_media_schema
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name)).fetchone()

    def save_schema_info(self, knowledge_name: str, collection_name: str,
                         info: tuple[int, str, str]) -> None:
        """保存集合创建时的版本，已有版本不可被后续请求覆盖。"""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                INSERT OR IGNORE INTO visual_media_schema
                    (knowledge_name, collection_name, vector_dim, model_hash, fingerprint_version)
                VALUES (?, ?, ?, ?, ?)
            """, (knowledge_name, collection_name, *info))
            actual = connection.execute("""
                SELECT vector_dim, model_hash, fingerprint_version FROM visual_media_schema
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name)).fetchone()
            if actual != info:
                raise ValueError("视觉索引持久化版本信息不一致，须显式重建")

    def reserve(self, knowledge_name: str, source_file: str,
                collection_name: str = "") -> int:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                INSERT INTO visual_media_generation_v2
                    (knowledge_name, collection_name, source_file, latest_generation,
                     active_generation, deleted)
                VALUES (?, ?, ?, 1, NULL, 0)
                ON CONFLICT(knowledge_name, collection_name, source_file) DO UPDATE SET
                    latest_generation = latest_generation + 1, deleted = 0
            """, (knowledge_name, collection_name, source_file))
            row = connection.execute("""
                SELECT latest_generation FROM visual_media_generation_v2
                WHERE knowledge_name = ? AND collection_name = ? AND source_file = ?
            """, (knowledge_name, collection_name, source_file)).fetchone()
            return row[0]

    def activate(self, knowledge_name: str, source_file: str, generation: int,
                 collection_name: str = "") -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            result = connection.execute("""
                UPDATE visual_media_generation_v2 SET active_generation = ?, deleted = 0
                WHERE knowledge_name = ? AND collection_name = ? AND source_file = ?
                  AND latest_generation = ? AND deleted = 0
            """, (generation, knowledge_name, collection_name, source_file, generation))
            if result.rowcount != 1:
                raise StaleMediaGeneration("本次媒体索引写入已被更新的操作取代")

    def deactivate(self, knowledge_name: str, source_file: str,
                   collection_name: str = "") -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                INSERT INTO visual_media_generation_v2
                    (knowledge_name, collection_name, source_file, latest_generation,
                     active_generation, deleted)
                VALUES (?, ?, ?, 1, NULL, 1)
                ON CONFLICT(knowledge_name, collection_name, source_file) DO UPDATE SET
                    latest_generation = latest_generation + 1,
                    active_generation = NULL, deleted = 1
            """, (knowledge_name, collection_name, source_file))

    def is_active(self, knowledge_name: str, source_file: str, generation: int,
                  collection_name: str = "") -> bool:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT active_generation, deleted FROM visual_media_generation_v2
                WHERE knowledge_name = ? AND collection_name = ? AND source_file = ?
            """, (knowledge_name, collection_name, source_file)).fetchone()
            return bool(row and row[0] == generation and not row[1])

    def active_generation(self, knowledge_name: str, source_file: str,
                          collection_name: str = "") -> int | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT active_generation FROM visual_media_generation_v2
                WHERE knowledge_name = ? AND collection_name = ?
                  AND source_file = ? AND deleted = 0
            """, (knowledge_name, collection_name, source_file)).fetchone()
            return row[0] if row else None

    def active_collection(self, knowledge_name: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT active_collection FROM visual_media_collection
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()
            return row[0] if row else None

    def reserve_collection(self, knowledge_name: str, base_name: str) -> tuple[str, str]:
        """预留旁路集合名，返回（当前集合，新集合）。"""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                INSERT OR IGNORE INTO visual_media_collection
                    (knowledge_name, latest_revision, active_collection, pending_collection)
                VALUES (?, 0, ?, NULL)
            """, (knowledge_name, base_name))
            pending = connection.execute("""
                SELECT pending_collection FROM visual_media_collection
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()[0]
            if pending:
                raise StaleMediaGeneration("存在未完成的视觉集合重建，须先清理临时集合")
            connection.execute("""
                UPDATE visual_media_collection SET latest_revision = latest_revision + 1
                WHERE knowledge_name = ?
            """, (knowledge_name,))
            row = connection.execute("""
                SELECT latest_revision, active_collection FROM visual_media_collection
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()
            new_name = f"{base_name}_r{row[0]}"
            connection.execute("""
                UPDATE visual_media_collection SET pending_collection = ?
                WHERE knowledge_name = ?
            """, (new_name, knowledge_name))
            return row[1], new_name

    def pending_collection(self, knowledge_name: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT pending_collection FROM visual_media_collection
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()
            return row[0] if row else None

    def activate_collection(self, knowledge_name: str, expected_active: str,
                            new_collection: str) -> None:
        """单事务切换集合指针，并把旧集合登记为退休集合。"""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            result = connection.execute("""
                UPDATE visual_media_collection
                SET active_collection = ?, pending_collection = NULL
                WHERE knowledge_name = ? AND active_collection = ?
                  AND pending_collection = ?
            """, (new_collection, knowledge_name, expected_active, new_collection))
            if result.rowcount != 1:
                raise StaleMediaGeneration("视觉集合切换已被其他操作取代")
            if expected_active != new_collection:
                connection.execute("""
                    INSERT OR IGNORE INTO visual_media_retired_collection
                        (knowledge_name, collection_name) VALUES (?, ?)
                """, (knowledge_name, expected_active))

    def abort_collection(self, knowledge_name: str, collection_name: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                UPDATE visual_media_collection SET pending_collection = NULL
                WHERE knowledge_name = ? AND pending_collection = ?
            """, (knowledge_name, collection_name))

    def retired_collections(self, knowledge_name: str) -> list[str]:
        with self._connect() as connection:
            return [row[0] for row in connection.execute("""
                SELECT collection_name FROM visual_media_retired_collection
                WHERE knowledge_name = ? ORDER BY collection_name
            """, (knowledge_name,)).fetchall()]

    def collection_names(self, knowledge_name: str, base_name: str) -> list[str]:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT active_collection, pending_collection
                FROM visual_media_collection WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchone()
            names = {base_name}
            if row:
                names.update(name for name in row if name)
            names.update(item[0] for item in connection.execute("""
                SELECT collection_name FROM visual_media_retired_collection
                WHERE knowledge_name = ?
            """, (knowledge_name,)).fetchall())
            return sorted(names)

    def finish_retired(self, knowledge_name: str, collection_name: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                DELETE FROM visual_media_retired_collection
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name))
            connection.execute("""
                DELETE FROM visual_media_generation_v2
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name))
            connection.execute("""
                DELETE FROM visual_media_schema
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name))

    def delete_collection_generations(self, knowledge_name: str,
                                      collection_name: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                DELETE FROM visual_media_generation_v2
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name))
            connection.execute("""
                DELETE FROM visual_media_schema
                WHERE knowledge_name = ? AND collection_name = ?
            """, (knowledge_name, collection_name))

    def delete_knowledge(self, knowledge_name: str) -> None:
        if not isinstance(knowledge_name, str) or not knowledge_name:
            raise ValueError("knowledge_name 不合法")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM visual_media_generation WHERE knowledge_name = ?",
                (knowledge_name,),
            )
            connection.execute(
                "DELETE FROM visual_media_generation_v2 WHERE knowledge_name = ?",
                (knowledge_name,),
            )
            connection.execute(
                "DELETE FROM visual_media_collection WHERE knowledge_name = ?",
                (knowledge_name,),
            )
            connection.execute(
                "DELETE FROM visual_media_retired_collection WHERE knowledge_name = ?",
                (knowledge_name,),
            )
            connection.execute(
                "DELETE FROM visual_media_legacy_migration WHERE knowledge_name = ?",
                (knowledge_name,),
            )
            connection.execute(
                "DELETE FROM visual_media_schema WHERE knowledge_name = ?",
                (knowledge_name,),
            )
