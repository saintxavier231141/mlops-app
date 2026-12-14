from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    Uuid,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert

meta = MetaData()
tasks = Table(
    "forecast_tasks",
    meta,
    Column("id", Uuid, primary_key=True),
    Column("status", Text, nullable=False),
    Column("created", Float, nullable=False),
    Column("updated", DateTime(timezone=True), server_default=func.now()),
    Column("result", JSONB),
    Column("failures", Integer, server_default="0", nullable=False),
)


class Storage:
    def __init__(self, engine):
        self.engine = engine

    async def init(self):
        async with self.engine.begin() as conn:
            await conn.execute(text("SELECT pg_advisory_xact_lock(39014)"))
            await conn.run_sync(meta.create_all)

    async def pending(self, task):
        query = insert(tasks).values(id=task.id, status="PENDING", created=task.created)
        async with self.engine.begin() as conn:
            await conn.execute(query.on_conflict_do_nothing(index_elements=["id"]))

    async def read(self, key):
        async with self.engine.connect() as conn:
            row = await conn.execute(select(tasks).where(tasks.c.id == key))
            return row.mappings().first()

    async def complete(self, task, result):
        data = result.model_dump(mode="json")
        query = insert(tasks).values(id=task.id, status="DONE", created=task.created, result=data)
        query = query.on_conflict_do_update(
            index_elements=["id"],
            set_={"status": "DONE", "result": data, "updated": func.now()},
            where=tasks.c.status != "DONE",
        )
        async with self.engine.begin() as conn:
            await conn.execute(query)

    async def failed(self, key, created, limit):
        from sqlalchemy import case

        failures = tasks.c.failures + 1
        query = insert(tasks).values(
            id=key, created=created, failures=1, status="FAILED" if limit == 1 else "RETRY"
        )
        query = query.on_conflict_do_update(
            index_elements=["id"],
            set_={
                "failures": failures,
                "updated": func.now(),
                "status": case((failures >= limit, "FAILED"), else_="RETRY"),
            },
            where=tasks.c.status != "DONE",
        ).returning(tasks.c.failures)
        async with self.engine.begin() as conn:
            return (await conn.execute(query)).scalar_one_or_none()
