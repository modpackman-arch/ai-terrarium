"""Synchronous SQLite writes shared by the run, memory and replay stores."""

from contextlib import contextmanager
from functools import wraps


@contextmanager
def transaction(db):
    """Commit once at the outside and isolate recoverable failures inside it.

    SQLite connection context managers would commit the outer transaction on
    every inner exit. Never await while holding this shared connection open.
    """
    if not db.in_transaction:
        with db:
            db.execute("BEGIN")
            yield
        return
    # SQLite resolves repeated savepoint names to the innermost active one.
    db.execute("SAVEPOINT nested_write")
    try:
        yield
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK TO nested_write")
            db.execute("RELEASE nested_write")
        raise
    else:
        db.execute("RELEASE nested_write")


def transactional(method):
    @wraps(method)
    def write(self, *args, **kwargs):
        with transaction(self.db):
            return method(self, *args, **kwargs)

    return write
