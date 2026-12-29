"""SQLite: tasks, and questions waiting for a document that answers them."""
import sqlite3
import threading
from . import config


class Store:
    def __init__(self, path=None):
        path = path or config.DATA / "app.db"
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.run("CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, user TEXT, text TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.run("CREATE TABLE IF NOT EXISTS waiting(id INTEGER PRIMARY KEY, user TEXT, question TEXT, query TEXT, answer TEXT, source TEXT, seen INTEGER DEFAULT 0)")

    def run(self, sql, args=()):
        with self.lock, self.db:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def add_task(self, user, text):
        self.run("INSERT INTO tasks(user,text) VALUES(?,?)", (user, text[:500]))

    def tasks(self, user):
        return self.run("SELECT id,text FROM tasks WHERE user=? ORDER BY id DESC LIMIT 50", (user,))

    def delete_task(self, user, task_id):
        self.run("DELETE FROM tasks WHERE user=? AND id=?", (user, task_id))

    def wait(self, user, question, query):
        if not self.run("SELECT 1 FROM waiting WHERE user=? AND question=? AND answer IS NULL", (user, question)):
            self.run("INSERT INTO waiting(user,question,query) VALUES(?,?,?)", (user, question, query))

    def waiting(self):
        return self.run("SELECT * FROM waiting WHERE answer IS NULL ORDER BY id DESC LIMIT 30")

    def resolve(self, row_id, answer, source):
        self.run("UPDATE waiting SET answer=?, source=? WHERE id=?", (answer, source, row_id))

    def updates(self, user):
        rows = self.run("SELECT id,question,answer,source FROM waiting WHERE user=? AND answer IS NOT NULL AND seen=0", (user,))
        for r in rows:
            self.run("UPDATE waiting SET seen=1 WHERE id=?", (r["id"],))
        return rows
