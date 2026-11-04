"""Read session event metadata only, never settings or provider credentials."""
import sqlite3
from native_config import BASE

path = BASE / 'agent-runs/round0-author/state/.zcode/cli/db/db.sqlite'
db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
for table in tables:
    if 'event' in table or table in ('sessions', 'session', 'turns', 'turn', 'message', 'part'):
        quoted = '"' + table.replace('"', '""') + '"'
        print(table, [row[1:3] for row in db.execute('PRAGMA table_info(' + quoted + ')')])
print('recent_part_metadata', list(db.execute("SELECT sequence,time_updated,json_extract(data,'$.type'),length(json_extract(data,'$.text')),json_extract(data,'$.state.status'),json_extract(data,'$.tool') FROM part ORDER BY time_updated DESC LIMIT 8")))
