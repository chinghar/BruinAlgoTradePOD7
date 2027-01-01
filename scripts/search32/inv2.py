"""Second inventory: structure and span of the unused libraries that answered."""
import sys; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd
pd.set_option("display.width", 250, "display.max_colwidth", 45, "display.max_columns", 40)
c = connect().connection.connection; cur = c.cursor(); cur.execute("set statement_timeout=25000"); c.commit()
def g(s, n=1500):
    try: print(pd.read_sql(s, c).to_string()[:n])
    except Exception as e: c.rollback(); cur.execute("set statement_timeout=25000"); c.commit(); print("ERR", str(e)[:120])
for t in sys.argv[1].split(","):
    l, n = t.split("."); print("##", t, "|", " ".join(pd.read_sql(f"select column_name from information_schema.columns where table_schema='{l}' and table_name='{n}' order by ordinal_position", c).column_name)); g(f"select * from {t} limit 1", 900)
for q in sys.argv[2:]: print(">>", q[:110]); g(q)
