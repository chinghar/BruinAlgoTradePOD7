"""Which unused WRDS libraries really answer? One row from the biggest tables of each; prints row counts as the server estimates them."""
import sys; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd
c = connect().connection.connection; cur = c.cursor(); cur.execute("set statement_timeout=6000"); c.commit()
L = sys.argv[1].split(",")
for lib in L:
    t = pd.read_sql(f"""select c.relname t, c.relkind k, c.reltuples::bigint n from pg_class c join pg_namespace n on n.oid=c.relnamespace where n.nspname='{lib}' and c.relkind in ('r','v','m','p','f') and has_table_privilege(c.oid,'SELECT') order by c.reltuples desc, c.relname""", c)
    ok, bad = [], {}
    for x in t.itertuples():
        if len(ok) + sum(bad.values()) >= 14: break
        try: cur.execute(f'select * from "{lib}"."{x.t}" limit 1'); r = cur.fetchall(); ok.append(f"{x.t}({x.n if x.n > 0 else x.k}{'' if r else ' EMPTY'})")
        except Exception as e: c.rollback(); cur.execute("set statement_timeout=6000"); c.commit(); m = str(e).split("\n")[0][:60]; bad[m] = bad.get(m, 0) + 1
    print(f"## {lib} ({len(t)}): {' '.join(ok) or '-'} | refused {bad}", flush=True)
