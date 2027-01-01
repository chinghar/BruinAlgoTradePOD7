import os, psycopg2, pandas as pd, warnings; warnings.filterwarnings('ignore')
def con(): return psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu",port=9737,dbname="wrds",user=os.environ["WRDS_USERNAME"],sslmode="require",connect_timeout=30)
def q(s, c=None, **k): return pd.read_sql(s, c or con(), **k)
