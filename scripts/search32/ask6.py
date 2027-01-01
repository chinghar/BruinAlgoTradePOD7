import sys; sys.path[:0] = ["src"]; from netspec.edge import quake_eu as eu
print(eu.ask("select table_name t from information_schema.tables where table_schema = 'optionm' and table_name like 'opprcd202%' order by 1").t.tolist()); print(eu.ask("select max(date) d, count(distinct date) n from optionm.opprcd2025 where date >= '2025-07-01'").to_string())
print(eu.ask("select max(anndats) d, count(*) n from ibes.act_epsus where anndats >= '2025-01-01' and pdicity = 'QTR' and measure = 'EPS'").to_string())
