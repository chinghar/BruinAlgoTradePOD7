"""Rarely used daily trade-and-quote measures per stock, 2004-2012, joined to CRSP. One file per year."""
import sys; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/micro')
C="""cprc csize oprc osize mid_1pm mid_4pm mid_after_open nbbqty_4pm nboqty_4pm nbbqty_1pm nboqty_1pm price_low_m price_high_m vw_price_m avg_price_m total_dollar_m total_n_trades_m vw_price_b total_dollar_b total_n_trades_b vw_price_a total_dollar_a total_n_trades_a
n_outside_nbbo_trade n_iso_trade iso_dollar buy_dv_lr sell_dv_lr buynumtrades_lr sellnumtrades_lr vwavg_buy_price_lr vwavg_sell_price_lr buy_dv_tick sell_dv_tick quotedspread_percent_tw bestofrdepth_dollar_tw bestbiddepth_dollar_tw effectivespread_percent_dw percentrealizedspread_lr_dw percentpriceimpact_lr_dw
ivol_t ivol_q tsignsqrtdvol1 hindex var_ratio1 var_ratio3 var_ratio5 buy_dv_retail sell_dv_retail buy_dv_inst20k sell_dv_inst20k buy_dv_inst50k sell_dv_inst50k avg_buy_price_retail avg_sell_price_retail avg_buy_price_inst50k avg_sell_price_inst50k oddlot_vol n_oddlot_trade total_vol_m""".split()
def one(y):
    f=R/f"{y}.parquet"
    if f.exists(): return y,'have'
    c=con(); d=pd.read_sql(f"select date, sym_root sym, {', '.join(f'{x}::real {x}' for x in C)} from taqm_{y}.wrds_iid_{y} where total_dollar_m>2e7 and sym_suffix is null and nbb_4pm>0 and nbo_4pm>nbb_4pm",c,parse_dates=["date"])
    n=pd.read_sql(f"select permno,namedt,nameendt,ticker,exchcd from crsp.dsenames where namedt<='{y}-12-31' and nameendt>='{y}-01-01' and ticker is not null and shrcd in (10,11) and exchcd in (1,2,3)",c,parse_dates=["namedt","nameendt"]); c.close()
    d=d.merge(n,left_on="sym",right_on="ticker"); d=d[(d.date>=d.namedt)&(d.date<=d.nameendt)].drop(columns=["namedt","nameendt","ticker","sym"]).drop_duplicates(["date","permno"],keep=False); f.parent.mkdir(exist_ok=True); d.to_parquet(f); return y,len(d),d.permno.nunique()
with ThreadPoolExecutor(3) as ex:
    for r in ex.map(one,range(int(sys.argv[1]),int(sys.argv[2])+1)): print(*r,flush=True)
