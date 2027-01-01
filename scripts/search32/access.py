import sys; sys.path.insert(0,'scratch')
from q import *
from concurrent.futures import ThreadPoolExecutor
S="etfg etfg_constituents etfg_fund_flow etfg_analytics markit msrb msrb_all csmar wind rpna shortvol shortint revelio_common revelio_layoffs revelio_sentiment revelio_job_postings factset_revere_supply_chain factset_revere_common revere cboe cboe_all midas tass hfr hfr_academic_live cisdm optionm_europe optionm_all trace_enhanced trace_standard trace contrib_liquidity_taq contrib_general contrib_global_factor contrib estimize infraclr phlx tfn crspm crsp_q_mutualfunds wrdsmf trown tr_mutualfunds macrofin_comm_trade macrofin doe frb trdstrm tr_common trcommon djones issm block lc dealscan fisd wrdsapps_eushort wrdsapps_patents wrdsapps_link_supplychain wrdsinsd wrdsapps_windices mfl mpsych comscore iri ims ciq comp_global_daily comp_na_daily_all pacap lspd otc_endofday sprat niq zacks tr_ibes ibeskpi calcbnch gmi compsnap comp_urq wrdssec_midas wrdssec_common bank_all trdandb tr_da sdc pitchbk audit ravenpack_trial reprisk kld msfanly msfinst cusipm preqin altrata trws twoiq wte rstat totalq_all snlsamp risk bvd spre".split()
def chk(s):
    try:
        c=con(); t=q(f"select table_name from information_schema.tables where table_schema='{s}' order by 1",c).table_name.tolist()
    except Exception as e: return s,'ERR '+str(e)[:60],[]
    good=[];bad=None
    for x in (t if len(t)<14 else t[:3]+t[len(t)//3:len(t)//3+4]+t[len(t)//2:len(t)//2+4]+t[-3:]):
        try: q(f'select * from {s}."{x}" limit 1',c); good.append(x)
        except Exception as e: c.rollback(); bad=str(e).split('\n')[0][:70]
    c.close(); return s,f"{len(good)} of sample readable, {len(t)} tables"+('' if good else ' | '+str(bad)),good[:8]
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(chk,S): print(*r,flush=True)
