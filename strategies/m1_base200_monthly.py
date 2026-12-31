"""Monthly attribution of the unchanged 2% serial account replay, in cents."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import INITIAL, local
from .m1_ea_sizing import NAME
from .m1_ea_sizing_audit import check
from .m1_fixed_clock import OUTPUT, read
from .m1_market import get_day


OUT = "base200_recent_monthly"
KEY = "base200-0-0"


def month_rows():
    source = read(NAME+"base_books")
    accounts, _, _, _, _, days = source[KEY]
    stats = read(NAME+"base_stats")[KEY]
    logs = read(NAME+"base_logs")["base200"]
    if read("ea_opposite_recent_base_books")[KEY] != source[KEY]:
        return None
    offsets = read("quote_index")["days"]
    labels = {"target_reached":"通过", "failed_timeout":"超时", "pending":"尾户",
              "failed_daily":"日亏超限", "failed_total":"总亏超限"}
    timeline = {d:dict(day=d, net=v, trades=0, micro=0, daily=0, low=None, dd=0, wins=0, gaps=0)
                for d, v in days.items()}
    by_day, pieces, details = Counter(), Counter(), defaultdict(list)
    opening, worst, highest = {}, Counter(), {}
    cursor = 0
    quote_day = None
    for number, account in enumerate(accounts, 1):
        begin, end, status, pnl, drawdown, _, minimum, count = account
        cash = peak = bottom = INITIAL
        drop = 0
        for t in logs[cursor:cursor+count]:
            d = t["exit"][:10]
            month = d[:7]
            if t["entry"][:10] != d or t["account"] != begin or not begin <= t["entry"] <= t["exit"] <= end:
                return None
            if quote_day != d:
                day = get_day(d, offsets)
                loc = {stamp:i for i, stamp in enumerate(day.q.stamps)}
                quote_day = d
            found = check(day, loc, t, cash)
            if found is None:
                return None
            high, low, realized = found
            i, j = loc[t["entry"]], loc[t["exit"]]
            key = number, month
            line = timeline[d]
            line["low"] = min(line["low"] if line["low"] is not None else cash, int(low.min()))
            line["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            path = np.maximum.accumulate(np.r_[highest.get(key, cash), high])[1:]
            highest[key] = int(path[-1])
            line["dd"] = max(line["dd"], int((path-low).max()))
            full = np.maximum.accumulate(np.r_[peak, high])[1:]
            peak, drop = int(full[-1]), max(drop, int((full-low).max()))
            bottom = min(bottom, int(low.min()))
            # A Prague day starts from the settled balance, even across a quote hole.
            stamp = local(t["entry"])
            base = opening.setdefault((number, stamp), cash)
            if stamp != local(t["exit"]):
                k = next(a for a in range(1, len(low)) if local(day.q.stamps[i+a]) != stamp)
                line["daily"] = max(line["daily"], base-int(low[:k].min()))
                base = opening.setdefault((number, local(t["exit"])), int(realized[k]))
                low = low[k:]
            line["daily"] = max(line["daily"], base-int(low.min()))
            worst[number] = max(worst[number], line["daily"])
            if t["label"] == "micro":
                line["micro"] += 1
            else:
                line["trades"] += 1
                line["wins"] += int(t["pnl"] > 0)
            cash = t["balance"]
            pieces[key] += t["pnl"]
            by_day[d] += t["pnl"]
        cursor += count
        if (cash-INITIAL, drop, bottom) != (pnl, drawdown, minimum):
            return None
        for m in sorted({begin[:7], end[:7]} | {k[1] for k in pieces if k[0] == number}):
            details[m].append([number, begin[:10], end[:10], labels[status], pieces[number,m], pnl,
                               end[:7] == m and status != "pending"])
    if (cursor != len(logs) or any(by_day[d] != v for d, v in days.items())
            or max(worst.values()) != stats["daily"]):
        return None
    variants = {k:Counter() for k in source if k.startswith("base200-")}
    for k, values in variants.items():
        for d, v in source[k][-1].items():
            values[d[:7]] += v
    rows = []
    for m in sorted({d[:7] for d in days}):
        daily = [r for d,r in timeline.items() if d.startswith(m)]
        done = [a for a in details[m] if a[-1]]
        row = {k:sum(r[k] for r in daily) for k in ("net","trades","wins","micro","gaps")}
        row.update(month=m, sessions=len(daily), passed=sum(a[3]=="通过" for a in done),
                   ended=len(done), losses=sum(a[5]<0 for a in done),
                   positive_timeouts=sum(a[3]=="超时" and a[5]>0 for a in done),
                   low=min(r["low"] for r in daily if r["low"] is not None),
                   daily=max(r["daily"] for r in daily), dd=max(r["dd"] for r in daily),
                   positive=sum(v[m]>0 for v in variants.values()),
                   cost20=variants["base200-0-20"][m], cost40=variants["base200-0-40"][m],
                   accounts=details[m], days=daily)
        if row["net"] != sum(a[4] for a in details[m]):
            return None
        rows.append(row)
    if (len(variants) != 42 or min(r["low"] for r in rows) != stats["minimum"]
            or any(sum(r[k] for r in rows) != stats[k] for k in
                   ("passed","ended","losses","net","micro","gaps","positive_timeouts"))):
        return None
    return rows


def report():
    rows = month_rows()
    if not rows:
        return None
    with (OUTPUT/(OUT+".csv")).open("w", newline="", encoding="utf-8-sig") as fp:
        out = csv.writer(fp)
        out.writerow(["月份","报价日","常规笔数","常规胜率","补日笔数","通过户","结束户","通过率",
                      "净亏户","盈利超时户","交易月净利","最大日亏","户内月回撤","最低权益","报价缺口",
                      "另付0.20美元每盎司净利","另付0.40美元每盎司净利","42组中盈利组数"])
        for r in rows:
            out.writerow([r["month"],r["sessions"],r["trades"],f'{r["wins"]/r["trades"]:.2%}',r["micro"],
                          r["passed"],r["ended"],f'{r["passed"]/r["ended"]:.2%}' if r["ended"] else "",
                          r["losses"],r["positive_timeouts"],*(f'{r[k]/100:.2f}' for k in
                          ("net","daily","dd","low")),r["gaps"],r["cost20"]/100,r["cost40"]/100,r["positive"]])
    path = OUTPUT/(OUT+".html")
    path.write_text(PAGE.replace("__ROWS__", json.dumps(rows, ensure_ascii=False)),encoding="utf-8")
    return path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金原策略 · 每笔风险 2% 月度回测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#1d1f21;color:#edf0f2;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto}section,header{padding:24px 28px}section{border-top:1px solid #43464b}
h1,h2{margin:0 0 8px;font-size:23px}h2{font-size:19px}p{margin:6px 0 14px}.note{color:#bfc6cb;font-size:14px;margin:12px 0 0}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px 12px;border:1px solid #42464b;text-align:right}th{background:#282b2f}td:first-child,th:first-child{text-align:left}
.pos{color:#72ddbd}.neg{color:#ff998f}tfoot td{font-weight:bold;background:#2a2e30}#summary table{font-size:16px}
#summary td,#summary th{height:42px}button,select{font:inherit;border:1px solid #62676c;border-radius:5px;background:#272a2d;color:white;padding:5px 10px;margin:0 6px 12px 0;cursor:pointer}
#months tbody tr{cursor:pointer}#months tbody tr:hover{background:#30383a}#months .active,button.active{background:#25504c}
@media(max-width:650px){header,section{padding:14px}body{font-size:14px}h1{font-size:20px}}
</style><main><header><h1>FTMO 连续账户月报 · 我们的策略每笔风险 2%</h1>
<p>黄金 XAUUSD　｜　2025 年 1 月 7 日至 2026 年 12 月 29 日　｜　每户 100,000 美元　｜　考核期 14 个自然日</p>
<div class="scroll" id="summary"></div>
<p class="note">净利按 UTC 平仓月统计，包含尾户和补日交易。通过与结束户数按账户结束月统计。金额均为美元，首尾月数据不完整。</p></header>
<section><h2>月度交易和风险</h2><div id="switch"></div>
<div class="scroll" id="months"></div><p class="note">点选月份查看账户和每日明细。常规胜率不含 0.01 手补日。月内回撤按每户当月权益峰谷计算，换户和跨月时重新起算。最大日亏以布拉格日初余额为基准，包含浮亏。42 组包含 14 个起点和 3 档费用，使用同一段行情。</p></section>
<section><h2>账户分月明细　<select id="month"></select></h2><div id="accounts" class="scroll"></div>
<p class="note">当月贡献计入所选月的净利，整户净利跨月显示。每户只在结束月统计一次通过或超时，尾户尚未计入结束户数。</p></section>
<section><h2 id="dayTitle"></h2><div id="daily" class="scroll"></div>
<p class="note">本地历史模拟，每笔风险按已结余额和止损距离计算。14 个自然日内需已结净利 10,000 美元且有至少 4 个布拉格开仓日。日亏上限 5,000 美元，权益下限 90,000 美元。账户净利加总不代表单账户复利。2025 年 10 月 23 日有报价缺口跨布拉格午夜，缺口内浮亏不可核实。</p></section>
</main><script>
const rows=__ROWS__, el=id=>document.getElementById(id);
const money=x=>(x/100).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}),net=x=>'<span class="'+(x<0?'neg':x>0?'pos':'')+'">'+(x>0?'+':'')+money(x)+'</span>';
const frac=r=>r.passed+'/'+r.ended,rate=(x,y)=>y?(100*x/y).toFixed(1)+'%':'—';
function line(v,tag='td'){return '<tr>'+v.map(a=>'<'+tag+'>'+a+'</'+tag+'>').join('')+'</tr>'}
function table(id,h,body,total){el(id).innerHTML='<table><thead>'+line(h,'th')+'</thead><tbody>'+body.map(v=>line(v)).join('')+'</tbody>'+(total?'<tfoot>'+line(total)+'</tfoot>':'')+'</table>'}
const year=y=>rows.filter(r=>r.month.startsWith(y)),sum=(a,k)=>a.reduce((v,r)=>v+r[k],0);
const cells=r=>[frac(r),rate(r.passed,r.ended),net(r.net)],annual=y=>cells(Object.fromEntries(['passed','ended','net'].map(k=>[k,sum(year(y),k)])));
table('summary',['月','2025 通过/结束','通过率','2025 净利','2026 通过/结束','通过率','2026 净利'],year('2025').map((x,i)=>[i+1+' 月',...cells(x),...cells(year('2026')[i])]),['全年样本',...annual('2025'),...annual('2026')]);
let tab=0;
el('month').innerHTML=rows.map(r=>'<option>'+r.month+'</option>').join('');
el('month').value=rows.at(-1).month;
function render(){
const chosen=el('month').value, r=rows.find(v=>v.month===chosen);
el('switch').innerHTML=['交易与考核','浮亏与回撤','费用与起点'].map((v,i)=>'<button class="'+(i===tab?'active':'')+'">'+v+'</button>').join('');
el('switch').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{tab=i;render()});
const heads=[['报价日','常规笔数','常规胜率','补日笔数','通过/结束','净亏户','盈利超时户'],['最大日亏','月内回撤','最低权益','距底线余量','持仓缺口'],['每盎司另付 0.20','每盎司另付 0.40','盈利组合数']];
table('months',['月份','净利',...heads[tab]],rows.map(x=>[x.month,net(x.net),...[
[x.sessions,x.trades,rate(x.wins,x.trades),x.micro,frac(x),x.losses,x.positive_timeouts],
[money(x.daily),money(x.dd),money(x.low),money(x.low-9000000),x.gaps],
[net(x.cost20),net(x.cost40),x.positive+' / 42']][tab]]));
el('months').querySelectorAll('tbody tr').forEach((tr,i)=>{tr.classList.toggle('active',rows[i].month===chosen);tr.onclick=()=>{el('month').value=rows[i].month;render();el('accounts').parentNode.scrollIntoView({block:'start'})}});
table('accounts',['户号','开户日期','结束或截止日','最终状态','当月贡献','整户净利','计入本月结束'],r.accounts.map(a=>[...a.slice(0,4),net(a[4]),net(a[5]),a[6]?'是':'否']));
el('dayTitle').textContent=chosen+' 每日成交与权益';
table('daily',['日期 UTC','常规笔数','补日笔数','净利','最大日亏','最低权益','持仓缺口'],r.days.map(d=>[d.day,d.trades,d.micro,net(d.net),money(d.daily),d.low===null?'—':money(d.low),d.gaps]))}
el('month').onchange=render;render();
</script></html>"""


if __name__ == "__main__":
    print(report())
