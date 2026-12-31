"""Standalone UTF-8 report and export of default-start accounts and fills."""
import csv
import json

from .m1_ea_scenarios import MODES, NAME
from .m1_fixed_clock import OUTPUT, read


TITLES = dict(base="冻结基准", trend="Aura 思路", grid="女皇 · 波动间距",
              tight="女皇 · 窄间距", basket="飞手 · 单仓")
STATUS = dict(target_reached="通过", failed_timeout="超时", pending="未结束")
NOTES = dict(
    base="原组合按已有价格结构、时段、止损重试和亏损防守执行。完全保留基准信号。",
    trend="收盘折返满一个 H1 平均真实波幅确认拐点。伦敦当地 08 时已有的拐点被突破、顺 H1 均线方向突破、抬高低点或压低高点后的确认、影线假突破依次优先。四类止损距离分别为 1、1、2、0.5 倍波幅，扣费浮盈到同等距离后下一开盘退出。",
    grid="以前一有效日收盘为中心，按日初已完成 H1 的平均真实波幅划五层。向外跨层后反向入场，止损两格，向有利方向净走一格分六档退出。只持一单，未测试同时挂多层仓位。",
    tight="与波动间距版共用入场和止损，按扣费后每盎司再赚 0.10 美元逐档兑现，共六档。这是对点值的假设。两种间距均按 3、3、4、3、3、4 盎司分配，跳档合并成交。",
    basket="价格从上次确认点走半个 H1 波幅后反向入场。只用纸面 1、1、2、2、3 份计算回本线，额外计一对假设对冲单的成本。纸面合计赚到半步后下一开盘退出，实仓按五步止损。没有实际加仓或锁仓。")


def export():
    books, summary, audit, checks, logs, events = (read(NAME+k) for k in
        ("books", "summary", "audit", "checks", "trades", "events"))
    payload = {}
    with (OUTPUT/(NAME+"accounts.csv")).open("w", encoding="utf-8-sig", newline="") as af, (
            OUTPUT/(NAME+"fills.csv")).open("w", encoding="utf-8-sig", newline="") as ff:
        accounts, trades = csv.writer(af), csv.writer(ff)
        accounts.writerow(["模拟方案", "户号", "起始UTC", "结束UTC", "状态", "开仓日", "净利USD",
                           "峰谷回撤USD", "UTC最大日亏USD", "最低权益USD", "持仓笔数"])
        trades.writerow(["模拟方案", "户号", "信号", "入场UTC", "离场UTC", "方向", "初始盎司",
                         "入场价", "初始止损", "最终平仓价", "最后平仓盎司", "净利USD", "余额USD",
                         "分段退出 UTC / 盎司 / 价格 / 净利USD"])
        for m in MODES:
            key = m+"-0-0"
            b, s, a = books[key], summary[key], audit[m]
            rows, cursor = [], 0
            for n, (r, count) in enumerate(zip(b[0], b[1], strict=True), 1):
                group = logs[m][cursor:cursor+r[7]]
                cursor += r[7]
                if sum(t["pnl"] for t in group) != r[3]:
                    return None
                row = [n, r[0], r[1], STATUS[r[2]], count, *(x/100 for x in r[3:7]), r[7]]
                accounts.writerow([TITLES[m], *row])
                rows.append(row)
                for t in group:
                    start = t["entry"]
                    label = "补日" if t["ounces"] == 1 else "原单"
                    if label == "原单" and m != "base":
                        p = events[start[:10]]["plans"][m]
                        label = (p["regular"].get(start) or p["guard"][start])[0]
                    legs = " | ".join(f"{ts} / {oz} / {px/100:.2f} / {net/100:.2f}"
                                      for ts, oz, px, net in t.get("reductions", ()))
                    trades.writerow([TITLES[m], n, label, start, t["exit"], "多" if t["side"] > 0 else "空",
                                     t["ounces"], t["price"]/100, t["stop"]/100 if t["stop"] else "",
                                     t["fill"]/100, t.get("remaining", t["ounces"]),
                                     t["pnl"]/100, t["balance"]/100, legs])
            if cursor != len(logs[m]):
                return None
            stress = [summary[f"{m}-0-{c}"] for c in (20, 40)]
            offsets = checks["sensitivity"][m]["0"]["passes"]
            total = 0
            curve = []
            for net in b[-1].values():
                total += net
                curve.append(total/100)
            payload[m] = dict(title=TITLES[m], note=NOTES[m], rows=rows, curve=curve, stats=s,
                              audit=a, starts=[min(offsets), max(offsets)], windows=checks["windows"][m],
                              stress=[f'{v["passed"]}/{v["ended"]}' for v in stress])
    path = OUTPUT/(NAME+"report.html")
    path.write_text(PAGE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")
    return path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金 M1 · 连续账户验证</title>
<style>
*{box-sizing:border-box}body{background:#f4f5f2;color:#162e35;font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1220px;margin:auto;padding:30px 22px}header{padding:26px 30px;background:#12323b;color:white;border-radius:16px}
h1{font-size:clamp(24px,4vw,36px);line-height:1.25;margin:8px 0}h2{font-size:20px;margin:0 0 12px}p{margin:8px 0}
header small{color:#e8c987;letter-spacing:2px}section{background:white;padding:22px;border-radius:14px;margin:16px 0}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:10px;border-bottom:1px solid #e5e9e7}th{color:#4c6467;background:#edf2f1}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}tr.active{background:#e5f6ef}
.note,small{font-size:13px;color:#52686a}.bad{color:#a23c31}.good{color:#006b55}svg{width:100%;display:block}
button,select{font:inherit;border:1px solid #d4dfdb;border-radius:7px;background:white;padding:6px 12px;margin:3px;cursor:pointer}
button.active{background:#006a5a;color:white}#ledger{max-height:390px}#ledger th{position:sticky;top:0}
@media(max-width:650px){main{padding:12px}header,section{padding:15px}td,th{padding:8px}}
@media print{#ledger{max-height:none}main{padding:0}table{font-size:10px}section{padding:4px}td,th{padding:5px}header{color:#12323b;background:white}}
</style>
<main><header><small>XAUUSD　/　项目 FTMO 模拟　/　2025.01.07 — 2026.12.29</small>
<h1>黄金策略连续账户验证</h1>
<p>511 个交易日 · 每户 100,000 美元 · 14 个自然日净赚 10,000 美元 · 至少 4 个布拉格开仓日</p>
<p>三款 EA 均为按公开思路自定的单仓模拟版。未运行原版程序，不能用此报告推断原版通过率。</p></header>
<section><h2>01　通过情况与逐笔表现</h2><p id="conclusion"></p><div id="main" class="scroll"></div>
<p class="note">累计净利包括未结束尾户，通过率和亏损户只统计已结束账户。每次开仓至全部退出合计为一笔。胜率和盈利因子均扣除交易成本、排除补日单。盈利因子为盈利总额除以亏损总额的绝对值。</p></section>
<section><h2>02　风险与额外成本</h2><div id="risk" class="scroll"></div>
<p class="note">金额单位为美元。日亏按布拉格午夜复核，包括可见报价下的浮亏。日亏上限 5,000，权益底线 90,000。断档中价格未知。起点范围为平移 0 至 13 天后的通过户数。额外成本按每 20 盎司往返增加 4 或 8 美元。窗口为 503 个起点的达标数与事后互不重叠次数。</p></section>
<section><h2>03　选择模拟方案查看账户</h2><div id="tabs"></div><p id="explain"></p><p id="quality" class="note"></p>
<p class="note">累计已结净利（美元）　<span class="good">━━ 所选方案</span>　┄┄ 冻结基准　｜　换户时累计额不清零，曲线不能用于计算单户回撤。</p>
<svg viewBox="0 0 980 222" id="curve" role="img" aria-label="逐日累计净利对比"></svg>
<label>账户状态 <select id="filter"><option>全部</option><option>通过</option><option>超时</option><option>未结束</option></select></label>
<div id="ledger" class="scroll"></div></section>
<section><h2>04　复核口径</h2>
<p>使用项目内 M1、H1、D1，最早从 2024-12-30 预热。高周期只用已收盘数据。波幅取最近 14 个已完成 H1 真实波幅的简单平均，方向参考 H1 收盘与 20 期指数均线。信号收盘后下一开盘成交，硬止损优先，日内强平。</p>
<p>单仓 0.2 手。点差每盎司至少 0.20 美元，单边滑点 0.10 美元，往返佣金共 4 美元，分段按数量比例收取。提前触标后如需补日用 0.01 手。账本日期为 UTC，逐户表内日亏按 UTC 报价日记录，风险表另按布拉格午夜复核。</p>
<p>该历史区间多次用于研究。2025-10-23 20:08 至 22:07 UTC 有跨布拉格午夜的报价断档，持仓经过这段时间的方案无法确认断档内是否触线。未公开的 EA 参数、原版的加仓和对冲都会改变结果。本报告采用项目考核口径，未核验实时官方条款。</p></section></main>
<script>
const data=__PAYLOAD__, ids=Object.keys(data), el=id=>document.getElementById(id);
const money=n=>Number(n).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const best=ids.reduce((a,b)=>data[a].stats.passed>=data[b].stats.passed?a:b);
el('conclusion').textContent='默认起点通过户数最多的是'+data[best].title+'，通过 '+data[best].stats.passed+' 户。女皇窄间距版的常规单胜率为 '+(100*data.tight.audit.won/data.tight.audit.orders).toFixed(2)+'%，每笔盈利单平均赚 '+money(data.tight.audit.gross/100/data.tight.audit.won)+' 美元，每笔亏损单平均亏 '+money(data.tight.audit.lost/100/(data.tight.audit.orders-data.tight.audit.won))+' 美元。';
function table(id,cols,rows){el(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
table('main',['方案','通过 / 结束','通过率','净亏户','盈利超时','累计净利','常规笔数','胜率','盈利因子'],ids.map(id=>{
const {title,stats:s,audit:a}=data[id];return [title,s.passed+' / '+s.ended,(s.passed/s.ended*100).toFixed(2)+'%',s.losses,s.positive_timeouts,
'<b class="'+(s.net<0?'bad':'good')+'">'+money(s.net/100)+'</b>',a.orders,(100*a.won/a.orders).toFixed(2)+'%',a.pf.toFixed(3)]}));
table('risk',['方案','最大日亏','峰谷回撤','最低权益','尾户','持仓缺口','起点范围','加 $4','加 $8','窗口'],ids.map(id=>{
const x=data[id],s=x.stats;return [x.title,...[s.daily,s.drawdown,s.minimum,s.tail].map(n=>money(n/100)),s.gaps,x.starts.join('–'),...x.stress,x.windows.slice(1).join('/')]}));
let selected='base';
function show(id){selected=id;const x=data[id];el('explain').textContent=x.note;
el('quality').textContent='实际分段减仓 '+x.audit.partial+' 笔，补日 '+x.audit.micro+' 笔，风险预算拦截 '+x.stats.skipped.length+' 次。扣除相对基准最有利的五天后，累计净利差额为 '+money(x.stats.ex_top5/100)+' 美元。';
el('tabs').innerHTML=ids.map(i=>'<button data-id="'+i+'" class="'+(id==i?'active':'')+'">'+data[i].title+'</button>').join('');
document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.id));
for(const t of ['main','risk'])el(t).querySelectorAll('tbody tr').forEach((r,i)=>r.classList.toggle('active',ids[i]===id));
const a=[0,...x.curve],b=[0,...data.base.curve],lo=Math.min(...a,...b),hi=Math.max(...a,...b);
const y=v=>180-160*(v-lo)/(hi-lo||1),line=(v,c,d)=>'<polyline fill="none" points="'+v.map((n,i)=>(105+855*i/(v.length-1))+','+y(n)).join(' ')+'" stroke="'+c+'" stroke-width="2.4" stroke-dasharray="'+d+'"/>';
el('curve').innerHTML=Array.from({length:5},(_,i)=>{let n=lo+(hi-lo)*i/4;return '<path stroke="#dde6e3" d="M105 '+y(n)+'h855"/><text x="96" text-anchor="end" y="'+(y(n)+5)+'">'+Math.round(n).toLocaleString('en-US')+'</text>'}).join('')+line(b,'#87999b','5 4')+line(a,'#007e67','none')+'<text x="105" y="211">2025-01</text><text x="960" y="211" text-anchor="end">2026-12</text>';
const rows=x.rows.filter(r=>el('filter').value==='全部'||r[3]===el('filter').value);
table('ledger',['户号','起始','结束','状态','开仓日','已结净利','峰谷回撤','日亏 UTC','最低权益','笔数'],rows.map(r=>[r[0],r[1].slice(0,10),r[2].slice(0,10),r[3],r[4],...r.slice(5,9).map(money),r[9]]));
if(!rows.length)el('ledger').innerHTML+='<p>该方案没有符合条件的账户。</p>'}
el('filter').onchange=()=>show(selected);show(selected);
</script></html>"""


if __name__ == "__main__":
    print(export())
