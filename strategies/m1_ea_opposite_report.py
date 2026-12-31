"""Local original-vs-opposite comparison and checked account/fill exports."""
import json

from .m1_ea_opposite import OUT
from .m1_ea_sizing import COSTS
from .m1_ea_sizing_audit import load
from .m1_ea_sizing_report import export, title
from .m1_fixed_clock import OUTPUT, read
from .m1_recover31 import paired


MAIN = ("fixed", "base50", "base100", "base200", "trend100", "trend200",
        "grid200", "tight200", "basket5", "basket10", "basket20")


def label(m):
    if m == "fixed":
        return "我们固定 0.2 手"
    text = title(m)
    if m.startswith("base"):
        return text.replace("原策略 · ", "我们风险 ")
    return text.replace("女皇波动", "女皇波动网格").replace("女皇窄距", "女皇窄距网格").replace(
        " · 起始 ", "反向初始 ").replace(" · ", "反向 ")


def render():
    stats, books, logs = (load(tag, OUT) for tag in ("stats", "books", "logs"))
    previous, ledgers = load("stats"), load("books")
    rows = export(OUT, stats, books, logs, read(OUT+"audit"), {}, label)
    for m, x in rows.items():
        key = m+"-0-0"
        old, new = previous[key], stats[key]
        x["original"] = [old["passed"], old["ended"], old["net"], old["losses"]]
        x["change"] = paired(ledgers[key][-1], books[key][-1])
        x["primary"] = m in MAIN
        variants = [f"{m}-{i}-{c}" for i in range(14) for c in COSTS]
        x["positive"] = sum(stats[k]["net"] > 0 for k in variants)
        x["better"] = sum(stats[k]["passed"] > previous[k]["passed"] for k in variants)
        x["stress_net"] = [stats[k]["net"] for k in variants[1:3]]
        if x["change"]["delta"] != new["net"]-old["net"]:
            return None
    path = OUTPUT/(OUT+"report.html")
    path.write_text(PAGE.replace("__ROWS__", json.dumps(rows, ensure_ascii=False)), encoding="utf-8")
    return path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FTMO 连续账户回测 · 三款 EA 反向交易</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#f1f1f2;background:#1e1e1f;font:16px/1.5 "Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto}section,header{padding:22px 30px}header{padding-top:30px}
h1,h2{margin:0 0 9px;font-size:22px}h2{font-size:19px}p{margin:0 0 14px}
.note,footer{color:#c6c8cc;font-size:14px;margin-top:12px}section{border-top:1px solid #45474b}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 14px;border:1px solid #44454a;text-align:right}td:first-child,th:first-child{text-align:left}
th{background:#252526}#mainTable table{table-layout:fixed;min-width:950px}
#mainTable td,#mainTable th{height:44px;text-align:left}#mainTable tr.best{background:#292a2c;font-weight:bold}
.scroll{overflow:auto}#details{max-height:435px}#compare,#details{font-size:14px}
#compare tbody tr{cursor:pointer}#compare tr.active{background:#264442}#compare tbody tr:hover{background:#343a3c}
button,select{font:inherit;border:1px solid #606469;background:#262729;color:white;padding:6px 11px;border-radius:5px;margin:0 6px 12px 0;cursor:pointer}
button.active{background:#235952}a{color:#9adcd4;margin-right:18px}#detail{margin:8px 0 14px}
@media(max-width:640px){section,header{padding:14px}h1{font-size:19px}body{font-size:14px}}
</style><main>
<header><h1>FTMO 连续账户回测结果 · 三款 EA 反向交易</h1>
<p>2025 年 1 月 7 日至 2026 年 12 月 29 日，共 511 个黄金交易日。每户初始资金 10 万美元，考核期限为 14 个自然日。</p>
<div id="mainTable" class="scroll"></div>
<footer>我们保留原方向，三款 EA 模拟版将买卖信号对调。净利含未结束尾户，户数与通过率只统计已结束账户。金额按美元四舍五入。</footer></header>
<section><h2>全部 20 个方案</h2>
<p>点击方案查看账户明细。前五行是我们原方向的对照，后十五行是反向模拟。正向列来自上一轮修正后的同档回测。</p>
<div id="buttons"></div><div id="compare" class="scroll"></div>
<p class="note">成本压力按每盎司额外支付 0.20 或 0.40 美元重跑。去五日净利差为扣除对反向最有利的五天后，反向减正向的累计差额。窗口统计仅作诊断。</p>
</section><section><h2 id="heading"></h2><div id="detail"></div>
<label>账户状态　<select id="filter"><option>全部</option><option>通过</option><option>超时</option><option>尾户</option></select></label>
<div id="details" class="scroll"></div>
<p class="note"><a href="ea_opposite_recent_accounts.csv">账户 CSV</a><a href="ea_opposite_recent_trades.csv">交易组 CSV</a><a href="ea_opposite_recent_legs.csv">分笔成交 CSV</a></p></section>
<section><h2>交易方法与限制</h2>
<p>保留触发信号的条件和时点，原买入改卖出，原卖出改买入。止盈、止损、分层、对冲、可用风险和换户按新方向重新判断。不同版本的持仓时间和成交笔数可能不同。</p>
<p>Aura 按每笔风险计算手数。女皇按整组风险计算，把网格和止损以信号收盘价为中心上下翻转，按反向持仓的不利波动分层。飞手仍按余额计算初始手数，依次使用 1、1、2、2、3 份，第二、第四层各加一份反向对冲。</p>
<p>项目模拟要求 14 个自然日内已平仓收益至少 10,000 美元，至少 4 个布拉格开仓日。日亏上限 5,000，权益底线 90,000。逐户列 UTC 日亏，总表另核对布拉格午夜。低于起始余额 2,000 美元及以上仅保留首个常规信号，提前达标用 0.01 手补日。</p>
<p>每盎司最低点差 0.20，单边滑点 0.10，往返佣金 0.20。2025-10-23 的报价缺口跨布拉格午夜，无法确认缺口内权益。未建模保证金和强平比例。仅使用本地假设模拟，未运行原版 EA。多次复用历史数据，结果只适用于本次模拟。</p></section>
</main><script>
const data=__ROWS__,ids=Object.keys(data),el=id=>document.getElementById(id),join=v=>v.join('/');
const usd=(v,d=2)=>(v<0?'−':v>0?'+':'')+Math.abs(v/100).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const money=v=>(v/100).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const pass=s=>s.passed+'/'+s.ended,rate=s=>s.passed?(100*s.passed/s.ended).toFixed(2)+'%':'0%';
function table(id,heads,rows){el(id).innerHTML='<table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const main=ids.filter(m=>data[m].primary);
table('mainTable',['策略','通过户数','通过率','净亏户数','累计净利（美元）'],main.map(m=>{const x=data[m],s=x.stats;return [x.label,pass(s),rate(s),s.losses,usd(s.net,0)]}));
el('mainTable').querySelectorAll('tbody tr')[main.indexOf('base200')].classList.add('best');
const tabs=['正反对照','风险与仓位','起点与费用','交易与窗口'];
let tab=0,active='grid200';
function render(){
el('buttons').innerHTML=tabs.map((v,i)=>'<button class="'+(i===tab?'active':'')+'">'+v+'</button>').join('');
el('buttons').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{tab=i;render()});
const hs=[['正向通过','本次通过','净亏户','正向净利','本次净利','净利差','去五日净利差'],['最大日亏','峰谷回撤','最低权益','尾户净利','首单中位数','最大总手','超限户'],['14 起点通过范围','另付 0.20','净利','另付 0.40','净利','盈利组/42','最低权益'],['常规交易组','组胜率','盈利因子','盈利超时户','达标窗口','不重叠','持仓缺口']];
table('compare',['策略',...hs[tab]],ids.map(m=>{const x=data[m],s=x.stats,o=x.original;
return [x.label,...[[join(o.slice(0,2)),pass(s),s.losses,usd(o[2]),usd(s.net),usd(x.change.delta),usd(x.change.ex_top5)],
[money(s.daily),money(s.drawdown),money(s.minimum),usd(s.tail),x.units[1].toFixed(2),money(s.gross),s.violations],
[x.starts.join('–'),join(x.stress[0]),usd(x.stress_net[0]),join(x.stress[1]),usd(x.stress_net[1]),x.positive,money(x.worst)],
[x.audit.groups-s.micro,(100*x.win).toFixed(2)+'%',x.pf.toFixed(3),s.positive_timeouts,s.windows[1],s.windows[2],s.gaps]][tab]]}));
el('compare').querySelectorAll('tbody tr').forEach((r,i)=>{r.classList.toggle('active',ids[i]===active);r.onclick=()=>{active=ids[i];render()}});
const x=data[active],s=x.stats;
el('heading').textContent=x.label+'　·　'+pass(s)+' 户通过';
el('detail').textContent='42 组中累计盈利 '+x.positive+' 组，较正向多通过 '+x.better+' 组。分层 '+x.audit.layered+' 次，对冲 '+x.audit.hedge+' 次，触发预算或最低手数限制 '+x.blocked+' 次，名义仓位超过余额 20 倍 '+x.audit.leverage20+' 次。';
const rows=x.accounts.filter(a=>el('filter').value==='全部'||a[3]===el('filter').value);
table('details',['户号','起始 UTC','结束 UTC','状态','开仓日','净利','峰谷回撤','日亏 UTC','最低权益','交易组'],rows.map(a=>[a[0],a[1].slice(0,16).replace('T',' '),a[2].slice(0,16).replace('T',' '),a[3],a[4],...a.slice(5,9).map(t=>money(t*100)),a[9]]));
if(!rows.length)el('details').innerHTML+='<p>没有符合条件的记录</p>'}
el('filter').onchange=render;render();
</script></html>"""


if __name__ == "__main__":
    print(render())
