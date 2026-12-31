"""Offline comparison of account outcomes, effective lots and stress runs."""
import csv
import json
from statistics import median

from .m1_ea_scenarios import NAME as SINGLE_NAME
from .m1_ea_sizing import COSTS, NAME
from .m1_ea_sizing_audit import load
from .m1_feature_review import OUT
from .m1_fixed_clock import OUTPUT, read


def title(mode):
    if mode == "fixed":
        return "原策略 · 固定 0.2 手"
    if mode.startswith("basket"):
        return "飞手 · 起始 "+f"{int(mode[6:])/100:.2f} 手"
    tag = mode.rstrip("0123456789")
    label = dict(base="原策略", trend="Aura", grid="女皇波动", tight="女皇窄距")[tag]
    return label+" · "+f"{int(mode[len(tag):])/100:g}%"


def feature_rows(stats):
    labels = dict(all="完整策略", no_calendar="关闭月度与近三日转空判断", no_morning="关闭早盘区间方向",
                  no_direction="关闭上述两种方向修正", no_crest="关闭扫低回升后突破",
                  no_center="关闭拐点居中条件", no_three="关闭近三日上涨条件",
                  no_pivot="关闭整条拐点突破分支", no_adjust="关闭入场延迟调整",
                  no_London="关闭伦敦开盘", no_break="关闭经典突破",
                  no_swing="关闭波段捕捉", no_wick="关闭影线反转")
    if not (OUTPUT/(OUT+"results.json")).exists():
        return []
    rows, source = [], read(OUT+"results")["stats"]
    for k, x in source.items():
        if not k.endswith("-0-0"):
            continue
        f, m = k.split("-")[:2]
        diffs = []
        for i in range(14):
            for c in COSTS:
                key = f"{m}-{i}-{c}"
                if any(source["all-"+key][a] != stats[key][a]
                       for a in ("net", "passed", "ended", "daily", "minimum", "drawdown")):
                    return []
                diffs.append(source[f+"-"+key]["passed"]-stats[key]["passed"])
        rows.append([m, labels[f], f"{x['passed']}/{x['ended']}", x["losses"],
                     *(f"{x[a]/100:,.2f}" for a in ("net", "daily", "drawdown", "minimum")),
                     f"{sum(d>0 for d in diffs)} / {diffs.count(0)} / {sum(d<0 for d in diffs)}",
                     f"{x['ex_top5']/100:,.2f}"])
    return rows


def export(name, stats, books, logs, checks, previous, labeler=title):
    payload = {}
    with (OUTPUT/(name+"accounts.csv")).open("w", encoding="utf-8-sig", newline="") as accounts, (
            OUTPUT/(name+"trades.csv")).open("w", encoding="utf-8-sig", newline="") as trades, (
            OUTPUT/(name+"legs.csv")).open("w", encoding="utf-8-sig", newline="") as legs:
        ledger, fills, parts = map(csv.writer, (accounts, trades, legs))
        ledger.writerow(["方案", "户号", "起始UTC", "结束UTC", "状态", "开仓日", "净利美元",
                         "峰谷回撤", "UTC最大日亏", "最低权益", "交易组数"])
        fills.writerow(["方案", "户号", "组号", "信号", "入场UTC", "离场UTC", "首单手数",
                        "最大总手数", "最大净手数", "最低权益", "净利美元", "余额"])
        parts.writerow(["方案", "户号", "组号", "入场UTC", "离场UTC", "方向", "手数",
                        "入场成交价", "离场成交价", "净利美元"])
        for m, rows in logs.items():
            label = labeler(m)
            book = books[m+"-0-0"]
            index, accounts_view = {}, []
            for n, (r, count) in enumerate(zip(book[0], book[1], strict=True), 1):
                index[r[0]] = n
                state = dict(pending="尾户", target_reached="通过", failed_timeout="超时",
                             failed_total="总亏超限", failed_daily="日亏超限")[r[2]]
                entry = [n, r[0], r[1], state, count, *(x/100 for x in r[3:7]), r[7]]
                ledger.writerow([label, *entry])
                accounts_view.append(entry)
            for j, t in enumerate(rows, 1):
                header = [label, index[t["account"]], j]
                fills.writerow([*header, t["label"], t["entry"], t["exit"],
                                *(t[k]/100 for k in ("unit", "gross", "net", "low", "pnl", "balance"))])
                for begin, end, side, qty, px, out, pnl in t["legs"]:
                    parts.writerow([*header, begin, end, "买" if side > 0 else "卖",
                                    qty/100, px/100, out/100, pnl/100])
            regular = [t for t in rows if t["label"] != "micro"]
            units = [t["unit"] for t in regular]
            profit = sum(max(t["pnl"], 0) for t in regular)
            loss = -sum(min(t["pnl"], 0) for t in regular)
            runs = [stats[f"{m}-{i}-{c}"] for i in range(14) for c in COSTS]
            first = runs[0]
            default = [s["passed"] for s in runs[::3]]
            old = previous.get(("base" if m == "fixed" else m.rstrip("0123456789"))+"-0-0")
            payload[m] = dict(label=label, accounts=accounts_view,
                previous=[old["passed"], old["ended"], old["net"]] if old else None,
                breakeven=first["ended"]-first["passed"]-first["losses"]-first["positive_timeouts"],
                midnight=len(first["crossings"]),
                units=[min(units)/100, median(units)/100, max(units)/100],
                win=sum(t["pnl"] > 0 for t in regular)/len(regular), pf=profit/loss,
                stats={k:v for k,v in first.items() if k not in ("skipped", "crossings")},
                blocked=len(first["skipped"]), audit=checks[m], starts=[min(default), max(default)],
                stress=[[s["passed"], s["ended"]] for s in runs[1:3]],
                worst=min(s["minimum"] for s in runs), violations=sum(s["violations"] for s in runs),
                annual=[[sum(a[3] == "通过" for a in accounts_view if a[1].startswith(y)),
                         sum(a[3] != "尾户" for a in accounts_view if a[1].startswith(y))]
                        for y in ("2025", "2026")])
    return payload


def run():
    stats, books, logs = map(load, ("stats", "books", "logs"))
    checks = read(NAME+"audit")
    previous = read(SINGLE_NAME+"summary") if (OUTPUT/(SINGLE_NAME+"summary.json")).exists() else {}
    payload = export(NAME, stats, books, logs, checks, previous)
    path = OUTPUT/(NAME+"report.html")
    html = PAGE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    path.write_text(html.replace("__FEATURES__", json.dumps(feature_rows(stats), ensure_ascii=False)),
                    encoding="utf-8")
    return path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金动态仓位与连续账户对比</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f4f1;color:#122f32;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1320px;margin:auto;padding:24px}header,section{padding:24px;border-radius:16px;background:#fff;margin-bottom:16px}
header{background:#123739;color:white}header small{color:#f7d798;letter-spacing:2px}h1{font-size:clamp(23px,3.5vw,34px);margin:8px 0}
h2{font-size:20px;margin:0 0 12px}p{margin:8px 0}.sub{font-size:13px;color:#4f6664}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #e6ebe8}th{background:#edf3f0;color:#475d5d;position:sticky;top:0}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}tr.active{background:#def5e9}
tbody tr:hover{background:#eff8f4}button,select{background:white;color:#153838;font:inherit;border:1px solid #cbdad6;padding:5px 11px;border-radius:6px;margin:2px;cursor:pointer}
button.active{background:#12655b;color:#fff}.positive{color:#006956}.negative{color:#a53e31}
#account{max-height:430px}#compare tbody tr{cursor:pointer}.group{display:flex;gap:12px;flex-wrap:wrap}
.group div{background:#f0f5f2;flex:1 1 180px;padding:12px;border-radius:8px}.group b{display:block;font-size:23px}
@media(max-width:650px){main{padding:10px}section,header{padding:13px}th,td{padding:7px}}
@media print{main{padding:0}section{padding:5px}#account{max-height:none}th,td{padding:4px;font-size:10px}header{background:white;color:black}}
</style><main><header><small>XAUUSD　/　2025.01.07 — 2026.12.29　/　511 个交易日</small>
<h1>动态仓位与信号复核 · 修正版</h1>
<p>项目历史模拟 · 每户 100,000 美元 · 14 个自然日净赚 10,000 美元 · 至少 4 个布拉格开仓日</p>
<p>20 种方案，14 个起点，3 档费用。三款 EA 的交易规则均为本地假设。未使用原版程序，也没有向市场发送订单。</p>
<p>本版修正了未成交信号占用后续时段、报价断档后飞手停止检查退出的问题。已平仓达标后立即停止当天交易。</p></header>
<section id="review" hidden><h2>关闭单项判断后，考核结果怎样变化？</h2>
<label>对照方案 <select id="reference"><option value="base200">原策略 2%</option><option value="base100">原策略 1%</option><option value="trend200">Aura 模拟 2%</option></select></label>
<div id="features" class="scroll"></div>
<p class="sub">每行均重新生成后续成交并按时间换户。最后两列与同手数规则的完整策略比较。多、平、少分别统计 42 组起点与费用中通过户数增加、持平、减少的次数。去五日差额为默认起点扣除相对收益最高五日后的净利差。各行影响会重叠，不能相加。金额为美元。</p></section>
<section><h2>各方案实际手数与成绩</h2>
<p id="summary"></p>
<div id="buttons"></div><div id="compare" class="scroll"></div>
<p class="sub">点击任意行查看逐户记录。手数是每组首单的实际手数，排除补日。总手数把多空相加，净手数为多空相抵后的绝对值。金额均为美元。胜率和盈利因子按整组已平仓净利统计，排除补日。未结束尾户计入净利和风险，排除在通过率与亏损户之外。</p></section>
<section><h2 id="heading"></h2><div class="group" id="metrics"></div>
<p id="prior"></p><p id="detail"></p><p id="extra" class="sub"></p>
<label>状态 <select id="status"><option>全部</option><option>通过</option><option>超时</option><option>尾户</option></select></label>
<div id="account" class="scroll"></div></section>
<section><h2>仓位计算与验证边界</h2>
<p><b>原策略和 Aura 模拟</b>　已结余额乘风险比例，再除以每盎司到止损的预计损失，含点差、滑点和佣金。每手 100 盎司，向下取整至 0.01 手。举例来说，余额 10 万、风险 2%、预计每盎司损失 20.60 美元，首单为 0.97 手。<a href="https://www.mql5.com/en/blogs/post/772317">Aura 作者手册</a>列出按系统设置的风险比例，2% 为默认高风险档。本地模拟四类信号互斥，同一时间只选一个。</p>
<p><b>女皇模拟</b>　前一有效日收盘为中心，按日初 H1 平均真实波幅逐层逆势入场。最多五层，在第六层统一止损。按整组预计损失确定每层手数，各层独立分六档减仓。波动版走完一格，窄距版走完每盎司 0.60 美元。最小成交 0.01 手，不能均分时按累计份额向下取整。</p>
<p><b>飞手模拟</b>　每 2 万、1 万、5 千美元余额各配 0.01 手起始仓。逆势每半个 H1 波幅按 1、1、2、2、3 份建仓，第二、四层另开一份反向仓，整组回本加半步利润后退出，第五步止损。未公开的倍数和对冲规则均为研究假设。</p>
<p><b>风险</b>　日亏上限 5,000，权益底线 90,000。进场前为预定层数留出风险预算，无法容纳时拦截。日初余额降到 98,000 或以下只做首个常规信号。提前触标但开仓日不足时按项目规则用 0.01 手补日。峰谷回撤和初始权益底线分开计算。逐户日亏按 UTC 报价日列出，风险总表按布拉格午夜复核。2025-10-23 20:08 至 22:07 UTC 存在跨午夜断档，缺口内不能排除触线。</p>
<p><b>读表</b>　每户独立从 10 万美元开始。累计净利相加多个账户的结果。去五日差额为相对固定基准的每日净利差，删去差额最有利的五天后求和。滚动窗口和事后不重叠次数仅用于分析，不能计入实际通过户数。</p>
<p><b>成本和数据</b>　点差每盎司不低于 0.20，单边滑点 0.10，往返佣金 0.20。压力测试按每盎司再付 0.20 或 0.40。未模拟经纪商保证金和强平比例，部分 Aura 高风险订单名义价值超过余额 20 倍。样本多次用于研究。结果只适用于本项目规则。</p>
</section></main><script>
const data=__DATA__, ids=Object.keys(data), el=id=>document.getElementById(id);
const money=n=>Number(n).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}), pct=n=>(n*100).toFixed(2)+'%', join=a=>a.join('/');
const tabs=['手数与通过率','浮亏与回撤','成本与起点','胜率与盈亏'];
el('summary').textContent=['fixed','base100','base200','trend200'].map(m=>data[m].label+' 通过 '+join([data[m].stats.passed,data[m].stats.ended])+' 户').join('，')+'。原策略 2% 在 42 组起点与费用测试中，最低权益距底线仅 '+money(data.base200.worst/100-90000)+' 美元。';
let active='base200',index=0;
function table(id,heads,rows){el(id).innerHTML='<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(e=>'<td>'+e+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const reviews=__FEATURES__;
function showFeatures(){table('features',['判断条件','通过/结束','净亏户','累计净利','最大日亏','峰谷回撤','最低权益','多 / 平 / 少','去五日差额'],reviews.filter(r=>r[0]===el('reference').value).map(r=>r.slice(1)))}
if(reviews.length){el('review').hidden=false;el('reference').onchange=showFeatures;showFeatures()}
function render(){
el('buttons').innerHTML=tabs.map((t,i)=>'<button class="'+(i===index?'active':'')+'">'+t+'</button>').join('');
el('buttons').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{index=i;render()});
const heads=[['首单最低','中位数','最高','最大总手','最大净手','净亏户','净利'],['最大日亏','峰谷回撤','最低权益','尾户','缺口','拦截','超限户'],['起点范围','另付 0.20/盎司','另付 0.40/盎司','压力最低权益','去五日差额','窗口/不重叠'],['常规组数','组胜率','盈利因子','盈利超时','2025 开户','2026 开户','净利']];
table('compare',['方案','通过/结束','通过率',...heads[index]],ids.map(m=>{const x=data[m],s=x.stats;
const net='<b class="'+(s.net>=0?'positive':'negative')+'">'+money(s.net/100)+'</b>';
const cells=[[...x.units.map(money),money(s.gross/100),money(s.net_oz/100),s.losses,net],
[...[s.daily,s.drawdown,s.minimum,s.tail].map(v=>money(v/100)),s.gaps,x.blocked,s.violations],
[x.starts.join('–'),...x.stress.map(join),money(x.worst/100),money(s.ex_top5/100),join(s.windows.slice(1))],
[x.audit.groups-s.micro,pct(x.win),x.pf.toFixed(3),s.positive_timeouts,...x.annual.map(join),net]];
return [x.label,s.passed+'/'+s.ended,pct(s.passed/s.ended),...cells[index]]}));
el('compare').querySelectorAll('tbody tr').forEach((r,i)=>{r.classList.toggle('active',ids[i]===active);r.onclick=()=>{active=ids[i];render()}});
const x=data[active],s=x.stats;el('heading').textContent=x.label+'　·　连续账户';
el('metrics').innerHTML=[['通过 / 结束',s.passed+' / '+s.ended],['首单中位数',money(x.units[1])+' 手'],['距权益底线最小余量',money(s.minimum/100-90000)],['距日亏上限最小余量',money(5000-s.daily/100)]].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
el('prior').textContent=x.previous?'上一轮同类固定 0.2 手单仓通过 '+join(x.previous.slice(0,2))+' 户，累计净利 '+money(x.previous[2]/100)+' 美元。'+(/^(grid|tight|basket)/.test(active)?'本轮也改变了加仓与平仓方式，差异不能单独归因于手数。':''):'';
el('detail').textContent='实际分层 '+x.audit.layered+' 组，同时持有多空 '+x.audit.hedge+' 组，补日 '+s.micro+' 笔，预算或最小手数拦截 '+x.blocked+' 次。收支持平 '+x.breakeven+' 户，持仓跨布拉格午夜缺口 '+x.midnight+' 次。';
el('extra').textContent='普通费率平移起点通过 '+x.starts.join('–')+' 户。42 组测试中的最低权益为 '+money(x.worst/100)+' 美元。503 个滚动起点有 '+s.windows[1]+' 个达标，事后最多排出 '+s.windows[2]+' 次不重叠通过。';
const rows=x.accounts.filter(a=>el('status').value==='全部'||a[3]===el('status').value);
table('account',['户号','开始 UTC','结束 UTC','状态','开仓日','净利','峰谷回撤','日亏 UTC','最低权益','交易组'],rows.map(a=>[a[0],a[1].slice(0,16).replace('T',' '),a[2].slice(0,16).replace('T',' '),a[3],a[4],...a.slice(5,9).map(money),a[9]]));
if(!rows.length)el('account').innerHTML+='<p>没有符合条件的记录</p>'}
el('status').onchange=render;render();
</script></html>"""


if __name__ == "__main__":
    print(run())
