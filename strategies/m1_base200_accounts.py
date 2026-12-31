"""Export the existing 2% account sequence and its individual fills without reoptimizing."""
from collections import Counter
from datetime import datetime
from html import escape

from .m1_accounts import INITIAL, local
from .m1_base200_monthly import KEY, month_rows
from .m1_ea_sizing import NAME
from .m1_fixed_clock import OUTPUT, read


OUT = "base200_recent_accounts"
HEAD = ["户号", "开户日期", "结束或截止", "结果", "开仓日", "笔数", "净利", "最大日亏", "峰谷回撤", "最低权益"]
MORE = ["自然日", "常规笔数", "补日笔数", "常规胜率", "期末余额", "距日亏上限", "距权益底线", "报价缺口"]
FILL = ["户号", "户内序号", "开仓 UTC", "平仓 UTC", "类型", "方向", "手数", "开仓价", "平仓价", "净利", "平仓余额", "持仓最低权益"]


def account_data():
    accounts, counts = read(NAME+"base_books")[KEY][:2]
    logs = read(NAME+"base_logs")["base200"]
    months = month_rows()
    if not months:
        return None
    daily = {r["day"]:r for m in months for r in m["days"]}
    rows, fills, cursor = [], [], 0
    states = {"target_reached":"通过", "pending":"未结束", "failed_daily":"日亏超限", "failed_total":"总亏超限"}
    for num, (a, n) in enumerate(zip(accounts, counts, strict=True), 1):
        start, end, status, pnl, drawdown, utc_daily, minimum, size = a
        trades = logs[cursor:cursor+size]
        cursor += size
        dates = {t["entry"][:10] for t in trades}
        if (sum(t["pnl"] for t in trades) != pnl or sum(daily[d]["net"] for d in dates) != pnl
                or len({local(t["entry"]) for t in trades}) != n or any(t["account"] != start for t in trades)):
            return None
        worst = max((daily[d]["daily"] for d in dates), default=0)
        if worst != utc_daily:
            print("Different midnight conventions", num, worst, utc_daily)
        gaps = sum(daily[d]["gaps"] for d in dates)
        regular = [t for t in trades if t["label"] != "micro"]
        win = sum(t["pnl"] > 0 for t in regular)/len(regular) if regular else None
        begin, until = (datetime.fromisoformat(t).date() for t in (start, end))
        result = ("盈利超时" if pnl > 0 else "亏损超时" if pnl < 0 else "持平超时") if status=="failed_timeout" else states[status]
        rows.append([num, begin, until, result, n, size, pnl/100, worst/100, drawdown/100, minimum/100,
                     (until-begin).days+1, len(regular), size-len(regular), win, (INITIAL+pnl)/100,
                     (500000-worst)/100, (minimum-9000000)/100, gaps])
        for j, t in enumerate(trades, 1):
            if len(t["legs"]) != 1:
                return None
            entry, exit_at, side, qty, px, out, profit = t["legs"][0]
            if profit != t["pnl"] or qty != t["unit"]:
                return None
            fills.append([num, j, *(datetime.fromisoformat(v).replace(tzinfo=None) for v in (entry,exit_at)),
                          "补日" if t["label"]=="micro" else "常规", "多" if side==1 else "空", qty/100,
                          px/100, out/100, profit/100, t["balance"]/100, t["low"]/100])
    if cursor == len(logs) and sum(a[3] for a in accounts) == sum(m["net"] for m in months):
        return rows, fills


def workbook(rows, fills):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.hyperlink import Hyperlink

    wb = Workbook()
    wb.remove(wb.active)
    first = {}
    for i, f in enumerate(fills, 5):
        first.setdefault(f[0], i)
    for name, head, data, widths, note in [
        ("逐户明细", HEAD+MORE, rows, [9,15,15,14,10,9,16,15,15,16,10,12,12,12,16,15,15,12],
         "每户 100,000 美元，14 个自然日，目标 10,000 美元，至少 4 个布拉格开仓日。点击户号查看该户成交。"),
        ("逐笔成交", FILL, fills, [9,12,22,22,10,9,10,13,13,16,16,17],
         "报价时间为 UTC。净利已计点差、滑点及佣金。补日成交计入净利和总笔数，常规胜率单独统计。点击户号返回逐户明细。")
    ]:
        main = name == "逐户明细"
        ws = wb.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "E5" if main else "C5"
        ws.sheet_view.zoomScale = 85
        ws.print_title_rows = "1:4"
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        for i, w in enumerate(widths,1):
            ws.column_dimensions[get_column_letter(i)].width = w
        for i, text in enumerate(["XAUUSD　/　原策略每笔风险 2%　/　"+name, note,
                "日期按 UTC。最大日亏含浮亏，按布拉格午夜复核。第 73 户按样本截至日列示。持仓报价缺口内的权益无法核实。"],1):
            ws.merge_cells(start_row=i,start_column=1,end_row=i,end_column=len(head))
            c = ws.cell(i,1,text)
            c.font = Font(name="Microsoft YaHei", size=15 if i==1 else 10, bold=i==1, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="133438" if i==1 else "205356")
            c.alignment = Alignment(vertical="center", indent=1)
            ws.row_dimensions[i].height = 32 if i==1 else 23
        ws.append(head)
        for c in ws[4]:
            c.font = Font(name="Microsoft YaHei",bold=True,color="FFFFFF")
            c.fill = PatternFill("solid",fgColor="236B68")
            c.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[4].height = 25
        for i, row in enumerate(data,5):
            ws.append(row)
            ws.row_dimensions[i].height = 20
            for j, v in enumerate(row,1):
                c = ws.cell(i,j)
                color = "0C6090" if j==1 else "233B42"
                if j == (7 if main else 10):
                    color = "006951" if v>=0 else "A7352D"
                    c.number_format = '+#,##0.00;-#,##0.00;0.00'
                elif main and j==14:
                    c.number_format = "0.00%"
                elif isinstance(v,float):
                    c.number_format = "#,##0.00"
                elif main and j in (2,3):
                    c.number_format = "yyyy-mm-dd"
                elif not main and j in (3,4):
                    c.number_format = "yyyy-mm-dd hh:mm"
                if main and j==4:
                    color = {"通过":"006951","盈利超时":"88520B","亏损超时":"A7352D"}.get(v,"536479")
                c.font = Font(name="Microsoft YaHei",size=10,color=color,bold=j==1 or main and j in (4,7))
                c.fill = PatternFill("solid",fgColor="F1F6F6" if i%2 else "FFFFFF")
                c.alignment = Alignment(horizontal="right" if isinstance(v,float) else "center",vertical="center")
            ref = f"'逐笔成交'!A{first[row[0]]}" if main else f"'逐户明细'!A{row[0]+4}"
            ws.cell(i,1).hyperlink = Hyperlink(ref=f"A{i}", location=ref, display=str(row[0]))
        ws.auto_filter.ref = f"A4:{get_column_letter(len(head))}{ws.max_row}"
    wb.save(OUTPUT/(OUT+".xlsx"))


def html(rows):
    def line(row):
        cells = []
        for j,v in enumerate(row[:10]):
            css = ""
            if j==3:
                css = {"通过":"pass","盈利超时":"timeout","亏损超时":"loss"}.get(v,"open")
            if j==6:
                css = "pass" if v>0 else "loss"
                v = f"{v:+,.2f}"
            elif j>=7:
                v = f"{v:,.2f}"
            cells.append(f'<td class="{css}">{escape(str(v))}</td>')
        return "<tr>"+"".join(cells)+"</tr>"
    sections = []
    for year in sorted({r[2].year for r in rows}):
        subset = [r for r in rows if r[2].year==year]
        c = Counter(r[3] for r in subset)
        n = len(subset)-c["未结束"]
        caption = f'通过 {c["通过"]}/{n} 户（{c["通过"]/n:.1%}）　·　盈利超时 {c["盈利超时"]} 户　·　亏损超时 {c["亏损超时"]} 户'
        if c["未结束"]:
            caption += f'　·　未结束 {c["未结束"]} 户'
        sections.append(f'<section id="y{year}"><h1>{year} 年　｜　黄金原策略每笔风险 2% · 逐户明细</h1>'
                        f'<p>{caption}</p><div><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in HEAD)
                        +'</tr></thead><tbody>'+''.join(map(line,subset))+'</tbody></table></div>'
                        '<footer>按账户结束或截止年份分组。日期为 UTC，金额为美元。每户初始 100,000 美元，考核期 14 个自然日。开仓日按布拉格日期计，笔数含补日。<br>'
                        '最大日亏包含浮亏。峰谷回撤从户内最高权益计算，权益底线为 90,000 美元。报价缺口内的权益无法确认。未结束账户不计入通过率。</footer></section>')
    path = OUTPUT/(OUT+".html")
    path.write_text(PAGE+"".join(sections)+"</main></html>",encoding="utf-8")
    return path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄金原策略 2% · 逐户明细</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#1d1f21;color:#edf0f2;font:16px/1.5 "Microsoft YaHei",sans-serif}
main{max-width:1350px;margin:auto}section{padding:25px 28px}h1{font-size:23px;margin:0 0 6px}p{margin:0 0 16px}
div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{border:1px solid #43464a;padding:6px 11px;text-align:right}th{background:#2b2e31}
td:nth-child(-n+4),th:nth-child(-n+4){text-align:center}tbody tr:nth-child(even){background:#222527}
.pass{color:#7cdebd}.loss{color:#ff9f95}.timeout{color:#f5cd7c}.open{color:#93cafe}
footer{font-size:14px;color:#c6cbcf;margin-top:14px}tbody tr:hover{background:#324448}
@media(max-width:700px){section{padding:10px}h1{font-size:19px}table{font-size:14px}}
@media print{@page{size:A3 portrait;margin:8mm}section{break-after:page;padding:0}section:last-child{break-after:auto}div{overflow:visible}table{font-size:13px}td,th{padding:5px}}
</style><main>"""


if __name__ == "__main__":
    data = account_data()
    if data:
        workbook(*data)
        print(html(data[0]))
