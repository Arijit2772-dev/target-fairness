"""Excel simulator with live formulas: change the yellow cells and every target updates."""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.utils import get_column_letter as L
from engine import *
sales, market = load()
wb = Workbook(); ws0 = wb.active; ws0.title = "Read me"
for row in [["Territory target simulator"], ["One sheet per brand. Change the yellow cells: method weights, floor, cap and national goal."],
            ["History = share of the last four quarters of sales. Fair share = share of the market. Trend = damped six-quarter line."],
            ["Raw share is the weighted mix. Floor and cap limit the move from the historical target, then targets are scaled back to the national goal."],
            ["After scaling, a target can pass the limit slightly. 'Largest move' shows by how much."],
            ["Fairness test: R-squared of PTP with past growth, size and market share. Below 0.30 passes."],
            ["Data: Medicaid State Drug Utilization Data (public). Quarter tested: 2026 Q1, using data up to 2025 Q3. Territories are US states."]]: ws0.append(row)
ws0["A1"].font = Font(bold=True, size=14); ws0.column_dimensions["A"].width = 120
yel, head = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="DDE8F5")
for b in FOCUS:
    S, M = sales[b].to_numpy(), market[b].to_numpy(); t = S.shape[1]-1; j = t-LAG
    s4, s0, m4 = S[:, j-3:j+1].sum(1), S[:, j-7:j-3].sum(1), M[:, j-3:j+1].sum(1)
    keep = np.where((s4 >= MIN_RX) & (s0 > 0))[0]; tr = shares(S, M, j, "Trend")
    ws = wb.create_sheet(b.title()); n = len(keep); a, z = 14, 13+n
    R = lambda c: f"${c}${a}:${c}${z}"
    ws["A1"] = f"{b.title()}: targets for 2026 Q1"; ws["A1"].font = Font(bold=True, size=14)
    for i, (k, v, f) in enumerate([("Weight: history", .25, "0%"), ("Weight: fair share", 0, "0%"), ("Weight: trend", .75, "0%"),
                                   ("Floor", -.15, "0%"), ("Cap", .15, "0%"), ("National goal (prescriptions)", int(S[keep, t].sum()), "#,##0")], 3):
        ws[f"A{i}"], ws[f"B{i}"] = k, v; ws[f"B{i}"].fill = yel; ws[f"B{i}"].number_format = f
    ws["A9"] = "Weights add to 100%?"; ws["B9"] = '=IF(ABS(SUM(B3:B5)-1)<0.0001,"OK","Fix weights")'
    out = [("Target error (WMAPE)", f"=SUMPRODUCT(ABS({R('J')}-{R('K')}))/SUM({R('K')})", "0.0%"),
           ("Within 90-110%", f'=COUNTIFS({R("L")},">=0.9",{R("L")},"<=1.1")/COUNT({R("L")})', "0%"),
           ("R2 with past growth", f"=RSQ({R('L')},{R('E')})", "0.00"), ("R2 with size", f"=RSQ({R('L')},{R('F')})", "0.00"),
           ("R2 with market share", f"=RSQ({R('L')},{R('G')})", "0.00"),
           ("Fairness result", '=IF(MAX(E5:E7)<0.3,"PASS","BIASED")', "@"), ("Largest move", f"=SUMPRODUCT(MAX(ABS({R('M')})))", "0.0%")]
    for i, (k, v, f) in enumerate(out, 3): ws[f"D{i}"], ws[f"E{i}"] = k, v; ws[f"E{i}"].number_format = f; ws[f"E{i}"].font = Font(bold=True)
    cols = ["Territory", "Sales, last 4 quarters", "Market, last 4 quarters", "Trend forecast share", "Past growth", "Size (log sales)", "Market share",
            "Historical target", "Mixed target", "Final target", "Actual sales", "PTP", "Move from historical"]
    for c, h in enumerate(cols, 1): x = ws.cell(13, c, h); x.font = Font(bold=True); x.fill = head; x.alignment = Alignment(wrap_text=True)
    for r, i in enumerate(keep, a):
        lim = f"MIN(MAX(I{r},H{r}*(1+$B$6)),H{r}*(1+$B$7))"
        vals = [sales[b].index[i], int(s4[i]), int(m4[i]), float(tr[i]), f"=B{r}/{int(s0[i])}-1", f"=LN(B{r})", f"=B{r}/C{r}",
                f"=B{r}/SUM({R('B')})*$B$8", f"=($B$3*B{r}/SUM({R('B')})+$B$4*C{r}/SUM({R('C')})+$B$5*D{r}/SUM({R('D')}))*$B$8",
                f"=N{r}/SUM({R('N')})*$B$8", int(S[i, t]), f"=K{r}/J{r}", f"=J{r}/H{r}-1", "="+lim]
        for c, (v, f) in enumerate(zip(vals, ["@", "#,##0", "#,##0", "0.00%", "0.0%", "0.00", "0.0%", "#,##0", "#,##0", "#,##0", "#,##0", "0%", "0.0%", "#,##0"]), 1):
            ws.cell(r, c, v).number_format = f
    ws.cell(13, 14, "Target before scaling").font = Font(bold=True); ws.cell(13, 14).fill = head; ws.cell(13, 14).alignment = Alignment(wrap_text=True)
    ws.conditional_formatting.add(f"L{a}:L{z}", CellIsRule(operator="lessThan", formula=["0.9"], fill=PatternFill("solid", bgColor="F8CBAD")))
    ws.conditional_formatting.add(f"L{a}:L{z}", CellIsRule(operator="greaterThan", formula=["1.1"], fill=PatternFill("solid", bgColor="C6E0B4")))
    for c in range(1, 15): ws.column_dimensions[L(c)].width = 16
    ws.column_dimensions["A"].width = 30; ws.column_dimensions["D"].width = 24; ws.freeze_panes = "B14"
wb.save(ROOT/"Target_Simulator.xlsx")
