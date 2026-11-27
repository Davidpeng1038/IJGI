"""Collect output/tables/*.csv (+ notes) into output/tables/All_Tables.xlsx, one sheet per table, in manuscript order."""
import pandas as pd
from openpyxl.styles import Font, Alignment
from common import TAB

files = sorted(TAB.glob("Table[0-9]*.csv")) + sorted(TAB.glob("TableS*.csv"))
with pd.ExcelWriter(TAB / "All_Tables.xlsx", engine="openpyxl") as xw:
    for f in files:
        df = pd.read_csv(f, encoding="utf-8-sig")
        sheet = f.stem.split("_")[0][:31]
        df.to_excel(xw, sheet_name=sheet, index=False, startrow=2)
        ws = xw.sheets[sheet]
        ws["A1"] = f.stem.replace("_", " ")
        ws["A1"].font = Font(bold=True, size=12)
        note = f.with_name(f.stem + "_note.txt")
        if note.exists():
            r = len(df) + 4
            ws.cell(row=r, column=1, value="Note. " + note.read_text(encoding="utf-8"))
            ws.cell(row=r, column=1).alignment = Alignment(wrap_text=False)
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None and c.row > 2 and c.row <= len(df) + 3 else 6 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)
print(f"{len(files)} tables -> {TAB / 'All_Tables.xlsx'}")
