from pathlib import Path
import csv,hashlib,sys
root=Path(__file__).resolve().parents[1]
bad=[];n=0
with (root/'文件清单.csv').open(encoding='utf-8-sig',newline='') as f:
 for row in csv.DictReader(f):
  p=root/row['文件'];n+=1
  if not p.is_file():bad.append((row['文件'],'missing'));continue
  h=hashlib.sha256()
  with p.open('rb') as stream:
   for block in iter(lambda:stream.read(1048576),b''):h.update(block)
  if h.hexdigest()!=row['SHA256']:bad.append((row['文件'],'hash mismatch'))
print('checked',n,'mismatches',len(bad))
for x in bad:print(*x)
sys.exit(bool(bad))
