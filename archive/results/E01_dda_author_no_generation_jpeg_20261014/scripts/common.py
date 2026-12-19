import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'frozen_E00'
SEED=20261014
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rgb(p):
 from PIL import Image,ImageOps
 with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
def transform():
 from torchvision import transforms
 return transforms.Compose([transforms.CenterCrop(336),transforms.ToTensor(),transforms.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
