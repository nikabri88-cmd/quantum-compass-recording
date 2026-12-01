"""Builds notebooks/MAG-S3f_colab.ipynb (author's harness, not part of the study). The code, its inputs,
requirements.txt and the pipeline go into the notebook as a base64 tar.gz together with their SHA-256, so the notebook
needs no upload and no clone; its first cell refuses to go on when a file differs. The build of the notebook is named
by the SHA-256 of its file list; cells 3 and 4 leave a mark for their build, and cell 5 starts the confirmatory run only
when the blind check of the same build passed, every file still matches its SHA-256 and «запускай» is typed into it.
The notebook is rebuilt from the frozen files at the freeze, and its own SHA-256 is posted with theirs.
Usage: python3 -I scripts/make_colab_notebook.py CODE_DIR OUT.ipynb"""
import base64
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile

CODE, OUT = sys.argv[1:3]
FILES = ["mag_s3f.py", "make_delta.py", "depth_p9.json", "analyze_s3f.py", "test_s3f.py", "mag_s3e.py", "make_p9.py",
         "mag_s3.py", "mag_s2.py", "physics.json", "mag_s2_bird1.json", "physics_p9.json", "data/mag_s2b_yields_p9.csv",
         "mag_s3_stage2_bird101.json", "requirements.txt", "scripts/pipeline.sh"]


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


buf, hashes = io.BytesIO(), {}
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
    for f in FILES:                                   # fixed owner and times: the same files give the same notebook
        info = tar.gettarinfo(os.path.join(CODE, f), arcname=f)
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        with open(os.path.join(CODE, f), "rb") as fh:
            tar.addfile(info, fh)
        hashes[f] = sha(os.path.join(CODE, f))
payload = base64.b64encode(buf.getvalue()).decode()
lines = [payload[i:i + 100] for i in range(0, len(payload), 100)]

md0 = """# MAG-S3f в Google Colab

Среда выполнения: **TPU v6e-1** (44 ядра, OpenBLAS SkylakeX), как у подтверждающих прогонов MAG-S3 и MAG-S3b.
Подойдёт и v5e с 24 ядрами или процессорная среда с большой памятью. Ячейка 3 запишет архитектуру BLAS, а инварианты
I1 и I3 сверят код с прежними прогонами побитно или, на другом процессоре, в допуске I1 из MAG-S3.

1. Ячейки 1 и 2 готовят среду: файлы со сверкой SHA-256, пакеты закреплённых версий, Google Диск.
2. Ячейка 3 гонит тесты, физику (I4, I6, I7) и малую проверку на птице 9511 с топологией.
3. Ячейка 4 гонит слепую проверку конвейера на птицах 9451-9452 и удаляет выход непросмотренным.
4. Ячейка 5 запускает подтверждающий прогон на птицах 501-700. Она стартует, только если слепая проверка этой же
   сборки прошла, все файлы совпадают со своими SHA-256 и в неё вписано слово «запускай».
5. Ячейка 6 печатает отчёт анализа, когда прогон закончен."""

cell1 = f'''# 1. Файлы MAG-S3f и их SHA-256
import base64, hashlib, io, json, os, subprocess, sys, tarfile, time
ROOT, WORK, DRIVE = "/content/mag_s3f", "/content/work", "/content/drive/MyDrive/MAG-S3f"
SHA256 = {json.dumps(hashes, indent=1)}
PAYLOAD = """
{chr(10).join(lines)}
"""
os.makedirs(ROOT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
    tar.extractall(ROOT, filter="data")
bad = [name for name, h in SHA256.items()
       if hashlib.sha256(open(os.path.join(ROOT, name), "rb").read()).hexdigest() != h]
print("все SHA-256 совпадают с вшитыми" if not bad else f"РАСХОЖДЕНИЕ: {{bad}}")
assert not bad
BUILD = hashlib.sha256(json.dumps(SHA256, sort_keys=True).encode()).hexdigest()[:16]
print("сборка тетради:", BUILD)
mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
WORKERS = max(1, min(os.cpu_count(), int((mem - 4) // 1.0)))
print(f"ядер: {{os.cpu_count()}}, память: {{mem:.0f}} ГБ, процессов для прогона: {{WORKERS}}, Python {{sys.version.split()[0]}}")


def sh(cmd, cwd=ROOT):
    env = dict(os.environ, WORKERS=str(WORKERS))
    p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    for line in p.stdout:
        print(line, end="")
    return p.wait()'''

cell2 = '''# 2. Пакеты закреплённых версий и Google Диск
rc = sh("set -o pipefail; pip install -q -r requirements.txt 2>&1 | tail -3")
assert rc == 0, "pip install failed"
import importlib.metadata as im
print("Python", sys.version.split()[0], {p: im.version(p) for p in ("numpy", "scipy", "ripser", "persim", "radicalpy")})
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(DRIVE, exist_ok=True)
print("Диск подключён:", DRIVE)'''

cell3 = '''# 3. Тесты, физика (I4, I6, I7) и малая проверка на птице 9511 с топологией (около 10 минут)
t0 = time.time()
rc = sh(f"set -o pipefail; bash scripts/pipeline.sh smoke {WORK} 2>&1 | tee {DRIVE}/smoke_check.log")
if rc == 0:
    open(f"{WORK}/CELL3_OK_{BUILD}", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print(f"\\nкод выхода {rc}, {(time.time() - t0) / 60:.1f} мин; журнал: {DRIVE}/smoke_check.log")'''

cell4 = '''# 4. Слепая проверка конвейера на птицах 9451-9452; печатает только технические факты и удаляет выход
t0 = time.time()
assert os.path.exists(f"{WORK}/CELL3_OK_{BUILD}"), "ячейка 3 этой сборки не прошла: тесты, физика или малая проверка"
rc = sh(f"set -o pipefail; bash scripts/pipeline.sh blind {WORK} 1 2>&1 | tee {DRIVE}/blind_check_{BUILD}.log")
if rc == 0:
    for d in (WORK, DRIVE):
        open(f"{d}/BLIND_OK_{BUILD}", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print(f"\\nкод выхода {rc} (3: пауза по времени, запусти ячейку снова), {(time.time() - t0) / 60:.1f} мин; "
      f"журнал: {DRIVE}/blind_check_{BUILD}.log" + ("; отметка слепой проверки поставлена" if rc == 0 else ""))'''

md5 = """Ячейка 5 запускается только после заморозки и поста с SHA-256 в Telegram. Она сверяет все файлы с их SHA-256,
проверяет отметку слепой проверки этой же сборки и просит вписать слово «запускай». Прогон идёт частями по полчаса, и
после каждой части архив `MAG-S3f/confirmatory_s3f.tar.gz` ложится на Диск; после обрыва сессии достаточно выполнить
ячейки 1 и 2 и снова запустить ячейку 5. Пока идёт прогон, ячейка печатает только коды выхода и число записей."""

cell5 = '''# 5. Подтверждающий прогон MAG-S3f: только после поста с SHA-256 и слова «запускай»
bad = [name for name, h in SHA256.items()
       if hashlib.sha256(open(os.path.join(ROOT, name), "rb").read()).hexdigest() != h]
assert not bad, f"файлы изменились после ячейки 1: {bad}"
assert any(os.path.exists(f"{d}/BLIND_OK_{BUILD}") for d in (WORK, DRIVE)), (
    f"слепая проверка сборки {BUILD} не пройдена: сначала ячейки 3 и 4")
word = input("Впиши «запускай», чтобы начать подтверждающий прогон: ")
assert word.strip().strip("«»' ").strip('"').lower() == "запускай", "прогон не запущен"
print(f"сборка {BUILD}: запуск в {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
t0 = time.time()
arch = f"{DRIVE}/confirmatory_s3f.tar.gz"
if os.path.exists(arch) and not os.path.exists(f"{WORK}/confirmatory_s3f"):
    sh(f"tar -xzf {arch} -C {WORK}")
while True:
    rc = sh(f"set -o pipefail; bash scripts/pipeline.sh confirmatory {WORK} 0.5 2>&1 | tee -a {WORK}/confirmatory.log")
    sh(f"tar -czf {WORK}/part.tar.gz -C {WORK} confirmatory_s3f confirmatory.log && cp {WORK}/part.tar.gz {arch}.tmp "
       f"&& mv {arch}.tmp {arch}")
    if rc != 3:
        break
sh(f"cp {WORK}/confirmatory.log {DRIVE}/; sha256sum {arch}")
print(f"\\nкод выхода {rc}, {(time.time() - t0) / 60:.1f} мин; архив: {arch}")'''

md6 = """Ячейка 6 печатает отчёт замороженного анализа (`analyze.log`) и SHA-256 файла `results.json`. Её запускают, когда
ячейка 5 закончила с кодом 0."""

cell6 = '''# 6. Отчёт анализа
res = f"{WORK}/confirmatory_s3f/run/results.json"
assert os.path.exists(res), "результатов ещё нет: прогон не закончен"
sh(f"cat {WORK}/confirmatory_s3f/analyze.log; sha256sum {res}; cp {res} {DRIVE}/results_s3f.json")'''


def code(src):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                source=[ln + "\n" for ln in src.split("\n")[:-1]] + [src.split("\n")[-1]])


def md(src):
    return dict(cell_type="markdown", metadata={}, source=[ln + "\n" for ln in src.split("\n")[:-1]] + [src.split("\n")[-1]])


nb = dict(nbformat=4, nbformat_minor=5, cells=[md(md0), code(cell1), code(cell2), code(cell3), code(cell4), md(md5),
                                                code(cell5), md(md6), code(cell6)],
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                        language_info=dict(name="python"), colab=dict(provenance=[]), accelerator="TPU"))
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(nb, fh, ensure_ascii=False, indent=1)
print(OUT, sha(OUT), f"{os.path.getsize(OUT) / 1024:.0f} KB, {len(hashes)} files")
