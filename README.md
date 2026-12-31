# Qwen3-8B writing Blender scripts (3DCodeBench)

เทียบวิธีใช้ `qwen3:8b` ที่รันในเครื่อง ให้เขียนสคริปต์ `bpy` จากคำอธิบายวัตถุ

[เริ่มใช้งาน](#เตรียมครั้งเดียว) | [คำสั่งรัน](#รัน) | [อ่านผล](#อ่านผล) | [ข้อจำกัด](#ข้อจำกัด)

## โครงสร้าง

```
src/        โค้ดทั้งหมด
prompts/    ข้อความและเอกสาร API ที่ส่งให้โมเดล
data/       splits.json (dev 10 / test 30, seed 42) และรายชื่อ 212 หมวด
licenses/   license ของโค้ดต้นทาง
```

ตอนรันจะมีเพิ่ม: `3dcodebench/` (repo ต้นทาง), `results/`, `reference/` (ทั้งสามไม่เข้า git)

## โค้ดแต่ละแบบต่างกันยังไง

ทุกแบบใช้โมเดลเดียวคือ `qwen3:8b`

| ไฟล์ | แบบ | การทำงาน | เครื่องมือของโมเดล |
|---|---|---|---|
| `src/run_single.py` | single, ยิงครั้งเดียว (baseline) | โจทย์ -> สคริปต์ ไม่มีการแก้ (สุ่มใหม่เมื่อคำตอบใช้ไม่ได้ สูงสุด 3 ครั้ง) | ไม่มี |
| `src/run_retry.py` | single + retry | รันใน Blender ถ้าพังส่งโค้ดเดิมกับ error กลับไปให้แก้ | ไม่มี |
| `src/run_tool.py` | single + tool | ค้นเอกสาร API ของ repo ต้นทางได้ก่อนตอบ | `lookup_api` |
| `src/run_agent.py` | single agent + หลาย tool | บทสนทนาเดียว ค้นเอกสารและลองรันเองได้ | `lookup_api`, `run_blender` |
| `src/run_multiagent.py` | multi แบบแบ่ง role (2 role) | Coder กับ Reviewer ผลัดกันทำงาน | ดูด้านล่าง |

`run_agent.py` เขียนไว้และมีผลนำร่อง ยังไม่มีผล dev 10 ในรายงาน

### บทบาทใน `run_multiagent.py`

เป็นโมเดลตัวเดียวกันที่สลับ system prompt ทำงานทีละ role ไม่ได้รันพร้อมกัน

1. **Coder** เขียนสคริปต์ทั้งไฟล์ ไม่มี tool ไม่จำบทสนทนา รอบถัดไปได้รับโจทย์ โค้ดเดิม ผลการรัน และคำแนะนำของ Reviewer
2. **โปรแกรม** (ไม่ใช่โมเดล) ตรวจความปลอดภัยแล้วรันใน Blender
3. **Reviewer** เริ่มใหม่ทุกครั้ง ค้น API ด้วย `lookup_api` ได้ ให้คำแนะนำ ไม่เขียนโค้ดใหม่ทั้งไฟล์
   - ถ้าโค้ดพัง: วิเคราะห์ error
   - ถ้าโค้ดรันได้และใช้ `--refine-after-ok`: วิจารณ์รูปทรงจากตัวเลข (จำนวน mesh, vertex, ขนาด) โดย**ไม่ได้เห็นภาพ**

วนจนหมดงบ token หรือครบจำนวนรอบ token ของทั้งสอง role นับรวมกัน ถ้าไม่ใช้ `--refine-after-ok` จะหยุดเมื่อรันผ่านครั้งแรก

## สิ่งที่ต้องมี

- Python 3.12 ขึ้นไป (ทดสอบกับ 3.14.7), git เช็คด้วย `python3 --version` เพราะ `python3` ที่ติดมากับ Mac อาจเป็น 3.9 ซึ่งเก่าไป
- [Ollama](https://ollama.com) (ทดสอบกับ 0.33.3) และโมเดล `qwen3:8b` (5.2 GB)
- Blender [5.3.0](https://download.blender.org/release/Blender5.3/) (เอกสาร API ใน `prompts/` สร้างจากเวอร์ชันนี้)
- เครื่องที่ใช้ทดสอบ: Mac M1 RAM 16 GB (ยังไม่เคยลองบน Linux/Windows)

การรันการทดลองใช้แค่ standard library ส่วน `requirements.txt` ใช้เฉพาะตอนคิดคะแนน

## เตรียมครั้งเดียว

ติดตั้ง Python, git, Ollama และ Blender ตามหัวข้อด้านบนก่อน แล้วเปิดแอป Ollama ค้างไว้ (หรือ `ollama serve`)

```bash
git clone https://github.com/Phurideach/3dcodebench-share.git
cd 3dcodebench-share
```

จากนี้สั่งทุกคำสั่งจากโฟลเดอร์ `3dcodebench-share`

```bash
git clone https://github.com/gaoypeng/3dcodebench.git
git -C 3dcodebench checkout ed9b49432de0b9c0ef3cadcb242f121edfc5acb4
python3 src/fetch_tasks.py
ollama pull qwen3:8b
```

ตั้งตัวแปร `BLENDER` เป็น path เต็มของโปรแกรม ต้องสั่งใหม่ทุกครั้งที่เปิด terminal:

```bash
export BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
```

เช็คว่า Blender ใช้ได้ ต้องเห็นบรรทัด `BLENDER OK 5.3.0`:

```bash
"$BLENDER" -b --factory-startup --python-expr "import bpy; print('BLENDER OK', bpy.app.version_string)"
```

### Windows (ยังไม่เคยลองจริง)

ใช้ PowerShell เปลี่ยน `python3` เป็น `python` ทุกคำสั่ง และตั้งสองตัวแปรนี้ทุกครั้งที่เปิดหน้าต่างใหม่ (แก้ path ให้ตรงกับที่ติดตั้ง):

```powershell
$env:PYTHONUTF8 = "1"
$env:BLENDER = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
```

ถ้าไม่ตั้ง `PYTHONUTF8` ข้อความใน prompt จะเพี้ยนโดยไม่มี error

## รัน

เสียบปลั๊กและอย่าพับจอระหว่างรัน ถ้าเครื่องหลับ งานจะหยุดค้าง และเวลาที่หลับจะถูกนับรวมใน `wall_sec`

หนึ่งข้อแบบ single ใช้เวลาราว 2-3 นาทีบน Mac M1 (วัดจาก Fork ข้อเดียว) ระหว่างรอจะขึ้น `waiting for model...`

ข้อที่มี `record.json` แล้วจะถูกข้าม ถ้าจะรันใหม่ให้เปลี่ยน `--out`

ลองหนึ่งข้อ:

```bash
python3 src/run_single.py --cats Fork_seed0 --out results/try
```

Baseline, single-shot dev 10:

```bash
python3 src/run_single.py --split dev --out results/dev_single
```

Coder + Reviewer (ค่าเดียวกับรอบ 14k เดิม):

```bash
python3 src/run_multiagent.py --split dev --refine-after-ok --reviewer-think --num-predict 6144 --token-budget 14000 --max-rounds 20 --wall-timeout 0 --timeout 1800 --out results/c2_14k
```

รอบ 28k: คำสั่งเดิม เพิ่ม `--init-from results/c2_14k` และเปลี่ยน `--out`

แบบอื่น:

```bash
python3 src/run_retry.py --cat Fork_seed0 --max-attempts 3 --num-predict 4096 --out results/retry
python3 src/run_tool.py --cats Fork_seed0 --out results/tool
python3 src/run_agent.py --cats Fork_seed0 --out results/agent
```

## อ่านผล

แต่ละข้ออยู่ใน `results/<ชื่อรอบ>/<โจทย์>/`: `record.json` (สถานะ, token, เวลา) และ `.py` ที่โมเดลเขียน

แปลงเป็นโมเดล 3D (`.glb`):

```bash
python3 3dcodebench/core/export_glb.py --results-root results --model try
```

เปลี่ยน `try` เป็นชื่อรอบที่ต้องการ

ถ้าเช็ค Blender ผ่านแล้วแต่ข้อที่ลองได้ `ERR_EXEC` หรือ `PARSE_FAIL` แปลว่าโมเดลตอบผิด ไม่ใช่ติดตั้งผิด (ตอนทดสอบ `Fork_seed0` ก็ได้ `ERR_EXEC`)

`GENERATED` แปลว่าได้สคริปต์ ยังไม่ได้แปลว่ารันผ่าน ส่วน `OK` แปลว่ารันได้และมี mesh ไม่ได้แปลว่ารูปทรงถูก `ERR_EXEC` คือสคริปต์ของโมเดลผิด พบได้บ่อย

โหลดเฉลยไว้เทียบ (ประมาณ 220 MB):

```bash
python3 src/download_reference.py
```

## เจอปัญหา

| ข้อความ | วิธีแก้ |
|---|---|
| `Cannot reach Ollama` | เปิดแอป Ollama หรือสั่ง `ollama serve` |
| `model 'qwen3:8b' not found` | `ollama pull qwen3:8b` |
| `Blender not found` หรือ `No such file or directory: 'blender'` | ตั้งตัวแปร `BLENDER` |
| หาไฟล์ใน `3dcodebench/` ไม่เจอ | ทำขั้น "เตรียมครั้งเดียว" ให้ครบ และเช็คว่าสั่งจากโฟลเดอร์ `3dcodebench-share` |
| `CERTIFICATE_VERIFY_FAILED` ตอน `fetch_tasks.py` | Python จาก python.org บน Mac: เปิด `Install Certificates.command` ในโฟลเดอร์ Python ใน Applications |

## ข้อจำกัด

- สคริปต์ที่โมเดลเขียนจะถูกรันบนเครื่องคุณ มีตัวตรวจแบบ static แต่ **ไม่ใช่ sandbox** ควรรันในบัญชีผู้ใช้หรือเครื่องที่ไม่มีไฟล์สำคัญ
- ตัวตรวจเข้มกว่าที่ใช้ทำผลในรายงาน: ตรวจสคริปต์เก่า 465 ไฟล์ซ้ำ มี 2 ไฟล์ (รอบ single เก่า) ที่จะถูกปฏิเสธเพิ่ม เพราะอ่าน/เขียนไฟล์รูป
- รอบ Coder + Reviewer ช้า ราว 30-50 นาทีต่อข้อ (ดูจากสองข้อ)
- ยังไม่มีสคริปต์สร้างตารางคะแนน `CD_yaw` สูตรอยู่ที่ `3dcodebench/metrics/shape_chamfer.py` ซึ่งหาเฉลยคนละตำแหน่งกับ `reference/`
- การเทียบ single-shot กับ Coder + Reviewer ยังแยกผลของการแบ่ง role ไม่ได้ เพราะ Reviewer ได้เห็น error และค้นเอกสารด้วย
- อย่ารัน `--split test` จนกว่าจะล็อก prompt และ tool แล้ว
- `src/sample_categories.py` สร้าง `data/splits.json` ซ้ำได้ (จะเขียนทับ) และ `src/gen_api_index.py` สร้างเอกสาร API ใน `prompts/` ปกติไม่ต้องรันทั้งสองตัว
