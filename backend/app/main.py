import asyncio
import json
import uuid
from datetime import datetime, timedelta
from typing import Optional, Dict

import aiosqlite
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from minio import Minio
from minio.error import S3Error

app = FastAPI(title="Talking Avatar API")

# مسیر دیتابیس
DB_PATH = "/app/data/tasks.db"

# MinIO Client
minio_client = Minio(
    "minio:9000",
    access_key="admin",
    secret_key="password123",
    secure=False,
)

# URL سرویس‌ها
WHISPER_URL = "http://whisper:9000"
XTTS_URL = "http://xtts:80"
SADTALKER_URL = "http://sadtalker:8000"
AVATAR_GEN_URL = "http://avatar_generator:7860/sdapi/v1"
OLLAMA_URL = "http://host.docker.internal:11434"

BUCKET_NAME = "uploads"

# ایجاد باکت اگر وجود نداشته باشه
try:
    if not minio_client.bucket_exists(BUCKET_NAME):
        minio_client.make_bucket(BUCKET_NAME)
except S3Error:
    pass

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'running',
                progress INTEGER DEFAULT 0,
                message TEXT DEFAULT 'در حال شروع...',
                result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        await db.commit()

@app.on_event("startup")
async def startup():
    await init_db()

# توابع دیتابیس
async def create_task(task_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("INSERT INTO tasks (task_id) VALUES (?)", (task_id,))
        await db.commit()

async def update_task(task_id: str, progress: Optional[int] = None, message: Optional[str] = None,
                      status: Optional[str] = None, result: Optional[dict] = None):
    async with aiosqlite.connect(DB_PATH) as db:
        updates = []
        params = []
        if progress is not None:
            updates.append("progress = ?")
            params.append(progress)
        if message is not None:
            updates.append("message = ?")
            params.append(message)
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if result is not None:
            updates.append("result = ?")
            params.append(json.dumps(result))
        if updates:
            query = f"UPDATE tasks SET {', '.join(updates)} WHERE task_id = ?"
            params.append(task_id)
            await db.execute(query, params)
            await db.commit()

async def get_task(task_id: str) -> Optional[Dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)) as cursor:
            row = await cursor.fetchone()
            if row:
                data = dict(row)
                if data["result"]:
                    data["result"] = json.loads(data["result"])
                return data
    return None

async def stream_progress(task_id: str):
    while True:
        task = await get_task(task_id)
        if not task:
            yield f"data: {json.dumps({'error': 'Task not found'})}\n\n"
            break

        payload = {
            "progress": task["progress"],
            "message": task["message"],
            "status": task["status"]
        }
        if task["result"]:
            payload["result"] = task["result"]

        yield f"data: {json.dumps(payload)}\n\n"

        if task["status"] in ["completed", "failed"]:
            break
        await asyncio.sleep(1)

@app.get("/stream/{task_id}")
async def stream(task_id: str):
    return StreamingResponse(stream_progress(task_id), media_type="text/event-stream")

# Route 1: Voice → Text → LLM → TTS
@app.post("/voice-to-response")
async def voice_to_response(audio: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    await create_task(task_id)

    async def process():
        try:
            await update_task(task_id, progress=10, message="آپلود صدا")

            content = await audio.read()
            input_filename = f"input_audio/{task_id}.wav"
            minio_client.put_object(BUCKET_NAME, input_filename, content, len(content))
            audio_url = minio_client.presigned_get_object(BUCKET_NAME, input_filename, expires=timedelta(days=1))

            await update_task(task_id, progress=25, message="تبدیل صدا به متن")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{WHISPER_URL}/asr", json={"audio_url": audio_url}, timeout=300)
                resp.raise_for_status()
                text = resp.json()["text"]

            await update_task(task_id, progress=45, message="تولید پاسخ توسط هوش مصنوعی")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
                    "model": "llama3", "prompt": text, "stream": False
                }, timeout=300)
                resp.raise_for_status()
                response_text = resp.json()["response"]

            await update_task(task_id, progress=70, message="تبدیل متن به صدا")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{XTTS_URL}/tts_to_audio/", json={
                    "text": response_text,
                    "speaker_wav": audio_url,
                    "language": "fa"
                }, timeout=300)
                resp.raise_for_status()
                tts_audio = resp.content

            output_filename = f"response_audio/{task_id}.wav"
            minio_client.put_object(BUCKET_NAME, output_filename, tts_audio, len(tts_audio))
            result_url = minio_client.presigned_get_object(BUCKET_NAME, output_filename, expires=timedelta(days=7))

            await update_task(task_id, progress=100, status="completed", message="تمام شد!",
                              result={"audio_url": result_url})

        except Exception as e:
            await update_task(task_id, status="failed", message=f"خطا: {str(e)}")

    asyncio.create_task(process())
    return {"task_id": task_id}

# Route 2: Create Avatar
@app.post("/create-avatar")
async def create_avatar(description: str = Form(...)):
    task_id = str(uuid.uuid4())
    await create_task(task_id)

    async def process():
        try:
            await update_task(task_id, progress=20, message="ساخت پرامپت حرفه‌ای")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
                    "model": "llama3",
                    "prompt": f"این توضیحات بیزینس را به یک پرامپت دقیق و حرفه‌ای برای ساخت تصویر آواتار تبدیل کن (فقط پرامپت را بنویس): {description}",
                    "stream": False
                })
                prompt = resp.json()["response"].strip().strip('"')

            await update_task(task_id, progress=60, message="تولید تصویر آواتار")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{AVATAR_GEN_URL}/txt2img", json={
                    "prompt": prompt,
                    "steps": 30,
                    "width": 512,
                    "height": 512
                })
                resp.raise_for_status()
                import base64
                image_base64 = resp.json()["images"][0]
                image_bytes = base64.b64decode(image_base64)

            output_filename = f"avatars/{task_id}.png"
            minio_client.put_object(BUCKET_NAME, output_filename, image_bytes, len(image_bytes))
            result_url = minio_client.presigned_get_object(BUCKET_NAME, output_filename, expires=timedelta(days=7))

            await update_task(task_id, progress=100, status="completed", result={"image_url": result_url})

        except Exception as e:
            await update_task(task_id, status="failed", message=f"خطا: {str(e)}")

    asyncio.create_task(process())
    return {"task_id": task_id}

# Route 3: Create Video
@app.post("/create-video")
async def create_video(image_url: str = Form(...), short_text: str = Form(...)):
    task_id = str(uuid.uuid4())
    await create_task(task_id)

    async def process():
        try:
            await update_task(task_id, progress=20, message="ساخت سناریو کامل ویدیو")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
                    "model": "llama3",
                    "prompt": f"این متن کوتاه را به یک سناریو کامل و جذاب برای ویدیو آواتار تبدیل کن: {short_text}",
                    "stream": False
                })
                scenario = resp.json()["response"]

            await update_task(task_id, progress=50, message="تولید صدای سناریو")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{XTTS_URL}/tts_to_audio/", json={
                    "text": scenario,
                    "language": "fa"
                })
                audio_bytes = resp.content

            audio_filename = f"video_audio/{task_id}.wav"
            minio_client.put_object(BUCKET_NAME, audio_filename, audio_bytes, len(audio_bytes))
            audio_url = minio_client.presigned_get_object(BUCKET_NAME, audio_filename, expires=timedelta(hours=2))

            await update_task(task_id, progress=80, message="تولید ویدیو صحبت‌کننده")
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{SADTALKER_URL}/generate", json={
                    "source_image": image_url,
                    "driven_audio": audio_url
                }, timeout=600)
                resp.raise_for_status()
                video_bytes = resp.content

            video_filename = f"videos/{task_id}.mp4"
            minio_client.put_object(BUCKET_NAME, video_filename, video_bytes, len(video_bytes))
            result_url = minio_client.presigned_get_object(BUCKET_NAME, video_filename, expires=timedelta(days=7))

            await update_task(task_id, progress=100, status="completed", result={"video_url": result_url})

        except Exception as e:
            await update_task(task_id, status="failed", message=f"خطا: {str(e)}")

    asyncio.create_task(process())
    return {"task_id": task_id}