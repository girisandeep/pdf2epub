"""AWS Lambda handlers for pdf2epub conversion service."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")

BUCKET = os.environ.get("BUCKET", "pdf2epub-files")
JOBS_TABLE = os.environ.get("JOBS_TABLE", "pdf2epub-jobs")
USERS_TABLE = os.environ.get("USERS_TABLE", "pdf2epub-users")
MAX_PAGES = int(os.environ.get("MAX_PAGES", "500"))
UPLOAD_EXPIRY = 900  # 15 min
DOWNLOAD_EXPIRY = 3600  # 1 hour
COST_PER_PAGE = 1  # 1 credit = 1 page


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _response(status: int, body: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type,X-Api-Key",
        },
        "body": json.dumps(body),
    }


def _get_user(api_key: str) -> dict | None:
    table = dynamodb.Table(USERS_TABLE)
    resp = table.get_item(Key={"api_key": api_key})
    return resp.get("Item")


def _deduct_credits(api_key: str, amount: int) -> bool:
    """Atomically deduct credits. Returns False if insufficient."""
    table = dynamodb.Table(USERS_TABLE)
    try:
        table.update_item(
            Key={"api_key": api_key},
            UpdateExpression="SET credits = credits - :c",
            ConditionExpression="credits >= :c",
            ExpressionAttributeValues={":c": amount},
        )
        return True
    except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
        return False


def _refund_credits(api_key: str, amount: int) -> None:
    table = dynamodb.Table(USERS_TABLE)
    table.update_item(
        Key={"api_key": api_key},
        UpdateExpression="SET credits = credits + :c",
        ExpressionAttributeValues={":c": amount},
    )


def _auth(event: dict) -> tuple[dict | None, dict | None]:
    """Extract and validate API key. Returns (user, error_response)."""
    headers = event.get("headers") or {}
    api_key = headers.get("x-api-key") or headers.get("X-Api-Key")
    if not api_key:
        return None, _response(401, {"error": "Missing X-Api-Key header"})
    user = _get_user(api_key)
    if not user:
        return None, _response(401, {"error": "Invalid API key"})
    return user, None


# ---------------------------------------------------------------------------
# POST /convert  –  request a conversion
# ---------------------------------------------------------------------------

def request_upload(event, context):
    """Return a presigned URL for uploading a PDF, and create a job."""
    user, err = _auth(event)
    if err:
        return err

    body = json.loads(event.get("body") or "{}")
    filename = body.get("filename", "document.pdf")
    if not filename.lower().endswith(".pdf"):
        return _response(400, {"error": "filename must end with .pdf"})

    job_id = uuid.uuid4().hex[:12]
    s3_key = f"uploads/{user['api_key'][:8]}/{job_id}/{filename}"
    epub_key = f"results/{user['api_key'][:8]}/{job_id}/{os.path.splitext(filename)[0]}.epub"

    upload_url = s3.generate_presigned_url(
        "put_object",
        Params={
            "Bucket": BUCKET,
            "Key": s3_key,
            "ContentType": "application/pdf",
        },
        ExpiresIn=UPLOAD_EXPIRY,
    )

    table = dynamodb.Table(JOBS_TABLE)
    table.put_item(Item={
        "job_id": job_id,
        "api_key": user["api_key"],
        "status": "pending_upload",
        "s3_key": s3_key,
        "epub_key": epub_key,
        "filename": filename,
        "created_at": int(time.time()),
    })

    return _response(200, {
        "job_id": job_id,
        "upload_url": upload_url,
        "message": f"Upload your PDF to the URL, then POST /jobs/{job_id}/start",
    })


# ---------------------------------------------------------------------------
# POST /jobs/{id}/start  –  trigger conversion
# ---------------------------------------------------------------------------

def start_conversion(event, context):
    """Validate the uploaded PDF and trigger conversion."""
    user, err = _auth(event)
    if err:
        return err

    job_id = event["pathParameters"]["id"]
    table = dynamodb.Table(JOBS_TABLE)
    resp = table.get_item(Key={"job_id": job_id})
    job = resp.get("Item")

    if not job:
        return _response(404, {"error": "Job not found"})
    if job["api_key"] != user["api_key"]:
        return _response(403, {"error": "Not your job"})
    if job["status"] != "pending_upload":
        return _response(409, {"error": f"Job is already {job['status']}"})

    # Check the file exists and get its size
    try:
        head = s3.head_object(Bucket=BUCKET, Key=job["s3_key"])
    except s3.exceptions.ClientError:
        return _response(400, {"error": "PDF not uploaded yet"})

    size_mb = head["ContentLength"] / (1024 * 1024)
    if size_mb > 100:
        return _response(400, {"error": f"PDF too large ({size_mb:.0f}MB, max 100MB)"})

    # Count pages to estimate credit cost
    import tempfile, fitz
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        s3.download_fileobj(BUCKET, job["s3_key"], tmp)
        tmp.flush()
        doc = fitz.open(tmp.name)
        page_count = doc.page_count
        doc.close()

    if page_count > MAX_PAGES:
        return _response(400, {"error": f"PDF has {page_count} pages (max {MAX_PAGES})"})

    cost = page_count * COST_PER_PAGE
    if not _deduct_credits(user["api_key"], cost):
        return _response(402, {
            "error": "Insufficient credits",
            "credits_needed": cost,
            "credits_available": user.get("credits", 0),
            "page_count": page_count,
        })

    table.update_item(
        Key={"job_id": job_id},
        UpdateExpression="SET #s = :s, page_count = :p, credits_charged = :c, started_at = :t",
        ExpressionAttributeNames={"#s": "status"},
        ExpressionAttributeValues={
            ":s": "converting",
            ":p": page_count,
            ":c": cost,
            ":t": int(time.time()),
        },
    )

    # Invoke the converter Lambda asynchronously
    boto3.client("lambda").invoke(
        FunctionName=os.environ["CONVERT_FUNCTION"],
        InvocationType="Event",
        Payload=json.dumps({"job_id": job_id}),
    )

    return _response(202, {
        "job_id": job_id,
        "status": "converting",
        "page_count": page_count,
        "credits_charged": cost,
    })


# ---------------------------------------------------------------------------
# Converter (async Lambda, invoked by start_conversion)
# ---------------------------------------------------------------------------

def do_convert(event, context):
    """Actually convert the PDF to EPUB. Runs as a separate Lambda invocation."""
    job_id = event["job_id"]
    table = dynamodb.Table(JOBS_TABLE)
    job = table.get_item(Key={"job_id": job_id})["Item"]

    import tempfile
    from pdf2epub.converter import convert, ConversionOptions

    tmpdir = tempfile.mkdtemp()
    pdf_path = os.path.join(tmpdir, job["filename"])
    epub_path = os.path.join(tmpdir, os.path.splitext(job["filename"])[0] + ".epub")

    try:
        s3.download_file(BUCKET, job["s3_key"], pdf_path)
        report = convert(pdf_path, epub_path, ConversionOptions())

        s3.upload_file(
            epub_path, BUCKET, job["epub_key"],
            ExtraArgs={"ContentType": "application/epub+zip"},
        )

        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #s = :s, completed_at = :t, pages_converted = :p",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={
                ":s": "completed",
                ":t": int(time.time()),
                ":p": report.pages,
            },
        )
        logger.info("Job %s completed: %d pages", job_id, report.pages)

    except Exception as e:
        logger.exception("Job %s failed", job_id)
        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #s = :s, #e = :e, completed_at = :t",
            ExpressionAttributeNames={"#s": "status", "#e": "error"},
            ExpressionAttributeValues={
                ":s": "failed",
                ":e": str(e)[:500],
                ":t": int(time.time()),
            },
        )
        # Refund credits on failure
        _refund_credits(job["api_key"], job.get("credits_charged", 0))

    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# GET /jobs/{id}  –  check status / get download link
# ---------------------------------------------------------------------------

def get_job(event, context):
    """Return job status and download URL if complete."""
    user, err = _auth(event)
    if err:
        return err

    job_id = event["pathParameters"]["id"]
    table = dynamodb.Table(JOBS_TABLE)
    resp = table.get_item(Key={"job_id": job_id})
    job = resp.get("Item")

    if not job:
        return _response(404, {"error": "Job not found"})
    if job["api_key"] != user["api_key"]:
        return _response(403, {"error": "Not your job"})

    result = {
        "job_id": job_id,
        "status": job["status"],
        "filename": job.get("filename"),
        "page_count": job.get("page_count"),
        "credits_charged": job.get("credits_charged"),
        "created_at": job.get("created_at"),
    }

    if job["status"] == "completed":
        result["download_url"] = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": BUCKET, "Key": job["epub_key"]},
            ExpiresIn=DOWNLOAD_EXPIRY,
        )
    elif job["status"] == "failed":
        result["error"] = job.get("error")

    return _response(200, result)


# ---------------------------------------------------------------------------
# GET /me  –  account info
# ---------------------------------------------------------------------------

def get_account(event, context):
    """Return current user's credit balance."""
    user, err = _auth(event)
    if err:
        return err

    return _response(200, {
        "email": user.get("email"),
        "credits": user.get("credits", 0),
        "created_at": user.get("created_at"),
    })
