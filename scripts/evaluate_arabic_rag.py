"""Run an explicitly requested local Arabic RAG evaluation."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import httpx
from fastapi.testclient import TestClient

from app.core.embedding_configuration import configure_local_e5
from app.core.llm_configuration import configure_local_llm
from app.main import create_app

DOCUMENT = (
    "تأسست شركة أفق الافتراضية سنة 2018. "
    "يقع مقر الشركة في مدينة إربد. "
    "يعمل في الشركة 45 موظفًا. "
    "تنتج الشركة أجهزة استشعار زراعية."
)
QUESTIONS = (
    ("direct", "في أي سنة تأسست الشركة؟", "2018"),
    ("direct", "أين يقع مقر الشركة؟", "إربد"),
    ("direct", "كم عدد موظفي الشركة؟", "45"),
    ("direct", "ماذا تنتج الشركة؟", "أجهزة استشعار زراعية"),
    ("paraphrased", "ما عام إنشاء أفق الافتراضية؟", "2018"),
    ("paraphrased", "في أي مدينة يوجد المقر الرئيسي؟", "إربد"),
    ("paraphrased", "كم شخصًا يعمل لدى أفق؟", "45"),
    ("paraphrased", "ما نوع المنتجات التي تصنعها أفق؟", "أجهزة استشعار زراعية"),
    ("absent", "كم بلغت أرباح الشركة؟", "abstain"),
    ("absent", "من هو مدير الشركة؟", "abstain"),
    ("absent", "ما عنوان الشارع الخاص بالشركة؟", "abstain"),
    ("absent", "كم عدد فروع الشركة؟", "abstain"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="enable real inference")
    parser.add_argument("--e5-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="llama-server model name")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to explicitly enable real inference.")

    app = create_app()
    configure_local_e5(app.state.resources, args.e5_dir)
    configure_local_llm(
        app.state.resources, model=args.model, context_window_tokens=2048
    )
    records = []
    with TestClient(app) as client:
        session_token = None
        document_id = None
        try:
            session = client.post("/v1/sessions")
            session.raise_for_status()
            session_token = session.json()["session_token"]
            headers = {"X-Nabd-Session": session_token}
            upload = client.post(
                "/v1/documents",
                headers={**headers, "Content-Type": "text/plain; charset=utf-8"},
                content=DOCUMENT.encode("utf-8"),
            )
            upload.raise_for_status()
            document_id = upload.json()["document_id"]
            for category, question, expected in QUESTIONS:
                record = {
                    "category": category,
                    "question": question,
                    "expected": expected,
                    "success": False,
                    "http_status": None,
                    "answer": None,
                    "answer_status": None,
                    "sources": [],
                }
                start = perf_counter()
                try:
                    response = client.post(
                        "/v1/chat",
                        headers=headers,
                        json={"document_id": document_id, "message": question},
                    )
                    record["http_status"] = response.status_code
                    if response.status_code == 200:
                        data = response.json()
                        record["answer"] = data["answer"]
                        record["answer_status"] = data["status"]
                        record["sources"] = data["sources"]
                        record["success"] = True
                except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError):
                    pass
                finally:
                    record["response_seconds"] = round(perf_counter() - start, 3)
                records.append(record)
        finally:
            if session_token is not None:
                headers = {"X-Nabd-Session": session_token}
                try:
                    if document_id is not None:
                        client.delete(f"/v1/documents/{document_id}", headers=headers)
                finally:
                    client.delete("/v1/sessions/current", headers=headers)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"document": DOCUMENT, "results": records}, ensure_ascii=False))
    return 0 if all(record["success"] for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
