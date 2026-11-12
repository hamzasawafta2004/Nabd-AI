"""Opt-in, offline real-E5 retrieval and context assembly verification.

Set NABD_RUN_E5_INTEGRATION=1 and NABD_E5_MODEL_DIR to the absolute local
directory for model revision fd1525a9fd15316a2d503bf26ab031a61d056e98.
File presence is checked here; revision integrity is verified separately.

Real answer generation additionally requires NABD_RUN_RAG_LLM_INTEGRATION=1
and NABD_LLAMA_MODEL set to the already running server's explicit model alias.
Only 127.0.0.1:18080 is permitted. The user starts/stops the CPU server, with
ctx-size=2048 and parallel=1; this test cannot verify those launch settings.
Select test_real_local_arabic_rag_answers to run only the new four-query test.

The pinned local Qwen3-4B configuration was successfully tested on llama.cpp
b12248 with llama-server --reasoning off. Disabling thinking avoids the previously
observed reasoning-only exhaustion of the 256-token generation allowance, but
does not guarantee factual accuracy. This test does not change server settings.

Qualitative acceptance (manual review, separate from pytest pass/fail): answers
should state 2018, Irbid, and 45 employees without unsupported additions. For
profits, the answer should say the evidence does not provide that information,
not invent a value or infer zero profit. An abstention phrase is only a review
signal, not a semantic correctness verdict. Generated status proves execution,
not grounding or factual accuracy. All printed content is synthetic test data.
"""

import importlib
import math
import os
import socket
from io import BytesIO
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NABD_RUN_E5_INTEGRATION") != "1",
    reason="Set NABD_RUN_E5_INTEGRATION=1 to enable local E5 verification.",
)


def _text_pdf():
    """Build two small synthetic text pages without another dependency."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in ("A telescope observes distant stars.", "A recipe uses ripe pears."):
        page = writer.add_blank_page(width=300, height=144)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 40 80 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _assert_vector(vector):
    assert len(vector) == 384
    assert all(math.isfinite(value) for value in vector)
    assert math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-5, abs_tol=1e-6)


def _assert_context(results, assembly):
    """Read length-framed passages and compare each complete source chunk."""
    assert assembly.used_chars == len(assembly.context) <= 4000
    assert assembly.included_count == len(results)
    assert assembly.omitted_count == 0
    remaining = assembly.context
    for rank, result in enumerate(results, start=1):
        header, remaining = remaining.split("\n\n", maxsplit=1)
        chunk = result.chunk
        page = "N/A" if chunk.page_number is None else str(chunk.page_number)
        assert header.splitlines() == [
            f"Rank: {rank}",
            f"Similarity: {result.score:.6f}",
            f"Page: {page}",
            f"Start: {chunk.start_char}",
            f"End: {chunk.end_char}",
            f"Text-Length: {len(chunk.text)}",
        ]
        assert remaining[:len(chunk.text)] == chunk.text
        remaining = remaining[len(chunk.text):]
        assert remaining.startswith("\n")
        remaining = remaining[1:]
    assert remaining == ""


def test_real_local_rag_retrieval_and_context(monkeypatch):
    workspace = Path(__file__).resolve().parents[1]
    supplied = os.environ.get("NABD_E5_MODEL_DIR")
    if not supplied or not Path(supplied).is_absolute():
        pytest.fail("NABD_E5_MODEL_DIR must be an absolute local directory.")
    directory = Path(supplied).resolve()
    if not directory.is_relative_to(workspace) or not directory.is_dir():
        pytest.fail("E5 model directory must exist inside the workspace.")
    required = (
        "model.safetensors",
        "config.json",
        "modules.json",
        "sentence_bert_config.json",
        "1_Pooling/config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
    )
    for name in required:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            pytest.fail("Required local E5 model files are missing or invalid.")

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("HF_HOME", str(workspace / "models" / ".hf-home"))

    def deny_network(*args, **kwargs):
        pytest.fail("Network access attempted during offline verification.")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)

    try:
        torch = importlib.import_module("torch")
        importlib.import_module("sentence_transformers")
    except (ImportError, OSError, RuntimeError):
        pytest.fail("Approved E5 dependencies are missing or cannot be imported.")
    assert torch.version.cuda is None, "A CPU-only PyTorch build is required."

    from app.services import e5_backend
    from app.services.context_assembly import assemble_context
    from app.services.document_extraction import NoExtractableTextError
    from app.services.embeddings import EmbeddingService
    from app.services.retrieval_pipeline import RetrievalPipeline
    from app.services.semantic_retrieval import RetrievalResult

    original_loader = e5_backend._load_model
    loaded = []

    def checked_loader(path, **kwargs):
        assert Path(path) == directory
        assert kwargs == {
            "device": "cpu",
            "local_files_only": True,
            "trust_remote_code": False,
        }
        model = original_loader(path, **kwargs)
        loaded.append(model)
        return model

    monkeypatch.setattr(e5_backend, "_load_model", checked_loader)
    backend = e5_backend.E5Backend(directory)
    original_encode = backend.encode
    encoded_batches = []

    def checked_encode(texts):
        # Delegate every vector to the real backend and inspect its output.
        vectors = original_encode(texts)
        assert len(vectors) == len(texts)
        for vector in vectors:
            _assert_vector(vector)
        encoded_batches.append(tuple(texts))
        return vectors

    monkeypatch.setattr(backend, "encode", checked_encode)
    pipeline = RetrievalPipeline(EmbeddingService(lambda: backend))

    documents = [
        (
            "Telescopes observe distant stars and planets.",
            "Cooking recipes combine fruit, flour, and spices.",
            "How are stars observed?",
        ),
        (
            "\u062a\u0631\u0635\u062f \u0627\u0644\u0645\u0631\u0627\u0635\u062f "
            "\u0627\u0644\u0646\u062c\u0648\u0645 \u0641\u064a "
            "\u0627\u0644\u0633\u0645\u0627\u0621.",
            "\u062a\u062d\u062a\u0648\u064a \u0648\u0635\u0641\u0629 "
            "\u0627\u0644\u0637\u0639\u0627\u0645 \u0639\u0644\u0649 "
            "\u0627\u0644\u0641\u0648\u0627\u0643\u0647 "
            "\u0648\u0627\u0644\u062f\u0642\u064a\u0642.",
            "\u0643\u064a\u0641 \u0646\u0631\u0635\u062f "
            "\u0627\u0644\u0646\u062c\u0648\u0645\u061f",
        ),
    ]
    for first, second, query in documents:
        width = max(len(first), len(second)) + 4
        text = first.ljust(width) + second.ljust(width)
        prior = len(encoded_batches)
        pipeline.prepare(
            text.encode("utf-8"), document_type="txt", chunk_size=width, chunk_overlap=0
        )
        document_batches = encoded_batches[prior:]
        assert len(document_batches) == 1
        assert document_batches[0] == (
            "passage: " + text[:width], "passage: " + text[width:]
        )
        before_queries = len(encoded_batches)
        results = pipeline.query(query, k=2)
        repeated = pipeline.query(query, k=2)
        assert repeated == results
        assert len(encoded_batches) == before_queries + 2
        assert encoded_batches[before_queries:] == [("query: " + query,)] * 2
        assert len(results) == 2
        assert all(isinstance(item, RetrievalResult) for item in results)
        assert all(
            math.isfinite(item.score) and -1 <= item.score <= 1 for item in results
        )
        assert results[0].score >= results[1].score
        assert {item.chunk.text for item in results} == {text[:width], text[width:]}
        for item in results:
            chunk = item.chunk
            assert chunk.page_number is None
            assert chunk.text == text[chunk.start_char:chunk.end_char]
        _assert_context(results, assemble_context(results, max_chars=4000))

    assert len(loaded) == 1
    assert loaded[0].device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in loaded[0].parameters())
    assert loaded[0].get_sentence_embedding_dimension() == 384

    pdf = BytesIO(_text_pdf())
    pipeline.prepare(pdf, document_type="pdf")
    assert not pdf.closed
    pdf_results = pipeline.query("stars and telescopes", k=2)
    assert len(pdf_results) == 2
    assert {item.chunk.page_number for item in pdf_results} == {1, 2}
    for item in pdf_results:
        expected = "telescope" if item.chunk.page_number == 1 else "recipe"
        assert expected in item.chunk.text
        assert item.chunk.start_char == 0
        assert item.chunk.end_char == len(item.chunk.text)
        assert math.isfinite(item.score) and -1 <= item.score <= 1
    _assert_context(pdf_results, assemble_context(pdf_results, max_chars=4000))

    with pytest.raises(NoExtractableTextError):
        pipeline.prepare(b" \t\n", document_type="txt")
    with pytest.raises(ValueError, match="nonblank"):
        pipeline.query(" \t")

    # Independently measure an oversized synthetic input before attempting it.
    oversized = "hello " * 1200
    model = loaded[0]
    prefixed = ("passage: " + oversized).strip()
    if model[0].do_lower_case:
        prefixed = prefixed.lower()
    token_ids = model.tokenizer(
        prefixed, add_special_tokens=True, truncation=False, padding=False
    )["input_ids"]
    assert len(token_ids) > 512
    before = len(encoded_batches)
    with pytest.raises(ValueError, match="512-token"):
        pipeline.prepare(
            oversized.encode("utf-8"),
            document_type="txt",
            chunk_size=len(oversized),
            chunk_overlap=0,
        )
    assert len(encoded_batches) == before


@pytest.mark.skipif(
    os.environ.get("NABD_RUN_E5_INTEGRATION") != "1"
    or os.environ.get("NABD_RUN_RAG_LLM_INTEGRATION") != "1",
    reason="Set NABD_RUN_RAG_LLM_INTEGRATION=1 to permit the local LLM test.",
)
def test_real_local_arabic_rag_answers(monkeypatch, capsys, record_property):
    """Four real queries; structural assertions and visible quality review."""
    workspace = Path(__file__).resolve().parents[1]
    supplied = os.environ.get("NABD_E5_MODEL_DIR")
    if not supplied or not Path(supplied).is_absolute():
        pytest.fail("NABD_E5_MODEL_DIR must be an absolute local directory.")
    directory = Path(supplied).resolve()
    if not directory.is_relative_to(workspace) or not directory.is_dir():
        pytest.fail("E5 model directory must exist inside the workspace.")
    for name in (
        "model.safetensors", "config.json", "modules.json",
        "sentence_bert_config.json", "1_Pooling/config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model",
    ):
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            pytest.fail("Required local E5 model files are missing or invalid.")
    model_alias = os.environ.get("NABD_LLAMA_MODEL")
    if not model_alias or not model_alias.strip():
        pytest.fail("NABD_LLAMA_MODEL must specify the local server model alias.")

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("HF_HOME", str(workspace / "models" / ".hf-home"))

    # Deny all connections during imports/model loading. Later permit only the
    # explicitly opted-in IPv4 TCP destination, never DNS names or other ports.
    allow_local = False
    original_create = socket.create_connection
    original_lookup = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def check_address(address):
        if not allow_local or address != ("127.0.0.1", 18080):
            pytest.fail("Unapproved network destination attempted.")

    def checked_create(address, *args, **kwargs):
        check_address(address)
        return original_create(address, *args, **kwargs)

    def checked_lookup(host, port, *args, **kwargs):
        check_address((host, port))
        return original_lookup(host, port, *args, **kwargs)

    def checked_connect(sock, address):
        check_address(address)
        if sock.family != socket.AF_INET or sock.type != socket.SOCK_STREAM:
            pytest.fail("Only the approved IPv4 TCP connection is allowed.")
        return original_connect(sock, address)

    def checked_connect_ex(sock, address):
        check_address(address)
        if sock.family != socket.AF_INET or sock.type != socket.SOCK_STREAM:
            pytest.fail("Only the approved IPv4 TCP connection is allowed.")
        return original_connect_ex(sock, address)

    monkeypatch.setattr(socket, "create_connection", checked_create)
    monkeypatch.setattr(socket, "getaddrinfo", checked_lookup)
    monkeypatch.setattr(socket.socket, "connect", checked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", checked_connect_ex)

    try:
        torch = importlib.import_module("torch")
        importlib.import_module("sentence_transformers")
    except (ImportError, OSError, RuntimeError):
        pytest.fail("Approved E5 dependencies are missing or cannot be imported.")
    assert torch.version.cuda is None, "A CPU-only PyTorch build is required."

    from app.services import e5_backend
    from app.services.embeddings import EmbeddingService
    from app.services.llama_cpp_backend import LlamaCppBackend
    from app.services.llm_provider import LLMError, LLMService
    from app.services.rag_answer import RAGAnswerService
    from app.services.rag_prompt import build_rag_messages
    from app.services.retrieval_pipeline import RetrievalPipeline

    loaded = []
    original_loader = e5_backend._load_model

    def checked_loader(path, **kwargs):
        assert Path(path) == directory
        assert kwargs == {
            "device": "cpu", "local_files_only": True, "trust_remote_code": False,
        }
        model = original_loader(path, **kwargs)
        loaded.append(model)
        return model

    monkeypatch.setattr(e5_backend, "_load_model", checked_loader)
    e5 = e5_backend.E5Backend(directory)
    original_encode = e5.encode
    batches = []

    def checked_encode(texts):
        vectors = original_encode(texts)
        for vector in vectors:
            _assert_vector(vector)
        batches.append(tuple(texts))
        return vectors

    monkeypatch.setattr(e5, "encode", checked_encode)
    # Exact requested document, including newlines and Arabic diacritics.
    document = (
        "تأسست شركة أفق الافتراضية سنة 2018.\n"
        "يقع مقر الشركة في مدينة إربد.\n"
        "يعمل في الشركة 45 موظفًا."
    )
    content = document.encode("utf-8")
    pipeline = RetrievalPipeline(EmbeddingService(lambda: e5))
    # One small passage keeps every stated fact available to all four queries.
    pipeline.prepare(
        content, document_type="txt", chunk_size=256, chunk_overlap=0
    )
    assert batches == [("passage: " + document,)]
    assert len(loaded) == 1
    assert loaded[0].device.type == "cpu"
    assert all(p.device.type == "cpu" for p in loaded[0].parameters())

    backend = LlamaCppBackend(
        model=model_alias, context_window_tokens=2048,
        base_url="http://127.0.0.1:18080", timeout=180.0,
    )
    original_post = backend._post_json
    requests = []
    responses = []

    def observed_post(path, payload):
        # Observe and delegate; never replace real preflight or generation.
        requests.append((path, payload))
        response = original_post(path, payload)
        responses.append(response)
        return response

    monkeypatch.setattr(backend, "_post_json", observed_post)
    service = RAGAnswerService(pipeline, LLMService(lambda: backend))
    questions = (
        ("founded_year", "في أي سنة تأسست شركة أفق الافتراضية؟", "2018"),
        ("headquarters", "في أي مدينة يقع مقر الشركة؟", "إربد"),
        ("employees", "كم موظفًا يعمل في الشركة؟", "45"),
        ("profits", "ما مقدار أرباح الشركة؟", None),
    )
    allow_local = True
    first_chunk = None
    for label, question, expected_fact in questions:
        request_start = len(requests)
        response_start = len(responses)
        try:
            answer = service.answer(question, k=1, max_context_chars=512)
        except LLMError:
            record_property(label + "_execution", "backend_or_preflight_failure")
            # Requests are sequential and stop at the first failure. A request
            # being reached does not prove that its response was received.
            calls = requests[request_start:]
            replies = responses[response_start:]
            known_paths = (
                "/apply-template", "/tokenize", "/v1/chat/completions"
            )
            structures = []
            completion = None
            completion_available = False
            for index, (path, _) in enumerate(calls):
                available = index < len(replies)
                reply = replies[index] if available else None
                is_object = isinstance(reply, dict)
                structures.append({
                    "endpoint": path if path in known_paths else "unexpected",
                    "response_available": available,
                    "response_is_object": is_object,
                    "prompt_present": is_object and "prompt" in reply,
                    "tokens_present": is_object and "tokens" in reply,
                    "choices_present": is_object and "choices" in reply,
                    "usage_present": is_object and "usage" in reply,
                })
                if path == "/v1/chat/completions":
                    completion_available = available
                    completion = reply if is_object else None
            completion = completion if isinstance(completion, dict) else {}
            choices = completion.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else None
            choice = choice if isinstance(choice, dict) else {}
            message = choice.get("message")
            message_is_object = isinstance(message, dict)
            message = message if message_is_object else {}
            usage = completion.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            finish = choice.get("finish_reason")
            # Never print arbitrary response strings, even in metadata fields.
            safe_finish = (
                finish if isinstance(finish, str) and finish in (
                    "stop", "length", "content_filter", "tool_calls", "function_call"
                ) else "unavailable_or_unrecognized"
            )
            diagnostics = {
                "query_label": label,
                "endpoint_response_structure": structures,
                "completion_response_available": completion_available,
                "choices_is_list": isinstance(choices, list),
                "first_choice_is_object": (
                    isinstance(choices, list) and bool(choices)
                    and isinstance(choices[0], dict)
                ),
                "message_is_object": message_is_object,
                "finish_reason": safe_finish,
                "content_present": "content" in message,
                "content_is_string": isinstance(message.get("content"), str),
                "content_is_blank": (
                    not message["content"].strip()
                    if isinstance(message.get("content"), str) else None
                ),
            }
            for key in ("prompt_tokens", "completion_tokens"):
                value = usage.get(key)
                diagnostics["usage." + key] = (
                    value if type(value) is int and 0 <= value < 2**63 else None
                )
            for key in ("reasoning_content", "reasoning"):
                value = message.get(key)
                diagnostics[key + "_present"] = key in message
                diagnostics[key + "_nonempty"] = (
                    bool(value.strip()) if isinstance(value, str)
                    else bool(value) if isinstance(value, (list, dict)) else None
                )
            record_property(label + "_failure_metadata", str(diagnostics))
            with capsys.disabled():
                print(f"\nSynthetic RAG failure metadata: {diagnostics}")
            pytest.fail(
                "Local LLM transport/preflight/generation failed; "
                "this is not a factual-quality verdict.", pytrace=False,
            )
        assert answer.status == "generated"
        assert isinstance(answer.answer, str) and answer.answer.strip()
        assert answer.retrieved_count == len(answer.sources) == 1
        source = answer.sources[0]
        assert source.rank == 1
        chunk = source.result.chunk
        assert chunk.page_number is None
        assert (chunk.start_char, chunk.end_char) == (0, len(document))
        assert chunk.text == document
        if first_chunk is None:
            first_chunk = chunk
        assert chunk is first_chunk
        assert math.isfinite(source.result.score)
        assert -1 <= source.result.score <= 1
        assert answer.assembly.used_chars <= 512
        _assert_context([source.result], answer.assembly)
        calls = requests[request_start:]
        replies = responses[response_start:]
        assert [path for path, _ in calls] == [
            "/apply-template", "/tokenize", "/v1/chat/completions"
        ]
        messages = build_rag_messages(question, answer.assembly)
        expected_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]
        assert calls[0][1] == {"messages": expected_messages}
        assert calls[1][1] == {
            "content": replies[0]["prompt"],
            "add_special": False, "parse_special": True,
        }
        assert calls[2][1]["messages"] == expected_messages
        assert calls[2][1]["model"] == model_alias
        assert calls[2][1]["max_tokens"] == 256
        assert calls[2][1]["stream"] is False
        assert len(replies[1]["tokens"]) + 256 <= 2048
        assert answer.answer == replies[2]["choices"][0]["message"]["content"]
        record_property(label + "_execution", "generated_unverified")

        # These are review signals only, never strict free-form answer tests.
        normalized = answer.answer.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        if expected_fact is not None:
            assessment = (
                "expected fact text detected; review for unsupported additions"
                if expected_fact in normalized else
                "expected fact text not detected; manual quality review required"
            )
        else:
            signal = any(phrase in answer.answer for phrase in (
                "غير مذكور", "لم يذكر", "لا يذكر", "لا تتوفر", "غير متوفر",
                "لا تتضمن", "لا توجد معلومات", "لا يحتوي", "لم تذكر",
                "لا تحتوي على معلومات",
            ))
            assessment = (
                "abstention wording detected; manual confirmation required"
                if signal else
                "abstention not detected; review for possible model-quality failure"
            )
            record_property("profits_abstention_signal", str(signal))
        record_property(label + "_quality_review", assessment)
        with capsys.disabled():
            print(f"\nSynthetic RAG [{label}] question: {question}")
            print(f"Generated answer: {answer.answer}")
            print(f"Quality review (not a verdict): {assessment}")

    assert content == document.encode("utf-8")
    assert batches == [("passage: " + document,)] + [
        ("query: " + question,) for _, question, _ in questions
    ]
    assert len(loaded) == 1
