"""Streamlit multi-user multi-session RAG chatbot with Supabase (custom user table auth)."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
import httpx
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
def _resolve_repo_root() -> Path:
    """Resolve project root for .env / logo (monorepo or Streamlit Cloud repo root).

    Returns:
        Path: Directory containing ``.env`` or ``logo.png`` if found, else script dir.
    """
    script_dir = Path(__file__).resolve().parent
    if script_dir.name == "code" and len(script_dir.parents) >= 2:
        monorepo_root = script_dir.parents[2]
        if (monorepo_root / ".env").is_file() or (monorepo_root / "logo.png").is_file():
            return monorepo_root
    for base in (script_dir, *script_dir.parents[:2]):
        if (base / ".env").is_file() or (base / "logo.png").is_file():
            return base
    return script_dir


def _resolve_log_dir() -> Path | None:
    """Pick a writable log directory (Streamlit Cloud FS is read-only under /mount).

    Returns:
        Path | None: Writable log directory, or None to use console logging only.
    """
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "logs",
        _resolve_repo_root() / "logs",
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".write_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return directory
        except OSError:
            continue
    return None


REPO_ROOT = _resolve_repo_root()
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"

if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

CONFIG_KEYS = ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY")

# ---------------------------------------------------------------------------
# Logging (WARNING+)
# ---------------------------------------------------------------------------


def _setup_logging() -> logging.Logger:
    """Configure application logging to file and console (WARNING and above).

    On Streamlit Cloud the source tree is read-only; file logging falls back to
    ``/tmp`` or is skipped if no writable directory is available.

    Returns:
        logging.Logger: Logger for this app.
    """
    root = logging.getLogger()
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        ch.setFormatter(fmt)
        root.addHandler(ch)

        log_dir = _resolve_log_dir()
        if log_dir is not None:
            log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            log_path = log_dir / log_name
            try:
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fh.setLevel(logging.WARNING)
                fh.setFormatter(fmt)
                root.addHandler(fh)
            except OSError:
                pass

    root.setLevel(logging.WARNING)
    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("multiusers")


logger = _setup_logging()

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def remove_separators(text: str) -> str:
    """Remove markdown strikethrough, horizontal rules, and extra blank lines.

    Args:
        text: Raw assistant or user text.

    Returns:
        str: Cleaned text safe for display.
    """
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    """Format recent chat turns for RAG / chat context.

    Args:
        messages: Messages with ``role`` and ``content``.
        max_items: Max messages to include.

    Returns:
        str: Compact dialogue string.
    """
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str, context: str, memory_text: str
) -> list[SystemMessage | HumanMessage]:
    """Build LangChain messages for RAG answering.

    Args:
        question: User question.
        context: Retrieved document excerpts.
        memory_text: Prior dialogue summary string.

    Returns:
        list: Messages for the chat model.
    """
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: Any, user_q: str, answer: str) -> str:
    """Create markdown block with three suggested follow-up questions.

    Args:
        llm: Chat model.
        user_q: Original user question.
        answer: Assistant answer (may be truncated internally).

    Returns:
        str: Markdown section to append after the main answer.
    """
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""

    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _append_followup_questions(
    *,
    preferred_llm: Any | None,
    user_q: str,
    answer_without_follow: str,
    openai_key: str,
) -> str:
    """Append follow-up questions using the preferred model or gpt-4o-mini.

    Args:
        preferred_llm: Primary chat model if available.
        user_q: User question.
        answer_without_follow: Answer before follow-up block.
        openai_key: OpenAI API key for fallback.

    Returns:
        str: Markdown suffix.
    """
    if preferred_llm is not None:
        extra = _generate_followup_section(preferred_llm, user_q, answer_without_follow)
        if extra.strip():
            return extra
    if openai_key:
        mini = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=openai_key)
        return _generate_followup_section(mini, user_q, answer_without_follow)
    return ""


def _read_secret(key: str) -> str:
    """Read a config value from Streamlit secrets if present.

    Args:
        key: Secret / env variable name.

    Returns:
        str: Trimmed value or empty string.
    """
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def load_and_apply_config() -> dict[str, bool]:
    """Load API keys (st.secrets first, then .env) and apply to os.environ.

    Returns:
        dict: Keys mapped to whether each required value is present.
    """
    status: dict[str, bool] = {}
    for key in CONFIG_KEYS:
        value = _read_secret(key) or os.getenv(key, "").strip()
        if value:
            os.environ[key] = value
        status[key] = bool(value)
    return status


def get_env_status() -> dict[str, bool]:
    """Return whether required configuration values are present.

    Returns:
        dict: Keys OPENAI_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY mapped to bool.
    """
    return {k: bool(os.getenv(k, "").strip()) for k in CONFIG_KEYS}


def _is_retryable_network_error(exc: BaseException) -> bool:
    """Return True if the exception is likely a transient TLS/HTTP transport error.

    Args:
        exc: Raised exception (often from httpx under supabase-py).

    Returns:
        bool: Whether to retry the request.
    """
    if isinstance(
        exc,
        (
            httpx.ReadError,
            httpx.WriteError,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
        ),
    ):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and isinstance(cause, BaseException):
        if _is_retryable_network_error(cause):
            return True
    text = str(exc).lower()
    if "ssl" in text or "decryption_failed" in text or "bad record mac" in text:
        return True
    return False


def supabase_execute_with_retry(
    action: Callable[[], Any], *, attempts: int = 5, base_sleep: float = 0.6
) -> Any:
    """Run a Supabase/PostgREST call with exponential backoff on transient network errors.

    Args:
        action: Zero-argument callable that performs one request.
        attempts: Maximum tries including the first.
        base_sleep: Initial backoff seconds before the second try.

    Returns:
        Any: The return value of ``action``.

    Raises:
        Exception: The last error if non-retryable or retries are exhausted.
    """
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i < attempts - 1 and _is_retryable_network_error(exc):
                time.sleep(base_sleep * (2**i))
                continue
            raise
    raise last  # type: ignore[misc]


def get_supabase_client() -> Client | None:
    """Create Supabase client if configuration is available.

    Returns:
        Client | None: Supabase client, or None if misconfigured.
    """
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        return None
    return create_client(url, key)


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt.

    Args:
        password: User password.

    Returns:
        str: bcrypt hash string.
    """
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a bcrypt hash.

    Args:
        password: User password.
        password_hash: Stored hash.

    Returns:
        bool: True if the password matches.
    """
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def register_user(sb: Client, login_id: str, password: str) -> tuple[bool, str]:
    """Register a new user in the ``user`` table.

    Args:
        sb: Supabase client.
        login_id: Unique login identifier.
        password: Plaintext password (hashed before storage).

    Returns:
        tuple[bool, str]: Success flag and message for the UI.
    """
    login_id = login_id.strip()
    if len(login_id) < 3:
        return False, "아이디는 3자 이상이어야 합니다."
    if len(password) < 6:
        return False, "비밀번호는 6자 이상이어야 합니다."

    existing = (
        sb.table("user").select("id").eq("login_id", login_id).limit(1).execute()
    )
    if existing.data:
        return False, "이미 사용 중인 아이디입니다."

    pw_hash = hash_password(password)
    sb.table("user").insert({"login_id": login_id, "password_hash": pw_hash}).execute()
    return True, "회원가입이 완료되었습니다. 로그인해 주세요."


def authenticate_user(sb: Client, login_id: str, password: str) -> tuple[str | None, str]:
    """Authenticate by login_id and password.

    Args:
        sb: Supabase client.
        login_id: Login identifier.
        password: Plaintext password.

    Returns:
        tuple[str | None, str]: User UUID on success, or None and an error message.
    """
    login_id = login_id.strip()
    res = (
        sb.table("user")
        .select("id,password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    rows = res.data or []
    if not rows:
        return None, "아이디 또는 비밀번호가 올바르지 않습니다."
    row = rows[0]
    if not verify_password(password, str(row.get("password_hash") or "")):
        return None, "아이디 또는 비밀번호가 올바르지 않습니다."
    return str(row["id"]), ""


def session_belongs_to_user(sb: Client, session_id: str, user_id: str) -> bool:
    """Check whether a session row belongs to the given user.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: User UUID string.

    Returns:
        bool: True if the session exists for this user.
    """
    res = (
        sb.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(res.data)


def _parse_embedding_value(raw: Any) -> list[float] | None:
    """Parse embedding returned from Supabase / JSON into a float list.

    Args:
        raw: list, str, or other.

    Returns:
        list[float] | None: Parsed vector or None.
    """
    if raw is None:
        return None
    if isinstance(raw, list):
        try:
            return [float(x) for x in raw]
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return [float(x) for x in json.loads(s)]
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
    return None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        float: Cosine similarity in [-1, 1], or 0.0 on degenerate input.
    """
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def list_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    """List chat sessions for a user ordered by recent activity.

    Args:
        sb: Supabase client.
        user_id: Owner user UUID string.

    Returns:
        list[dict]: Rows with id, title, updated_at.
    """
    res = (
        sb.table("chat_sessions")
        .select("id,title,updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def create_session_row(sb: Client, user_id: str, title: str) -> str:
    """Insert a new session row and return its id.

    Args:
        sb: Supabase client.
        user_id: Owner user UUID string.
        title: Session title.

    Returns:
        str: New session UUID string.
    """
    new_id = str(uuid.uuid4())
    sb.table("chat_sessions").insert(
        {"id": new_id, "user_id": user_id, "title": title}
    ).execute()
    return new_id


def touch_session(sb: Client, session_id: str, user_id: str) -> None:
    """Update session ``updated_at`` timestamp for the owning user.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
    """
    sb.table("chat_sessions").update(
        {"updated_at": datetime.now(timezone.utc).isoformat()}
    ).eq("id", session_id).eq("user_id", user_id).execute()


def replace_messages(
    sb: Client, session_id: str, user_id: str, messages: list[dict[str, str]]
) -> None:
    """Replace all chat messages for a session with the given list.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        messages: Chat messages (role/content).
    """
    sb.table("chat_messages").delete().eq("session_id", session_id).eq(
        "user_id", user_id
    ).execute()
    if not messages:
        return
    rows = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": m["role"],
            "content": m["content"],
        }
        for m in messages
    ]
    sb.table("chat_messages").insert(rows).execute()


def load_messages(sb: Client, session_id: str, user_id: str) -> list[dict[str, str]]:
    """Load ordered chat messages for a session owned by the user.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.

    Returns:
        list[dict]: Messages with role/content.
    """
    if not session_belongs_to_user(sb, session_id, user_id):
        return []
    res = (
        sb.table("chat_messages")
        .select("role,content,created_at,id")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("id")
        .execute()
    )
    rows = res.data or []
    out: list[dict[str, str]] = []
    for row in rows:
        out.append(
            {
                "role": str(row.get("role") or ""),
                "content": str(row.get("content") or ""),
            }
        )
    return out


def delete_session(sb: Client, session_id: str, user_id: str) -> None:
    """Delete a session and dependent rows (FK cascade) for the owning user.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
    """
    sb.table("chat_sessions").delete().eq("id", session_id).eq("user_id", user_id).execute()


def list_vector_filenames(sb: Client, session_id: str, user_id: str) -> list[str]:
    """Return distinct file names in vector_documents for a user-owned session.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.

    Returns:
        list[str]: Distinct file_name values.
    """
    if not session_belongs_to_user(sb, session_id, user_id):
        return []
    res = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names: set[str] = set()
    for row in res.data or []:
        fn = row.get("file_name")
        if fn:
            names.add(str(fn))
    return sorted(names)


def generate_session_title(llm: ChatOpenAI, first_user: str, first_assistant: str) -> str:
    """Generate a short Korean session title from the first Q&A pair.

    Args:
        llm: Chat model (gpt-4o-mini).
        first_user: First user message.
        first_assistant: First assistant message.

    Returns:
        str: Title (single line, max ~80 chars).
    """
    prompt = (
        "다음은 챗봇의 첫 질문과 첫 답변입니다. 이 대화를 잘 나타내는 짧은 세션 제목을 한국어로 한 줄만 출력하세요.\n"
        "규칙: 따옴표 없이, 80자 이내, 불필요한 접두어(제목:) 금지.\n\n"
        f"[질문]\n{first_user[:4000]}\n\n[답변]\n{first_assistant[:4000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = str(getattr(out, "content", "") or "").strip().splitlines()[0].strip()
        title = remove_separators(title)
        return title[:200] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title generation failed: %s", exc)
        return "새 세션"


def maybe_update_session_title(
    sb: Client,
    session_id: str,
    user_id: str,
    llm: ChatOpenAI,
    history: list[dict[str, str]],
) -> None:
    """After first full turn, refresh generic title using LLM.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        llm: Chat model.
        history: Full chat history.
    """
    if len(history) < 2:
        return
    cur = (
        sb.table("chat_sessions")
        .select("title")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .single()
        .execute()
    )
    title = (cur.data or {}).get("title") or ""
    if title and title not in ("새 세션", "문서 업로드 세션"):
        return
    u_msg = next((m["content"] for m in history if m.get("role") == "user"), "")
    a_msg = next((m["content"] for m in history if m.get("role") == "assistant"), "")
    if not u_msg or not a_msg:
        return
    new_title = generate_session_title(llm, u_msg, a_msg)
    sb.table("chat_sessions").update({"title": new_title}).eq("id", session_id).eq(
        "user_id", user_id
    ).execute()


def retrieve_with_rpc(
    sb: Client,
    session_id: str,
    user_id: str,
    query: str,
    k: int,
    embeddings: OpenAIEmbeddings,
) -> list[Document]:
    """Retrieve similar chunks via Supabase RPC ``match_vector_documents``.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        query: User query.
        k: Number of chunks.
        embeddings: OpenAI embeddings model.

    Returns:
        list[Document]: Retrieved LangChain documents.
    """
    if not session_belongs_to_user(sb, session_id, user_id):
        return []
    qe = embeddings.embed_query(query)
    res = sb.rpc(
        "match_vector_documents",
        {"query_embedding": qe, "match_count": k, "filter_session_id": session_id},
    ).execute()
    docs: list[Document] = []
    for row in res.data or []:
        meta = dict(row.get("metadata") or {})
        if row.get("file_name"):
            meta["file_name"] = row["file_name"]
        docs.append(
            Document(page_content=str(row.get("content") or ""), metadata=meta)
        )
    return docs


def retrieve_fallback(
    sb: Client,
    session_id: str,
    user_id: str,
    query: str,
    k: int,
    embeddings: OpenAIEmbeddings,
) -> list[Document]:
    """Fallback retrieval when RPC is unavailable: brute-force cosine in Python.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        query: User query.
        k: Number of chunks.
        embeddings: OpenAI embeddings model.

    Returns:
        list[Document]: Top-k documents by cosine similarity.
    """
    if not session_belongs_to_user(sb, session_id, user_id):
        return []
    qe = embeddings.embed_query(query)
    res = (
        sb.table("vector_documents")
        .select("content,file_name,metadata,embedding")
        .eq("session_id", session_id)
        .execute()
    )
    scored: list[tuple[float, Document]] = []
    for row in res.data or []:
        emb = _parse_embedding_value(row.get("embedding"))
        if emb is None or len(emb) != len(qe):
            continue
        sim = _cosine_similarity(qe, emb)
        meta = dict(row.get("metadata") or {})
        if row.get("file_name"):
            meta["file_name"] = row["file_name"]
        scored.append(
            (sim, Document(page_content=str(row.get("content") or ""), metadata=meta))
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:k]]


def retrieve_documents(
    sb: Client,
    session_id: str,
    user_id: str,
    query: str,
    k: int,
    embeddings: OpenAIEmbeddings,
) -> list[Document]:
    """Retrieve documents using RPC, falling back to local similarity.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        query: User query.
        k: Chunk count.
        embeddings: Embeddings model.

    Returns:
        list[Document]: Retrieved documents.
    """
    try:
        return retrieve_with_rpc(sb, session_id, user_id, query, k, embeddings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC retrieval failed, using fallback: %s", exc)
        return retrieve_fallback(sb, session_id, user_id, query, k, embeddings)


def embed_and_store_pdfs(
    sb: Client,
    session_id: str,
    user_id: str,
    uploaded_files: list[Any],
    embeddings: OpenAIEmbeddings,
    batch_size: int = 10,
) -> list[str]:
    """Split PDFs per file, embed in batches, and insert into ``vector_documents``.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
        uploaded_files: Streamlit uploaded file objects.
        embeddings: Embeddings model.
        batch_size: Insert/embed batch size.

    Returns:
        list[str]: Processed file names.
    """
    if not session_belongs_to_user(sb, session_id, user_id):
        return []

    all_chunks: list[Document] = []
    names: list[str] = []
    for uf in uploaded_files:
        names.append(str(uf.name))
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            for d in pages:
                d.metadata = dict(d.metadata or {})
                d.metadata["file_name"] = str(uf.name)
            all_chunks.extend(pages)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not all_chunks:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(all_chunks)

    rows_buffer: list[dict[str, Any]] = []
    for doc in splits:
        fn = str(doc.metadata.get("file_name") or "unknown.pdf")
        rows_buffer.append(
            {
                "session_id": session_id,
                "file_name": fn,
                "content": doc.page_content,
                "metadata": {
                    k: v
                    for k, v in dict(doc.metadata).items()
                    if isinstance(v, (str, int, float, bool))
                },
            }
        )

    for i in range(0, len(rows_buffer), batch_size):
        batch = rows_buffer[i : i + batch_size]
        texts = [b["content"] for b in batch]
        vecs = embeddings.embed_documents(texts)
        insert_rows: list[dict[str, Any]] = []
        for row, vec in zip(batch, vecs, strict=False):
            insert_rows.append(
                {
                    "session_id": row["session_id"],
                    "file_name": row["file_name"],
                    "content": row["content"],
                    "metadata": row["metadata"] or {},
                    "embedding": vec,
                }
            )
        supabase_execute_with_retry(
            lambda: sb.table("vector_documents").insert(insert_rows).execute()
        )

    return names


def copy_session_snapshot(
    sb: Client,
    source_session_id: str,
    user_id: str,
    history: list[dict[str, str]],
    openai_key: str,
) -> str:
    """INSERT a new session, copy messages and vector rows for the same user.

    Args:
        sb: Supabase client.
        source_session_id: Active session to copy vectors from.
        user_id: Owner user UUID string.
        history: Chat history to store for the new session.
        openai_key: OpenAI key for title LLM.

    Returns:
        str: New session id.
    """
    if not session_belongs_to_user(sb, source_session_id, user_id):
        raise ValueError("세션에 접근할 권한이 없습니다.")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=openai_key)
    fu = next((m["content"] for m in history if m.get("role") == "user"), "새 세션")
    fa = next((m["content"] for m in history if m.get("role") == "assistant"), "")
    title = generate_session_title(llm, fu, fa) if fa else "새 세션"

    new_id = str(uuid.uuid4())
    try:
        supabase_execute_with_retry(
            lambda: sb.table("chat_sessions")
            .insert({"id": new_id, "user_id": user_id, "title": title})
            .execute()
        )
        if history:
            replace_messages(sb, new_id, user_id, history)

        page_from = 0
        page_size = 15
        while True:
            res = supabase_execute_with_retry(
                lambda pf=page_from, ps=page_size: sb.table("vector_documents")
                .select("file_name,content,metadata,embedding")
                .eq("session_id", source_session_id)
                .range(pf, pf + ps - 1)
                .execute()
            )
            batch = res.data or []
            if not batch:
                break
            for row in batch:
                emb = row.get("embedding")
                if emb is None or _parse_embedding_value(emb) is None:
                    logger.warning(
                        "Skipping vector row without valid embedding during session snapshot copy."
                    )
                    continue
                payload = {
                    "session_id": new_id,
                    "file_name": str(row.get("file_name") or "unknown.pdf"),
                    "content": str(row.get("content") or ""),
                    "metadata": row.get("metadata") or {},
                    "embedding": emb,
                }
                supabase_execute_with_retry(
                    lambda p=payload: sb.table("vector_documents").insert([p]).execute()
                )
            if len(batch) < page_size:
                break
            page_from += page_size
    except Exception:
        try:
            delete_session(sb, new_id, user_id)
        except Exception as cleanup_exc:  # noqa: BLE001
            logger.warning("Failed to roll back partial snapshot session: %s", cleanup_exc)
        raise

    return new_id


def _load_session_into_ui(sb: Client, session_id: str, user_id: str) -> None:
    """Load a session's messages and vector file list into Streamlit state.

    Args:
        sb: Supabase client.
        session_id: Session UUID string.
        user_id: Owner user UUID string.
    """
    st.session_state.chat_history = load_messages(sb, session_id, user_id)
    st.session_state.conversation_memory = list(st.session_state.chat_history)
    st.session_state.active_session_id = session_id
    st.session_state.processed_names = list_vector_filenames(sb, session_id, user_id)


def _init_session_state() -> None:
    """Initialize Streamlit session_state defaults."""
    defaults: dict[str, Any] = {
        "chat_history": [],
        "conversation_memory": [],
        "active_session_id": None,
        "processed_names": [],
        "rag_enabled": True,
        "_sess_idx_prev": None,
        "auth_user_id": None,
        "auth_login_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_missing_keys_banner(env_ok: dict[str, bool]) -> None:
    """Show a friendly banner listing missing configuration keys.

    Args:
        env_ok: Mapping of variable name to presence flag.
    """
    missing = [k for k, ok in env_ok.items() if not ok]
    if not missing:
        return
    st.error(
        "필수 설정이 누락되었습니다: "
        + ", ".join(missing)
        + "\n\nStreamlit Cloud에서는 **Secrets**에, 로컬에서는 "
        f"`{ENV_PATH}` 파일에 값을 넣어 주세요."
    )


def _render_auth_sidebar(sb: Client | None) -> bool:
    """Render login / signup / logout UI in the sidebar.

    Args:
        sb: Supabase client or None.

    Returns:
        bool: True if the user is authenticated and may use the app.
    """
    st.markdown("### 계정")
    if sb is None:
        st.warning("Supabase 설정이 없어 로그인할 수 없습니다.")
        return False

    if st.session_state.auth_user_id:
        st.success(f"로그인: **{st.session_state.auth_login_id}**")
        if st.button("로그아웃"):
            st.session_state.auth_user_id = None
            st.session_state.auth_login_id = None
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.active_session_id = None
            st.session_state.processed_names = []
            st.session_state._sess_idx_prev = None
            st.rerun()
        return True

    tab_login, tab_signup = st.tabs(["로그인", "회원가입"])
    with tab_login:
        login_id = st.text_input("아이디", key="login_id_input")
        password = st.text_input("비밀번호", type="password", key="login_pw_input")
        if st.button("로그인", key="btn_login"):
            uid, err = authenticate_user(sb, login_id, password)
            if uid:
                st.session_state.auth_user_id = uid
                st.session_state.auth_login_id = login_id.strip()
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.active_session_id = None
                st.session_state.processed_names = []
                st.success("로그인되었습니다.")
                st.rerun()
            else:
                st.error(err)
    with tab_signup:
        new_id = st.text_input("새 아이디", key="signup_id_input")
        new_pw = st.text_input("비밀번호", type="password", key="signup_pw_input")
        new_pw2 = st.text_input("비밀번호 확인", type="password", key="signup_pw2_input")
        if st.button("회원가입", key="btn_signup"):
            if new_pw != new_pw2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            else:
                ok, msg = register_user(sb, new_id, new_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
    return False


def main() -> None:
    """Run the Streamlit entrypoint."""
    st.set_page_config(page_title="재정경제부 RAG 챗봇", page_icon="💬", layout="wide")
    _init_session_state()
    load_and_apply_config()

    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )

    env_ok = get_env_status()
    _render_missing_keys_banner(env_ok)

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 💬")
    with c2:
        st.markdown(
            """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">재정경제부</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()

    sb = (
        get_supabase_client()
        if env_ok["SUPABASE_URL"] and env_ok["SUPABASE_ANON_KEY"]
        else None
    )
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    with st.sidebar:
        logged_in = _render_auth_sidebar(sb)
        if not logged_in:
            st.info("로그인 후 챗봇과 세션 기능을 사용할 수 있습니다.")
            return

        user_id: str = st.session_state.auth_user_id
        st.divider()
        st.markdown("### 세션 관리")

        rows = list_sessions(sb, user_id)
        choices: list[tuple[str, str]] = [("__none__", "— 세션을 선택하세요 —")] + [
            (str(r["id"]), str(r["title"])) for r in rows
        ]

        def _label(i: int) -> str:
            return choices[i][1]

        sel_idx = st.selectbox(
            "세션 풀다운",
            range(len(choices)),
            format_func=_label,
            key="multiusers_session_idx",
        )

        prev_idx = st.session_state.get("_sess_idx_prev")
        if prev_idx is None:
            st.session_state._sess_idx_prev = sel_idx
        elif sel_idx != prev_idx and sb is not None:
            st.session_state._sess_idx_prev = sel_idx
            sid = choices[sel_idx][0]
            if sid != "__none__":
                _load_session_into_ui(sb, sid, user_id)
                st.success("세션을 불러왔습니다.")
            st.rerun()

        if st.button("세션로드"):
            sid = choices[sel_idx][0]
            if sid == "__none__":
                st.warning("불러올 세션을 먼저 선택하세요.")
            else:
                _load_session_into_ui(sb, sid, user_id)
                st.success("세션을 불러왔습니다.")
                st.rerun()

        if st.button("세션저장"):
            if not openai_key:
                st.error("OPENAI_API_KEY가 필요합니다.")
            else:
                hist = st.session_state.chat_history
                src = st.session_state.active_session_id
                if not src:
                    st.warning("먼저 대화를 시작하거나 PDF를 처리해 세션을 만든 뒤 저장하세요.")
                elif len(hist) < 2:
                    st.warning("첫 질문과 답변이 있어야 세션을 저장할 수 있습니다.")
                else:
                    try:
                        new_sid = copy_session_snapshot(sb, src, user_id, hist, openai_key)
                        st.success(f"새 세션으로 저장했습니다. id={new_sid[:8]}…")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("세션 스냅샷 저장 실패: %s", exc)
                        st.error(
                            "세션 저장 중 네트워크/SSL 오류가 났을 수 있습니다. "
                            "잠시 후 다시 시도해 보세요.\n\n"
                            f"`{exc}`"
                        )

        if st.button("세션삭제"):
            sid = choices[sel_idx][0]
            if sid == "__none__":
                st.warning("삭제할 세션을 선택하세요.")
            else:
                delete_session(sb, sid, user_id)
                if st.session_state.active_session_id == sid:
                    st.session_state.active_session_id = None
                    st.session_state.chat_history = []
                    st.session_state.conversation_memory = []
                    st.session_state.processed_names = []
                st.success("세션을 삭제했습니다.")
                st.rerun()

        if st.button("화면초기화"):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.active_session_id = None
            st.session_state.processed_names = []
            st.session_state._sess_idx_prev = None
            st.success("화면을 초기화했습니다. (DB의 저장 세션은 그대로입니다.)")
            st.rerun()

        if st.button("vectordb"):
            sid = st.session_state.active_session_id
            if not sid:
                st.info(
                    "활성 세션이 없습니다. 세션을 로드하거나 대화/PDF 처리로 세션을 만드세요."
                )
            else:
                files = list_vector_filenames(sb, sid, user_id)
                st.markdown("**현재 세션 벡터 DB 파일명**")
                if not files:
                    st.caption("(저장된 벡터 문서 없음)")
                for fn in files:
                    st.text(f"- {fn}")

        st.divider()
        st.markdown("### PDF (RAG)")
        rag_on = st.radio(
            "RAG (PDF 검색)",
            ("RAG 사용", "사용 안 함"),
            index=0 if st.session_state.rag_enabled else 1,
        )
        st.session_state.rag_enabled = rag_on == "RAG 사용"

        uploads = st.file_uploader(
            "PDF 파일 업로드", type=["pdf"], accept_multiple_files=True
        )
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            elif not openai_key:
                st.error("OPENAI_API_KEY가 필요합니다.")
            else:
                try:
                    if not st.session_state.active_session_id:
                        sid = create_session_row(sb, user_id, "문서 업로드 세션")
                        st.session_state.active_session_id = sid
                    sid = st.session_state.active_session_id
                    embeddings = OpenAIEmbeddings(
                        model="text-embedding-3-small", api_key=openai_key
                    )
                    names = embed_and_store_pdfs(
                        sb, sid, user_id, list(uploads), embeddings, batch_size=10
                    )
                    st.session_state.processed_names = sorted(
                        set(st.session_state.processed_names) | set(names)
                    )
                    replace_messages(sb, sid, user_id, st.session_state.chat_history)
                    touch_session(sb, sid, user_id)
                    st.success("PDF 처리 및 벡터 저장이 완료되었습니다. (자동 저장)")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        st.divider()
        sid = st.session_state.active_session_id
        st.text(
            "모델: gpt-4o-mini\n"
            f"사용자: {st.session_state.auth_login_id}\n"
            f"활성 세션: {sid[:8] + '…' if sid else '(없음)'}\n"
            f"메시지 수: {len(st.session_state.chat_history)}\n"
            f"RAG: {'켜짐' if st.session_state.rag_enabled else '꺼짐'}"
        )

    for msg in st.session_state.chat_history:
        role = msg["role"]
        content = remove_separators(msg["content"])
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    if not openai_key:
        st.chat_message("assistant").markdown(
            remove_separators(
                "# 안내\n\nOPENAI_API_KEY가 없어 답변을 생성할 수 없습니다.\n\n"
                "Streamlit Secrets 또는 `.env` 파일을 확인해 주세요."
            )
        )
        return

    if sb is None:
        st.chat_message("assistant").markdown(
            remove_separators(
                "# 안내\n\nSupabase 설정이 없어 멀티세션 저장/RAG 벡터 기능을 사용할 수 없습니다."
            )
        )
        return

    user_id = st.session_state.auth_user_id
    if not user_id:
        st.warning("로그인이 필요합니다.")
        return

    if not st.session_state.active_session_id:
        st.session_state.active_session_id = create_session_row(sb, user_id, "새 세션")

    active_sid = st.session_state.active_session_id
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    llm = ChatOpenAI(
        model="gpt-4o-mini", temperature=0.7, api_key=openai_key, streaming=True
    )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_key)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        try:
            mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
            if st.session_state.rag_enabled:
                docs = retrieve_documents(
                    sb, active_sid, user_id, user_input, 8, embeddings
                )
                if not docs:
                    sys_msg = f"""{ANSWER_STYLE_SYSTEM}

[대화 맥락]
{mem_txt or "(없음)"}

현재 세션에 검색할 PDF 벡터가 없습니다. PDF 업로드 후 **파일 처리하기**를 눌러 주세요.
"""
                    msgs = [SystemMessage(content=sys_msg), HumanMessage(content=user_input)]
                else:
                    context = "\n\n".join(d.page_content for d in docs)
                    msgs = _build_rag_messages(user_input, context, mem_txt)
            else:
                sys_msg = f"""{ANSWER_STYLE_SYSTEM}

[대화 맥락]
{mem_txt or "(없음)"}
"""
                msgs = [SystemMessage(content=sys_msg), HumanMessage(content=user_input)]

            acc = ""
            for chunk in llm.stream(msgs):
                piece = getattr(chunk, "content", "") or ""
                if piece:
                    acc += piece
                    placeholder.markdown(remove_separators(acc) + "▌")
            full_answer = remove_separators(acc)
            placeholder.markdown(full_answer)

            follow = _append_followup_questions(
                preferred_llm=llm,
                user_q=user_input,
                answer_without_follow=full_answer,
                openai_key=openai_key,
            )
            if follow:
                full_answer += follow
                placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = remove_separators(
                f"# 오류\n\n요청 처리 중 문제가 발생했습니다.\n\n`{exc}`"
            )
            placeholder.markdown(full_answer)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": full_answer}
        )
        st.session_state.conversation_memory.append(
            {"role": "assistant", "content": full_answer}
        )
        if len(st.session_state.conversation_memory) > 50:
            st.session_state.conversation_memory = st.session_state.conversation_memory[
                -50:
            ]

        try:
            replace_messages(sb, active_sid, user_id, st.session_state.chat_history)
            touch_session(sb, active_sid, user_id)
            title_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=openai_key)
            maybe_update_session_title(
                sb, active_sid, user_id, title_llm, st.session_state.chat_history
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("자동 저장 실패: %s", exc)


if __name__ == "__main__":
    main()
