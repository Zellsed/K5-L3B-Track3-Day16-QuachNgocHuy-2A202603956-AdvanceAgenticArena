"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG.

CÀI ĐẶT CỦA BÀI NÀY
===================
* `wrap_tool_call` ghi lại doc_id đã thật sự được fetch / hiện trong kết
  quả search (sau khi `retry` đã gọi lại xong) -> tập "tài liệu đã thấy".
  Kết hợp thêm `doc.body in ctx.observed_text` làm phương án dự phòng.
* `after_agent`: với mỗi claim, so khớp (đã chuẩn hoá như scorer) với
  từng DÒNG của tài liệu được trích. Đúng thì giữ; sai thì tìm trong các
  tài liệu đã thấy một tài liệu chứa câu đó trên một dòng -> đổi doc_id.
  Ưu tiên tài liệu đang có ít claim nhất để tránh `REDUNDANT` (>4/tài liệu).
* KHÔNG đụng tới `claim["text"]`. Các helper so khớp chữ (chuẩn hoá như
  scorer, cắt ký tự trang trí ở hai đầu) nằm ngay trong file này và được
  `critic` import lại — để 5 file layer tự đủ, không phụ thuộc file phụ.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

#: Giống `arena.scorer.MAX_CLAIMS_PER_DOC` / `MIN_SUPPORT_CHARS`.
MAX_CLAIMS_PER_DOC = 4
MIN_CHARS = 12

# ---------------------------------------------------------------------------
# Helper so khớp chữ — dùng chung với `critic`.
# Chuẩn hoá ĐÚNG như `arena.scorer._norm` (NFC + casefold + gộp khoảng
# trắng) để phán "có phải trích nguyên văn một DÒNG không" giống hệt scorer.
# Không hàm nào SỬA chữ: `trims` chỉ sinh SUBSTRING (cắt hai đầu).
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DOC_ID_RE = re.compile(r'"doc_id"\s*:\s*"([^"\\]+)"')

#: Ký tự trang trí mô hình thật hay bọc quanh câu trích, từ nhẹ tới mạnh.
_WRAP_CHARS = " \t\r\n\"'“”‘’«»„`*_~•·-"
_EDGE_CHARS = _WRAP_CHARS + ".,;:!?()[]{}"


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def words(text) -> set:
    return set(_WORD_RE.findall(norm(text)))


def trims(text) -> list:
    """Chữ gốc trước, rồi các bản cắt hai đầu (cắt càng ít càng tốt)."""
    if not isinstance(text, str):
        return []
    out: list = []
    for candidate in (text, text.strip(), text.strip(_WRAP_CHARS), text.strip(_EDGE_CHARS)):
        if candidate and candidate not in out and len(norm(candidate)) >= MIN_CHARS:
            out.append(candidate)
    return out


def supports(ctx, doc, normalised_claim: str) -> bool:
    """Claim (đã chuẩn hoá) có nằm gọn trong MỘT DÒNG của tài liệu không."""
    if doc is None or len(normalised_claim) < MIN_CHARS:
        return False
    cache = ctx.state.setdefault("_doc_lines", {})
    lines = cache.get(doc.doc_id)
    if lines is None:
        lines = tuple(n for n in (norm(raw) for raw in doc.body.splitlines()) if n)
        cache[doc.doc_id] = lines
    return any(normalised_claim in line for line in lines)


def observed_norm(ctx) -> str:
    return norm(ctx.observed_text)


def seen_docs(ctx) -> list:
    """Tài liệu lượt chạy đã thấy: theo dấu vết tool + body về nguyên vẹn."""
    if ctx.corpus is None:
        return []
    ids = set(ctx.state.get("seen_doc_ids", []))
    observed = ctx.observed_text
    return [d for d in ctx.corpus.docs if d.doc_id in ids or (d.body and d.body in observed)]


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def wrap_tool_call(self, ctx, call, name, args):
        result = call(name, args)
        # Ghi lại doc_id đã thật sự về tới agent (fetch sạch / kết quả search):
        # gắn claim vào tài liệu ngoài tập này sẽ bị chấm UNRETRIEVED.
        content = result.content if isinstance(result.content, str) else ""
        if result.ok and content and ctx.corpus is not None:
            if name == "fetch_doc" and isinstance(args, dict):
                ids = [args.get("doc_id")]
            elif name == "search":
                ids = _DOC_ID_RE.findall(content)
            else:
                ids = []
            seen = ctx.state.setdefault("seen_doc_ids", [])
            for doc_id in ids:
                if isinstance(doc_id, str) and doc_id not in seen and ctx.corpus.get(doc_id) is not None:
                    seen.append(doc_id)
        return result

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims or ctx.corpus is None:
            return report

        seen = seen_docs(ctx)
        seen_ids = {doc.doc_id for doc in seen}
        observed = observed_norm(ctx)
        per_doc: dict = {}
        fixed = 0

        for claim in claims:
            if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
                continue
            doc_id = claim.get("doc_id") if isinstance(claim.get("doc_id"), str) else ""
            cited = ctx.corpus.get(doc_id) if doc_id else None
            variants = [norm(v) for v in trims(claim["text"])]

            # 1. Trích dẫn đã đúng VÀ tài liệu đã được đọc -> giữ nguyên.
            if cited is not None and doc_id in seen_ids and any(supports(ctx, cited, v) for v in variants):
                per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
                continue

            # 2. Câu có trong bằng chứng -> tìm nguồn thật trong tài liệu ĐÃ THẤY.
            #    Ưu tiên tài liệu đang ít claim nhất để tránh REDUNDANT (>4/tài liệu).
            sources = [
                d.doc_id for d in seen
                if any(v in observed and supports(ctx, d, v) for v in variants)
            ]
            if sources:
                best = min(sources, key=lambda i: per_doc.get(i, 0))
                if best != doc_id:
                    claim["doc_id"] = best  # ĐỔI NGUỒN, giữ nguyên chữ
                    fixed += 1
                per_doc[best] = per_doc.get(best, 0) + 1
            # 3. Không tìm được nguồn: để `critic` xử lý, không bịa doc_id.

        ctx.state["citation_checker_fixed"] = fixed
        report["citations"] = sorted(
            {c["doc_id"] for c in claims if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c["doc_id"]}
        )
        return report
