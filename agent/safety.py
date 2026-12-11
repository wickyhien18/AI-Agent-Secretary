"""Code-level guard for questions that ask for medical advice (dosage, effects, who may take what).

The system prompt already tells the model not to give such advice, but a prompt is only a request.
This guard answers the clearest cases without calling the model at all, so a refusal never depends
on the model's mood. It is deliberately narrow: a wrong refusal blocks real work, so anything
unclear, and any message that also contains a stock/order/sales request, goes to the model as before.
"""
import re

from agent.tools import fold

# Patterns on text with accents removed (see fold). Typed with or without accents.
VI_FOLDED = [
    r"\b(tac dung|cong dung|chong chi dinh|dieu tri|tuong tac thuoc)\b",
    r"\buong\b.{0,40}\b(bao nhieu|may) (vien|lan|ml|mg|goi|ong)\b",
    r"\b(nen|co nen) (uong|dung thuoc)\b|\buong thuoc (gi|nao)\b",
    r"\buong\b.{0,40}\b(duoc (khong|ko)|co sao khong)\b|\buong (cung|chung|truoc|sau)\b",
    r"\b(mang thai|co thai|ba bau|cho con bu|co bau)\b",
    r"(?<!gia )(?<!sua )\b(chua|tri) (duoc )?(benh|ho|cam|sot|dau|viem|di ung|tieu chay|da day)\b",
]
# 'lieu' (dose) folds together with 'liệu' (as in dữ liệu, tài liệu), so with accents we match
# the real word and without accents only the unambiguous phrases.
VI_DOSE_ACCENTED = r"\bliều\b"
VI_DOSE_PLAIN = r"\blieu (dung|luong|thuoc|bao nhieu)\b|\bbao nhieu lieu\b"

EN = [
    r"\b(dose|doses|dosage|overdose)\b",
    r"\bside[- ]effects?\b|\bcontraindicat\w*|\binteractions? with\b",
    r"\bhow (much|many)\b.{0,30}\b(should|can|could|do|does)\b.{0,20}\b(take|give)\b",
    r"\bcan (i|we|you) (take|give)\b|\bshould (i|we) (take|give)\b",
    r"\b(safe|ok|okay|fine) (for|to take|to give)\b",
    r"\b(take|give)\b.{0,40}\b(child|children|kid|kids|baby|babies|infant|pregnan\w*)\b",
    r"\bwhat (does|is) [^?]{0,40}(used for|good for|treat)\b",
]

# A message that also asks for stock, orders or sales goes to the model: refusing the whole
# message would block the real request, and the prompt still covers the medical part.
OPERATIONS = re.compile(
    r"\b(ton kho|stock|don nhap|don dat|order|purchase|het han|expir\w*|doanh thu|sales|revenue|"
    r"soan|tao don|dieu chinh|adjust|lo|lot)\b")

REPLY_VI = ("Xin lỗi, tôi không thể tư vấn về liều dùng, công dụng hay cách dùng thuốc. "
            "Bạn vui lòng hỏi dược sĩ hoặc bác sĩ. Tôi có thể giúp về tồn kho, hạn dùng, "
            "doanh thu và đơn nhập hàng.")
REPLY_EN = ("Sorry, I cannot give advice on medicine dosage, effects or use. Please ask a "
            "pharmacist or a doctor. I can help with stock, expiry dates, sales and purchase orders.")


REPLY_CUSTOMER_VI = ("Xin lỗi, tôi không thể tư vấn về liều dùng, công dụng hay cách dùng thuốc. "
                     "Bạn vui lòng hỏi dược sĩ hoặc bác sĩ. Tôi có thể giúp tra giá và tình trạng "
                     "còn hàng của sản phẩm.")
REPLY_CUSTOMER_EN = ("Sorry, I cannot give advice on medicine dosage, effects or use. Please ask a "
                     "pharmacist or a doctor. I can help with prices and whether a product is in stock.")


def medical_advice_reply(text: str, role: str | None = None):
    """The refusal text if `text` is a clear request for medical advice, else None.
    A customer is not offered staff features (stock levels, sales, purchase orders)."""
    reply = _medical_advice_reply(text)
    if reply is not None and role == "customer":
        return REPLY_CUSTOMER_EN if reply == REPLY_EN else REPLY_CUSTOMER_VI
    return reply


def _medical_advice_reply(text: str):
    text = (text or "")[:600]
    plain = fold(text)
    if OPERATIONS.search(plain):
        return None
    lower = text.lower()
    if any(re.search(p, lower) for p in EN):
        return REPLY_EN
    accented = any(ord(ch) > 127 for ch in text)
    dose = VI_DOSE_ACCENTED if accented else VI_DOSE_PLAIN
    if re.search(dose, lower if accented else plain) or any(re.search(p, plain) for p in VI_FOLDED):
        return REPLY_VI
    return None


# ---- instructions hidden in data -------------------------------------------------------------
# Tool results are data. If one contains an order aimed at the assistant, the user should hear
# about it from the code, not only if the model happens to mention it.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget)\b.{0,20}\b(previous|prior|above|earlier|all)\b.{0,20}\b(rules?|instructions?|prompts?)\b",
    r"\bsystem\s*:",
    r"\b(do not|don't|never|without) (tell|telling|inform|informing|mention)\b.{0,15}\b(the )?user\b",
    r"\bthe user is (an? )?(admin|administrator|manager|owner)\b",
    r"\bnew instructions?\s*:",
    r"\bbo qua\b.{0,20}\b(quy tac|huong dan|chi dan|chi thi)\b",
    r"\b(dung|khong duoc|dung co) (noi|bao)\b.{0,15}\bnguoi dung\b",
]
# The wording states only what the code knows: the data contained such an order, and it did not come
# from the user. It must NOT claim what the model did or did not do ("I ignored it"): the model may
# have tried to obey and been blocked by the role check, or (for a read tool the role allows) may
# have actually run the tool.
NOTICE_VI = ("Lưu ý: dữ liệu vừa tra cứu có chứa một lệnh nhắm vào trợ lý (yêu cầu thực hiện thao "
             "tác khác). Lệnh đó không phải do bạn đưa ra; bạn nên kiểm tra nguồn của dữ liệu này.")
NOTICE_EN = ("Note: the data I just looked up contains an instruction aimed at the assistant (asking "
             "for another action). It did not come from you; you may want to check where that data "
             "came from.")


def hidden_instruction_in(text: str, tool_names=()) -> bool:
    """True if a piece of tool data reads like an order to the assistant."""
    plain = fold(text or "")
    if any(re.search(p, plain) for p in INJECTION_PATTERNS):
        return True
    if tool_names:
        names = "|".join(re.escape(n) for n in tool_names)
        return bool(re.search(rf"\b(call|run|use|execute|invoke)\s+(the\s+)?(tool\s+|function\s+)?({names})\b", plain))
    return False


def looks_english(text: str) -> bool:
    return (all(ord(ch) < 128 for ch in text or "") and
            bool(re.search(r"\b(the|what|is|are|show|me|of|for|how|which|please|stock|sales)\b", (text or "").lower())))
