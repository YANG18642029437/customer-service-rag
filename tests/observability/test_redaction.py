from src.observability.redaction import redact_payload, redact_text


def test_redact_text_masks_common_customer_identifiers() -> None:
    text = (
        "用户手机号 13812345678，邮箱 ada@example.com，"
        "订单号 ORDER-20260625-0001，需要售后。"
    )

    redacted = redact_text(text)

    assert "13812345678" not in redacted
    assert "ada@example.com" not in redacted
    assert "ORDER-20260625-0001" not in redacted
    assert "[phone]" in redacted
    assert "[email]" in redacted
    assert "[order_id]" in redacted


def test_redact_payload_recurses_through_nested_structures() -> None:
    payload = {
        "question": "我的手机号是 13900001111",
        "contexts": [
            {"content": "邮箱 buyer@example.com"},
            "订单号 CS202606250001",
        ],
    }

    redacted = redact_payload(payload)

    assert redacted == {
        "question": "我的手机号是 [phone]",
        "contexts": [
            {"content": "邮箱 [email]"},
            "[order_id]",
        ],
    }
