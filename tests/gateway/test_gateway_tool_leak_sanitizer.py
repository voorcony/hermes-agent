"""Gateway final-response sanitization for leaked pseudo tool calls."""

from gateway.config import Platform
from gateway.run import _sanitize_gateway_final_response, _strip_leaked_tool_invocations


def test_strip_leaked_invoke_block_keeps_human_summary():
    """Model-rendered legacy XML tool calls must not be delivered to users."""
    raw = """老板我去验证。

call
<invoke name="terminal">
<parameter name="command">ssh prod 'cat /etc/passwd'</parameter>
<parameter name="timeout">60</parameter>
</invoke>

验证完成：服务正常。"""

    cleaned = _strip_leaked_tool_invocations(raw)

    assert "<invoke" not in cleaned
    assert "<parameter" not in cleaned
    assert "ssh prod" not in cleaned
    assert cleaned == "老板我去验证。\n验证完成：服务正常。"


def test_qq_final_response_strips_leaked_tool_invocation():
    """QQ replies should get the same baseline leak protection as Telegram."""
    raw = """我马上查。

call
<invoke name="execute_code">
<parameter name="code">print("secret command")</parameter>
</invoke>

查完了。"""

    cleaned = _sanitize_gateway_final_response(Platform.QQBOT, raw)

    assert "<invoke" not in cleaned
    assert "<parameter" not in cleaned
    assert "secret command" not in cleaned
    assert cleaned == "我马上查。\n查完了。"


def test_qq_final_response_keeps_normal_answer():
    """Normal QQ assistant text should not be rewritten."""
    answer = "小周，PR 已合并，三台已同步。"

    assert _sanitize_gateway_final_response(Platform.QQBOT, answer) == answer
