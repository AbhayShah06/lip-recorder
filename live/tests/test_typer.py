import typer as T
from typer import Typer, chunk, sanitize


def make(**kw):
    out = []
    t = Typer(dry_run=True, foreground_is_self_fn=kw.get("fg_self", lambda: False),
              has_foreground_fn=lambda: True, printer=out.append)
    return t, out


def test_sanitize_strips_enter_newline_tab():
    s = sanitize("hello\nworld\r\n\tfoo\x00bar baz")
    assert all(c not in s for c in "\n\r\t\x00 ")
    assert s == "hello world foo bar baz"


def test_chunking():
    parts = chunk("a" * 40, 16)
    assert [len(p) for p in parts] == [16, 16, 8] and "".join(parts) == "a" * 40


def test_dry_run_types_text_plus_single_space_no_enter():
    t, _ = make()
    n = t.type_text("  Hello\nthere   world \r\n")
    typed = "".join(x[1] for x in t.typed_log if x[0] == "type")
    assert typed == "Hello there world "
    assert n == len(typed) and t.last_len == n
    assert "\n" not in typed and "\r" not in typed


def test_long_text_is_chunked():
    t, _ = make()
    t.type_text("word " * 20)
    assert len(t.typed_log) > 1 and all(len(x[1]) <= 16 for x in t.typed_log)


def test_empty_after_sanitize_types_nothing():
    t, _ = make()
    assert t.type_text("\n\r\t") == 0 and t.typed_log == []


def test_kill_blocks_typing_and_undo():
    t, _ = make()
    t.type_text("abc")
    t.kill()
    assert t.type_text("more") == 0
    assert t.undo_last() == 0
    t.rearm()
    assert t.type_text("more") > 0


def test_refuses_own_window():
    t, _ = make(fg_self=lambda: True)
    assert t.type_text("hello") == 0 and t.typed_log == []


def test_undo_sends_right_backspaces():
    t, _ = make()
    n = t.type_text("hi there")
    assert t.undo_last() == n == len("hi there ")
    assert t.typed_log[-1] == ("backspace", n)
    assert t.undo_last() == 0  # nothing more to undo


def test_utf16_units_for_astral():
    assert len(T._utf16_units("\U0001F600")) == 2 and len(T._utf16_units("a")) == 1


def test_no_enter_vk_in_module():
    import inspect
    src = inspect.getsource(T)
    assert "VK_RETURN" not in src and "0x0D" not in src
