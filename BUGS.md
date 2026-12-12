<!-- AI-assisted (Antigravity), checked by me -->
# Bugs Fixed in `agent_utils.py`

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `parse_tool_call` | Crashes with `JSONDecodeError` on nested JSON tool calls | `text.find("}")` stops at the first `}` (closing `arguments`) and cuts off the outer `}` | Changed `text.find("}")` to `text.rfind("}")` | A `JSONDecodeError` traceback showed the string cut off before the last `}` |
| 2 | `trim_history` | Drops the system message (`messages[0]`) when trimming history | Returned `messages[-max_messages:]` directly without keeping `messages[0]` | Return `[messages[0]]` when `max_messages <= 1`, `list(messages)` if within limit, else `[messages[0]] + messages[1:][-(max_messages - 1):]` | The test got `m6` to `m9`, so the system message `"S"` was missing |
| 3 | `should_stop` | Raises `KeyError: 'tool_calls'` when `"tool_calls"` is missing from `response` | Indexed `response["tool_calls"]` instead of using `.get()` | Changed `response["tool_calls"]` to `response.get("tool_calls")` | A `KeyError` traceback on `{"content": "Hi"}` |
| 4 | `should_stop` | Runs one step too far because `should_stop(6, 6, tc)` returns `False` | Checked `step > max_steps` instead of `step >= max_steps` | Changed `>` to `>=` (`step >= max_steps`) | The starter test failed, and `(6, 6)` returned `False` |
| 5 | `is_repeated_call` | Flags calls with the same tool name but different arguments as repeated | Compared only `previous["name"] == current["name"]` | Added `and previous.get("arguments") == current.get("arguments")` | Two different orders (`KTS1004` and `KTS1013`) counted as a repeat (`True` instead of `False`) |
| 6 | `estimate_tokens` | Rounds down instead of up (e.g. `"abcde"` returns `1` instead of `2`) | Used `len(text) // 4` (floor division) | Changed to `(len(text) + 3) // 4` | `"abcde"` gave `1` instead of `2` |
