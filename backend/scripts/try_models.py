"""Compare models on routing and tool calls: python -m scripts.try_models [model ...]

Uses 5 requests per model. Free OpenRouter models have request limits, so run it sparingly.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage

from app import prompts
from app.llm import make_llm
from app.schemas import CRITICAL_TOOLS, Route
from app.tools import critical_tool_specs

MODELS = ["nvidia/nemotron-3.5-super-vl:free", "prime-intellect/intellect-4:free"]
ORDER = "[report from order_agent] ORD-1001: headphones, total $89.99, refunded $0, delivered 9 days ago."
POLICY = "[report from policy_agent] Within 30 days of delivery, so a full refund is allowed."
DONE = "[report from action_agent] Refunded $89.99 on ORD-1001."
ASK = "Please refund order ORD-1001 in full, the headphones are faulty."
ROUTES = [
    ("needs order facts", [ASK], {"order_agent", "policy_agent"}),
    ("ready to act", [ASK, ORDER, POLICY], {"action_agent"}),
    ("work is done", [ASK, ORDER, POLICY, DONE], {"FINISH"}),
    ("policy question", ["How many days do customers have to return an item?"], {"policy_agent"}),
]


def try_model(name: str) -> str:
    llm, lines, passed, begin = make_llm(name), [], 0, time.time()
    router = llm.with_structured_output(Route)
    for label, texts, expected in ROUTES:
        try:
            prompt = SystemMessage(prompts.with_today(prompts.SUPERVISOR))
            got = router.invoke([prompt, *map(HumanMessage, texts)]).next
        except Exception as e:
            got = f"{type(e).__name__}: {str(e)[:100]}"
        passed += got in expected
        lines.append(f"  {'ok  ' if got in expected else 'FAIL'} {label}: {got}")
    try:
        reply = llm.bind_tools(critical_tool_specs()).invoke(
            [SystemMessage(prompts.with_today(prompts.ACTION_AGENT)), *map(HumanMessage, [ASK, ORDER, POLICY])]
        )
        first = reply.tool_calls[0]
        args = CRITICAL_TOOLS[first["name"]].model_validate(first["args"])
        ok, got = first["name"] == "issue_refund" and args.amount == 89.99, f"{first['name']} {args}"
    except Exception as e:
        ok, got = False, f"{type(e).__name__}: {str(e)[:100]}"
    lines.append(f"  {'ok  ' if ok else 'FAIL'} tool call: {got}")
    return f"{name}: {passed + ok}/5 in {time.time() - begin:.0f}s\n" + "\n".join(lines)


if __name__ == "__main__":
    models = sys.argv[1:] or MODELS
    with ThreadPoolExecutor(len(models)) as pool:
        for result in pool.map(try_model, models):
            print(result)
