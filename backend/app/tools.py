"""Tools the agent can use by itself."""
import ast
import operator
import httpx

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}


def calculate(expression):
    """Safe calculator. It never uses eval(), so nobody can run code through it."""
    def run(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -run(n.operand) if isinstance(n.op, ast.USub) else run(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = run(n.left), run(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("too large")
            return OPS[type(n.op)](a, b)
        raise ValueError("not arithmetic")
    text = expression.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "").strip()
    if not text or len(text) > 200:
        raise ValueError("bad length")
    try:
        value = run(ast.parse(text, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError, RecursionError, TypeError) as e:
        raise ValueError("cannot calculate") from e
    if isinstance(value, complex):
        raise ValueError("cannot calculate")
    return f"{round(value, 8):g}" if isinstance(value, float) and abs(value) < 1e6 else str(value)


class Wikipedia:
    def __init__(self, transport=None):
        self.http = httpx.AsyncClient(timeout=10, transport=transport,
                                      headers={"User-Agent": "AIChatAssistant/1.0 (student project)"})

    async def search(self, topic):
        """Best matching article introduction, or None."""
        try:
            r = await self.http.get("https://en.wikipedia.org/w/api.php", params={
                "action": "query", "format": "json", "generator": "search", "gsrsearch": topic[:200], "gsrlimit": 1,
                "prop": "extracts|info", "inprop": "url", "exintro": 1, "explaintext": 1, "redirects": 1})
            r.raise_for_status()
            page = next(iter(r.json()["query"]["pages"].values()))
            text = page["extract"].strip()
        except (httpx.HTTPError, ValueError, KeyError, StopIteration):
            return None
        return {"title": page["title"], "heading": "Wikipedia", "text": text[:2000], "url": page["fullurl"]} if text else None
