"""ASGI middleware for vLLM: adds an `x-bench-worker` response header, so the client knows who served it."""
import os

NAME = os.environ.get("BENCH_WORKER", "?").encode()


class Middleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def tagged(msg):
            if msg["type"] == "http.response.start":
                msg = {**msg, "headers": [*msg.get("headers", []), (b"x-bench-worker", NAME)]}
            await send(msg)
        await self.app(scope, receive, tagged)
