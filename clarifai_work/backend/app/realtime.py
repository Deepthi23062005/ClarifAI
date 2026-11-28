"""Redis pub/sub WebSocket fan-out. Falls back to process-local delivery without REDIS_URL."""
import asyncio, json
from collections import defaultdict
from fastapi import WebSocket
from .config import settings

class ChatSocketHub:
    def __init__(self):
        self.rooms=defaultdict(set); self.redis=None; self.pubsub_tasks={}; self.pubsub_ready={}; self.lock=asyncio.Lock()
    async def startup(self):
        if not settings.redis_url: return
        try:
            from redis.asyncio import Redis
            self.redis=Redis.from_url(settings.redis_url,decode_responses=True)
            await self.redis.ping()
        except Exception:
            self.redis=None
    async def shutdown(self):
        for task in self.pubsub_tasks.values(): task.cancel()
        if self.redis: await self.redis.aclose()
    async def connect(self,room,ws):
        await ws.accept(); self.rooms[room].add(ws)
        if self.redis and room not in self.pubsub_tasks:
            self.pubsub_ready[room]=asyncio.Event()
            self.pubsub_tasks[room]=asyncio.create_task(self._listen(room))
            await self.pubsub_ready[room].wait()
    async def disconnect(self,room,ws):
        self.rooms[room].discard(ws)
        if not self.rooms[room]:
            self.rooms.pop(room,None)
            task=self.pubsub_tasks.pop(room,None)
            self.pubsub_ready.pop(room,None)
            if task and task is not asyncio.current_task(): task.cancel()
    async def _local_broadcast(self,room,payload):
        dead=[]
        for ws in list(self.rooms.get(room,set())):
            try: await ws.send_json(payload)
            except Exception: dead.append(ws)
        for ws in dead: await self.disconnect(room,ws)
    async def _listen(self,room):
        pubsub=self.redis.pubsub()
        await pubsub.subscribe(f'clarifai:chat:{room}')
        if room in self.pubsub_ready: self.pubsub_ready[room].set()
        try:
            async for event in pubsub.listen():
                if event.get('type')=='message':
                    try: await self._local_broadcast(room,json.loads(event['data']))
                    except Exception: pass
        finally: await pubsub.aclose()
    async def broadcast(self,room,payload):
        if self.redis:
            await self.redis.publish(f'clarifai:chat:{room}',json.dumps(payload,default=str))
        else:
            await self._local_broadcast(room,payload)

hub=ChatSocketHub()
