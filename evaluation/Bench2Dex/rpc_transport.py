"""Isolate broken socket sessions without masking model or protocol errors."""
import json,time
class Disconnected(Exception):pass

def receive_or_disconnect(receive,sock):
 try:return receive(sock)
 except (ConnectionError,TimeoutError) as exc:raise Disconnected(str(exc)) from exc

def send_or_disconnect(send,sock,value):
 try:return send(sock,value)
 except (ConnectionError,TimeoutError) as exc:raise Disconnected(str(exc)) from exc

class session:
 def __init__(self,path):self.path=path
 def __enter__(self):return self
 def __exit__(self,typ,value,tb):
  if typ is not None and issubclass(typ,Disconnected):
   with self.path.open('a') as f:f.write(json.dumps(dict(timestamp=time.time(),error=str(value),scope='connection only; model retained'))+'\n')
   return True
  return False
