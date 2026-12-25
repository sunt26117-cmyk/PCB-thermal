from intake import archive, parts
import json, webbrowser, os, secrets, threading, traceback
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from engine import run
token=secrets.token_hex(20)
class App(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json',code=200):
        buf=data.encode()
        self.send_response(code)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)
    def do_GET(self):
        if self.headers.get('Host')!=host or self.path!='/':return self.send_error(404)
        self.reply(Path(__file__).with_name('index.html').read_text(encoding='utf8').replace('TOKEN_HERE',token),'text/html')
    def do_POST(self):
        if self.headers.get('Host')!=host or self.headers.get('X-Local')!=token or self.path not in ['/preview','/solve','/archive','/parts']:return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<80000000:raise ValueError('请求超过 80 MB')
            raw=self.rfile.read(n)
            if self.path=='/archive':result=archive(raw)
            elif self.path=='/parts':result=parts(json.loads(raw))
            else:result=run(json.loads(raw),self.path=='/preview')
            payload=json.dumps(result,allow_nan=False)
        except Exception as exc:
            traceback.print_exc()
            return self.reply(json.dumps({'error':str(exc) or type(exc).__name__}),code=400)
        self.reply(payload)
if __name__=='__main__':
    server=HTTPServer(('127.0.0.1',0),App)
    host='127.0.0.1:'+str(server.server_port)
    url='http://'+host+'/'
    print(url,flush=True)
    if not os.getenv('NO_OPEN'):threading.Timer(.5,webbrowser.open,args=[url]).start()
    server.serve_forever()
