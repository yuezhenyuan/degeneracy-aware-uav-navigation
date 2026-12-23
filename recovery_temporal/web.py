"""Read-only loopback dashboard; Basic authentication protects optional HTTPS tunnel."""
import argparse,base64,hmac,json,mimetypes
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from recovery_overnight.common import read

ALLOWED={'OVERNIGHT_REPORT.md','all_trials.csv','per_trajectory_results.csv','ablation_results.csv','method_comparison.png','robustness_comparison.png','training_curves.png','residual_direction.png','best_config.yaml','REPORT.md','physical_floor.png','gpu_utilization.png','review_summary.csv'}

def run(root,port):
    root=Path(root);credentials=read(root/'web_credentials.json');expected='Basic '+base64.b64encode((credentials['username']+':'+credentials['password']).encode()).decode()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def do_GET(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),expected):
                self.send_response(401);self.send_header('WWW-Authenticate','Basic realm="DARD-Nav private experiments"');self.end_headers();return
            path=self.path.split('?',1)[0]
            if path=='/':data=(Path(__file__).parent/'web.html').read_bytes();kind='text/html; charset=utf-8'
            elif path=='/api/progress':data=(root/'progress.json').read_bytes()if(root/'progress.json').exists()else b'{}';kind='application/json'
            else:
                name='OVERNIGHT_REPORT.md'if path=='/report'else path.rsplit('/',1)[-1]
                if name not in ALLOWED or not(root/'remote_reports'/name).is_file():self.send_error(404);return
                data=(root/'remote_reports'/name).read_bytes();kind=mimetypes.guess_type(name)[0]or'text/plain'
                if name.endswith('.md'):kind='text/plain; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--port',type=int,default=8766);a=p.parse_args();run(a.root,a.port)
