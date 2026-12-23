"""Localhost-only standard-library dashboard; no external services or JS CDNs."""
import argparse
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DARD-Nav训练进度</title>
<style>body{font:16px system-ui;background:#f3f5f9;color:#23334d;margin:0;padding:24px}main{max-width:1180px;margin:auto}h1{font-size:26px}article{background:white;border-radius:12px;padding:20px;margin:16px 0;box-shadow:0 2px 12px #2030500a}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}.card{background:#eef3fa;border-radius:8px;padding:14px}.value{font-size:22px;font-weight:650;margin-top:6px}progress{width:100%;height:24px}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}svg{width:100%;height:210px}small{color:#607087}code{overflow-wrap:anywhere}.ok{color:#167746}.error{color:#bd293e}</style>
<main><h1>DARD-Nav 第一轮正式训练</h1><small>主方法 weak · 对照 raw · FP32 · 页面每5秒更新 · 测试集不参与选模型</small>
<article><div id="state">连接中…</div><progress id="bar" max="1" value="0"></progress><div class="cards" style="margin-top:16px"><div class="card">Epoch<div class="value" id="epoch">—</div></div><div class="card">当前Batch<div class="value" id="batch">—</div></div><div class="card">预计剩余<div class="value" id="eta">—</div></div><div class="card">GPU利用率 / 显存<div class="value" id="gpu">—</div></div></div></article>
<div class="charts"><article><b>Training loss</b><svg id="loss" viewBox="0 0 500 210"></svg></article><article><b>Validation velocity RMSE (m/s)</b><svg id="vel" viewBox="0 0 500 210"></svg><small>蓝 weak · 橙 raw · 灰 baseline</small></article><article><b>Validation position RMSE (m)</b><svg id="pos" viewBox="0 0 500 210"></svg><small>逐轨迹独立积分；蓝 weak · 橙 raw · 灰 baseline</small></article></div>
<article><b>最佳验证权重</b><p id="best">—</p><p id="latest">—</p><small>last.pt保留最近完成epoch的优化器及随机状态。最终曲线和验证报告在训练结束后自动生成。</small></article><article><b>运行目录</b><p><code id="directory">—</code></p><small id="updated"></small></article></main>
<script>
const show=(id,v)=>document.getElementById(id).textContent=v;
function fmt(v,n=5){return v==null?'—':Number(v).toFixed(n)}
function duration(v){if(v==null||!isFinite(v))return '估算中';let m=Math.ceil(v/60);return m>=60?`${Math.floor(m/60)}小时${m%60}分`:`${m}分钟`}
function chart(id,rows,keys){let svg=document.getElementById(id);let values=keys.flatMap(k=>rows.map(r=>Number(r[k])).filter(Number.isFinite));if(!values.length){svg.innerHTML='<text x="30" y="100" fill="#607087">等待第一个epoch完成</text>';return}let lo=Math.min(...values),hi=Math.max(...values);if(hi===lo){hi+=.01;lo-=.01}let n=Math.max(1,rows.length-1),x=i=>52+i/n*425,y=v=>170-(v-lo)/(hi-lo)*145;let text='';for(let i=0;i<4;i++){let v=lo+(hi-lo)*i/3;let yy=y(v);text+=`<line x1="52" y1="${yy}" x2="477" y2="${yy}" stroke="#e5eaf2"/><text x="1" y="${yy+4}" font-size="10">${v.toPrecision(3)}</text>`}keys.forEach((k,j)=>{let pts=rows.map((r,i)=>`${x(i)},${y(Number(r[k]))}`).join(' ');text+=`<polyline fill="none" stroke="${['#3568c4','#e0912a','#8a939e'][j]}" stroke-width="2" points="${pts}"/>`});text+=`<text x="50" y="197" font-size="12">Epoch ${rows[0].epoch}</text><text x="411" y="197" font-size="12">${rows.at(-1).epoch}</text>`;svg.innerHTML=text}
async function update(){try{let res=await fetch('/api/state',{cache:'no-store'});let d=await res.json(),p=d.progress,h=d.history,b=p.best||{};show('state',`${p.stage||'初始化'} · PID ${p.pid||'—'} · 后台服务 ${d.service}`);document.getElementById('bar').value=p.stage==='complete'?1:(p.overall_fraction||0);show('epoch',`${p.epoch||0} / ${p.total_epochs||100}`);show('batch',`${p.batch||0} / ${p.total_batches||'—'}`);show('eta',p.stage==='complete'?'已完成':duration(p.eta_seconds));let g=d.gpu;show('gpu',g?`${g.utilization}% / ${g.used} MiB`:'等待GPU数据');show('directory',d.directory);show('best',`best_velocity.pt：Epoch ${b.velocity?.epoch??'—'}，${fmt(b.velocity?.value)} m/s；best_position.pt：Epoch ${b.position?.epoch??'—'}，${fmt(b.position?.value)} m`);let last=h.at(-1);show('latest',last?`最近完成Epoch ${last.epoch}：loss ${fmt(last.training_loss)}，weak位置RMSE ${fmt(last.validation_position_rmse_m)} m，平均末端误差 ${fmt(last.validation_endpoint_error_m)} m，耗时 ${fmt(last.epoch_duration_s,1)} s`:'首个epoch尚未完成');show('updated','最近刷新：'+new Date().toLocaleTimeString());chart('loss',h,['training_loss']);let c=h.map(r=>({...r,baseline_velocity:r.metrics.baseline.velocity_rmse_3d_mps,baseline_position:r.metrics.baseline.position_rmse_3d_m}));chart('vel',c,['validation_velocity_rmse_mps','raw_validation_velocity_rmse_mps','baseline_velocity']);chart('pos',c,['validation_position_rmse_m','raw_validation_position_rmse_m','baseline_position']);if(d.failure)show('state','失败：'+d.failure.error)}catch(e){show('state','连接暂时中断，正在重试；训练仍由服务器后台独立运行。')}}update();setInterval(update,5000);
</script></html>'''


def serve(run, port=8765, unit='uav-dard-training-20261214-001'):
    run = Path(run).resolve()
    cache = dict(at=0., value=None)
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass
        def do_GET(self):
            if self.path == '/':
                data, mime = PAGE.encode(), 'text/html; charset=utf-8'
            elif self.path == '/api/state':
                def read(name, default):
                    try:return json.loads((run / name).read_text())
                    except (OSError, ValueError):return default
                rows=[]
                try:
                    for line in (run/'history.jsonl').read_text().splitlines():
                        try:rows.append(json.loads(line))
                        except ValueError:pass
                except OSError:pass
                with lock:
                    if time.monotonic()-cache['at']>3:
                        try:
                            text=subprocess.check_output(['nvidia-smi','-i',os.environ.get('DARD_GPU_UUID','0'),
                                '--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=4).strip().split(', ')
                            cache['value']=dict(utilization=float(text[0]),used=float(text[1]),total=float(text[2]))
                        except (OSError,ValueError,subprocess.SubprocessError):cache['value']=None
                        cache['at']=time.monotonic()
                launch=read('launch.json',{})
                pid=launch.get('training_pid',0)
                try:
                    stat=Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()
                    service='running' if stat[0]!='Z' and (not launch.get('start_ticks') or int(stat[19])==launch['start_ticks']) else 'stopped'
                except OSError:service='stopped' if pid else 'starting'
                data=json.dumps(dict(progress=read('progress.json',{}),history=rows,gpu=cache['value'],
                    failure=read('failure.json',None),directory=str(run),service=service),allow_nan=False).encode()
                mime='application/json'
            else:
                self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print('Dashboard: http://127.0.0.1:%d (localhost only)'%port,flush=True)
    server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--port',type=int,default=8765);parser.add_argument('--unit',default='uav-dard-training-20261214-001')
    a=parser.parse_args();serve(a.run,a.port,a.unit)
