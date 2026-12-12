"""Awaz Tarjuman CLEAN - two-way voice interpreter, sab offline.
Mic dabao -> bolo -> mic dobara dabao -> Whisper (laptop ke andar)
alfaz pehchanta hai -> tarjuma -> awaz mein sunata hai.
Koi Chrome speech service nahi, koi internet nahi chahiye.
Chalao: python run.py   Phir: http://127.0.0.1:8770
Check:  http://127.0.0.1:8770/health
"""
import json, os, pathlib, shutil, socket, subprocess, sys, tempfile, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
PORT = int(os.environ.get("AWA_TARJUMAN_PORT", "8787"))
WLANG = {"pashto": "ps", "punjabi": "pa", "urdu": "ur", "english": "en"}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Awaz Tarjuman آواز ترجمان</title><style>
*{box-sizing:border-box}body{margin:0;background:#f7f5f0;color:#1f2937;
font-family:"Segoe UI",system-ui,sans-serif}main{max-width:900px;margin:auto;padding:20px 14px}
h1{text-align:center;color:#0f766e;margin:6px} .sub{text-align:center;color:#555}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:700px){.panels{grid-template-columns:1fr}}
.card{background:#fff;border:1px solid #e5e0d5;border-radius:16px;padding:18px;text-align:center}
.langs{display:flex;gap:8px;justify-content:center;margin:10px}
.lang{border:2px solid #ccc;background:#fff;border-radius:99px;padding:8px 16px;font-weight:700;cursor:pointer}
.lang.sel{background:#0f766e;color:#fff;border-color:#0f766e}
.mic{width:110px;height:110px;border-radius:50%;border:none;background:#0f766e;color:#fff;
font-size:2.6rem;cursor:pointer;box-shadow:0 8px 20px rgba(0,0,0,.25)}
.mic.b{background:#b45309}.mic.on{animation:p 1s infinite}
@keyframes p{50%{transform:scale(1.12)}}
.status{font-weight:700;min-height:44px;margin:12px 0;color:#374151}
.heard{font-size:1.2rem;font-weight:700;color:#0f766e;min-height:30px}
input{width:70%;padding:12px;border:2px solid #ccc;border-radius:10px;font-size:1rem}
.go{padding:12px 16px;border:none;border-radius:10px;background:#0f766e;color:#fff;font-weight:700;cursor:pointer}
.ex{margin:4px;border:1px dashed #bbb;background:#fffdf8;border-radius:99px;padding:6px 12px;cursor:pointer}
#result{display:none;margin-top:16px}.trans{font-size:2rem;font-weight:800;color:#134e4a}
.roman{font-size:1.2rem;color:#444}.suno{margin-top:12px;border:none;border-radius:99px;
padding:14px 36px;font-size:1.2rem;font-weight:800;background:#d97706;color:#fff;cursor:pointer}
#demo{display:block;margin:14px auto;border:none;border-radius:99px;padding:14px 30px;
font-size:1.1rem;font-weight:800;background:#134e4a;color:#fff;cursor:pointer}
</style></head><body><main>
<h1>Awaz Tarjuman آواز ترجمان</h1>
<p class="sub">Apni zubaan bolo, jawab apni zubaan mein suno. Internet nahi chahiye.</p>
<button id="demo">▶ Auto Demo chalao (poori guftagu awaz mein)</button>
<div class="panels">
<section class="card"><h2>Person A</h2><div class="langs" id="langsA"></div>
<button class="mic" id="micA">🎤</button>
<div class="status" id="stA">Mic dabao, bolo, phir mic dobara dabao</div>
<div class="heard" id="heardA"></div>
<input id="inA" placeholder="ya yahan likho"><button class="go" id="goA">Tarjuma</button>
<div id="exA"></div></section>
<section class="card"><h2>Person B</h2><div class="langs" id="langsB"></div>
<button class="mic b" id="micB">🎤</button>
<div class="status" id="stB">Mic dabao, bolo, phir mic dobara dabao</div>
<div class="heard" id="heardB"></div>
<input id="inB" placeholder="ya yahan likho"><button class="go" id="goB">Tarjuma</button>
<div id="exB"></div></section>
</div>
<section class="card" id="result"><div id="orig"></div><div>⬇ tarjuma</div>
<div class="trans" id="trans"></div><div class="roman" id="roman"></div>
<button class="suno" id="suno">🔊 Dobara suno</button>
<div class="status" id="voiceNote"></div></section>
</main><script>
"use strict";const $=id=>document.getElementById(id);
const L={pashto:"Pashto پښتو",punjabi:"Punjabi پنجابی",urdu:"Urdu اردو",english:"English"};
let langA="punjabi",langB="urdu",lastSpeak=null,rec=null;
const EX={punjabi:["mainu doctor chahida hai","mere seene vich dard hai"],
pashto:["mata doctor pakar de"],urdu:["mujhe doctor chahiye","dawai kab leni hai"],
english:["i need a doctor"]};
function render(){
 const mk=(el,opts,cur,fn)=>{el.innerHTML="";opts.forEach(l=>{const b=document.createElement("button");
  b.className="lang"+(l===cur?" sel":"");b.textContent=L[l];b.onclick=()=>fn(l);el.appendChild(b);});};
 mk($("langsA"),["pashto","punjabi"],langA,l=>{langA=l;render();});
 mk($("langsB"),["urdu","english"],langB,l=>{langB=l;render();});
 const ex=(el,lang,side)=>{el.innerHTML="";(EX[lang]||[]).forEach(t=>{
  const b=document.createElement("button");b.className="ex";b.textContent=t;
  b.onclick=()=>{$(side==="A"?"inA":"inB").value=t;unlock();run(side,t);};el.appendChild(b);});};
 ex($("exA"),langA,"A");ex($("exB"),langB,"B");
}
/* awaz bahar: pehle Windows awaz, na mile to browser awaz */
const player=new Audio();let actx=null;
function unlock(){try{if(!actx)actx=new(window.AudioContext||window.webkitAudioContext)();
 if(actx.state==="suspended")actx.resume();}catch(e){}
 try{player.src="data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
 const p=player.play();if(p)p.then(()=>player.pause()).catch(()=>{});}catch(e){}}
function speak(roman){
 lastSpeak=roman;$("voiceNote").textContent="🔊 Awaz aa rahi hai…";
 let done=false;const fb=()=>{if(done)return;done=true;
  try{const u=new SpeechSynthesisUtterance(roman);u.rate=.85;
   speechSynthesis.cancel();speechSynthesis.speak(u);
   $("voiceNote").textContent="🔊 Browser awaz se sunaya gaya.";}
  catch(e){$("voiceNote").textContent="Awaz nahi chali: "+e.message;}};
 player.onerror=fb;player.onplaying=()=>{done=true;
  $("voiceNote").textContent="🔊 Windows awaz se sunaya gaya.";};
 player.src="/api/tts?text="+encodeURIComponent(roman);
 const p=player.play();if(p)p.catch(fb);
 setTimeout(()=>{if(player.paused&&player.readyState<3)fb();},5000);
}
$("suno").onclick=()=>{unlock();if(lastSpeak)speak(lastSpeak);};
/* tarjuma */
async function run(side,text){
 text=(text||$(side==="A"?"inA":"inB").value).trim();if(!text)return;
 const src=side==="A"?langA:langB,tgt=side==="A"?langB:langA;
 const st=$(side==="A"?"stA":"stB");st.textContent="Tarjuma ho raha hai…";
 try{
  const r=await fetch("/api/translate",{method:"POST",
   headers:{"Content-Type":"application/json"},
   body:JSON.stringify({text,source_lang:src,target_lang:tgt})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||"tarjuma fail");
  $("result").style.display="block";
  $("orig").textContent=text;
  $("trans").textContent=d.best.translation_script||d.best.translation;
  $("roman").textContent=d.best.translation_roman||"";
  st.textContent="✅ Ho gaya";
  speak(d.best.translation_roman||d.best.translation);
  return d;
 }catch(e){st.textContent="⚠️ "+e.message;}
}
$("goA").onclick=()=>{unlock();run("A");};
$("goB").onclick=()=>{unlock();run("B");};
/* mic: record -> Whisper server -> tarjuma -> awaz */
function wavBlob(samples,rate){
 const buf=new ArrayBuffer(44+samples.length*2),v=new DataView(buf);
 const w=(o,t)=>{for(let i=0;i<t.length;i++)v.setUint8(o+i,t.charCodeAt(i));};
 w(0,"RIFF");v.setUint32(4,36+samples.length*2,true);w(8,"WAVEfmt ");
 v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
 v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);
 v.setUint16(34,16,true);w(36,"data");v.setUint32(40,samples.length*2,true);
 let o=44;for(const s of samples){const c=Math.max(-1,Math.min(1,s));
  v.setInt16(o,c<0?c*32768:c*32767,true);o+=2;}
 return new Blob([buf],{type:"audio/wav"});
}
async function mic(side){
 const st=$(side==="A"?"stA":"stB"),btn=$(side==="A"?"micA":"micB"),
       heard=$(side==="A"?"heardA":"heardB"),input=$(side==="A"?"inA":"inB");
 if(rec&&rec.side===side){rec.stop();return;}
 if(rec){st.textContent="Pehle doosra mic band karo";return;}
 unlock();let stream;
 try{stream=await navigator.mediaDevices.getUserMedia({audio:true});}
 catch(e){st.textContent="🚫 Mic ki ijazat nahi mili. Address bar ke mic icon se Allow karo, page refresh karo.";return;}
 const ctx=new(window.AudioContext||window.webkitAudioContext)();
 const src=ctx.createMediaStreamSource(stream),proc=ctx.createScriptProcessor(4096,1,1);
 const chunks=[];proc.onaudioprocess=e=>{const d=e.inputBuffer.getChannelData(0);
 chunks.push(new Float32Array(d));let sum=0;for(const x of d)sum+=x*x;
 const rms=Math.sqrt(sum/d.length),bars=Math.min(20,Math.round(rms*200));
 heard.textContent="🎙️ "+"█".repeat(bars)+"░".repeat(20-bars);};
 src.connect(proc);proc.connect(ctx.destination);
 btn.classList.add("on");st.textContent="🎙️ Sun raha hoon… bolo, phir mic dobara dabao";
 rec={side,stop:async()=>{
  rec=null;btn.classList.remove("on");proc.disconnect();src.disconnect();
  stream.getTracks().forEach(t=>t.stop());const rate=ctx.sampleRate;ctx.close();
  let len=0;chunks.forEach(c=>len+=c.length);
  const all=new Float32Array(len);let off=0;chunks.forEach(c=>{all.set(c,off);off+=c.length;});
  const ratio=rate/16000,out=new Float32Array(Math.floor(len/ratio));
  for(let i=0;i<out.length;i++)out[i]=all[Math.floor(i*ratio)];
  st.textContent="🧠 Alfaz pehchan raha hoon…";
  try{
   const lang=side==="A"?langA:langB;
   const r=await fetch("/api/asr?lang="+lang,{method:"POST",
    headers:{"Content-Type":"audio/wav"},body:wavBlob(out,16000)});
   const d=await r.json();if(!r.ok)throw new Error(d.error||"pehchan fail");
   input.value=d.text;heard.textContent="🗣️ "+d.text;
   await run(side,d.text);
  }catch(e){st.textContent="⚠️ "+e.message;}
 }};
}
$("micA").onclick=()=>mic("A");$("micB").onclick=()=>mic("B");
/* auto demo: poori two-way guftagu */
$("demo").onclick=async()=>{unlock();
 await run("A","mainu doctor chahida hai");
 await new Promise(r=>setTimeout(r,4500));
 await run("B","dawai kab leni hai");};
render();
</script></body></html>"""


def whisper_asr(wav, lang):
    exe = BASE / "whisper" / "Release" / "whisper-cli.exe"
    model = BASE / "whisper" / "ggml-base-q5_1.bin"
    if not exe.exists():
        raise LookupError("whisper folder nahi mila - poori zip Extract All karo")
    if not model.exists():
        raise LookupError("Whisper model nahi mila - poori zip Extract All karo")
    fd, path = tempfile.mkstemp(suffix=".wav", dir=str(BASE))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(wav)
        cmd = [str(exe), "-m", str(model), "-f", path,
               "-l", WLANG.get(lang, "ur"), "-nt", "-np", "-t", "4"]
        out = subprocess.run(cmd, cwd=str(exe.parent), capture_output=True,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=120)
        text = " ".join(out.stdout.split()).strip()
        for junk in ("[BLANK_AUDIO]", "[ Silence ]", "(silence)"):
            text = text.replace(junk, "").strip()
        if not text:
            tail = (out.stderr or "")[-300:]
            raise ValueError("Awaz samajh nahi aayi, qareeb se zor se bolo. "
                             + (("Detail: " + tail) if tail else ""))
        return text
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def windows_tts(text):
    ps = shutil.which("powershell") or shutil.which("powershell.exe")
    if not ps and sys.platform not in ("win32", "msys", "cygwin"):
        return None
    ps = ps or "powershell"
    fd, path = tempfile.mkstemp(suffix=".wav", dir=str(BASE))
    os.close(fd)
    win_path = path
    if sys.platform in ("msys", "cygwin"):
        try:
            win_path = subprocess.run(["cygpath", "-w", path],
                                      capture_output=True, text=True,
                                      timeout=10).stdout.strip() or path
        except Exception:
            pass
    script = ("Add-Type -AssemblyName System.Speech;"
              "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              "$s.Rate=-1;"
              f"$s.SetOutputToWaveFile('{win_path}');"
              "$s.Speak($env:AWAZ_TTS_TEXT);$s.Dispose()")
    try:
        subprocess.run([ps, "-NoProfile", "-Command", script],
                       env=dict(os.environ, AWAZ_TTS_TEXT=text),
                       timeout=30, capture_output=True)
        data = Path(path).read_bytes()
        return data if len(data) > 1000 else None
    except Exception:
        return None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def health():
    lines = [f"Python: {sys.version.split()[0]} platform={sys.platform}",
             f"Folder: {BASE}"]
    for name, p in [("whisper-cli.exe", BASE/"whisper/Release/whisper-cli.exe"),
                    ("Whisper model", BASE/"whisper/ggml-base-q5_1.bin"),
                    ("core.py", BASE/"core.py"),
                    ("phrases.json", BASE/"phrases.json")]:
        lines.append(f"{name}: {'OK ' + str(p.stat().st_size) if p.exists() else 'MISSING!'}")
    lines.append(f"PowerShell: {shutil.which('powershell') or shutil.which('powershell.exe') or 'not in PATH'}")
    try:
        import core
        r = core.translate_sentence("mainu doctor chahida hai", "punjabi", "urdu")
        lines.append("Tarjuma test: " + str(r["best"].get("translation_roman")))
    except Exception as e:
        lines.append("Tarjuma test FAIL: " + str(e))
    return "\n".join(lines)


class H(BaseHTTPRequestHandler):
    def send_bytes(self, data, ctype, status=200):
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, obj, status=200):
        self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(),
                        "application/json; charset=utf-8", status)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/health":
            self.send_bytes(health().encode(), "text/plain; charset=utf-8")
        elif path == "/api/tts":
            text = parse_qs(urlparse(self.path).query).get("text", [""])[0][:300]
            wav = windows_tts(text)
            if wav:
                self.send_bytes(wav, "audio/wav")
            else:
                self.send_json({"error": "Windows TTS unavailable"}, 503)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/asr":
                lang = parse_qs(urlparse(self.path).query).get("lang", ["urdu"])[0]
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 20_000_000:
                    raise ValueError("Recording khaali hai")
                self.send_json({"text": whisper_asr(self.rfile.read(n), lang)})
            elif path == "/api/translate":
                n = int(self.headers.get("Content-Length") or 0)
                d = json.loads(self.rfile.read(n).decode() or "{}")
                import core
                r = core.translate_sentence(str(d.get("text", "")).strip(),
                                            d.get("source_lang"),
                                            d.get("target_lang"))
                self.send_json(r)
            else:
                self.send_json({"error": "not found"}, 404)
        except LookupError as e:
            self.send_json({"error": str(e)}, 503)
        except Exception as e:
            self.send_json({"error": str(e)}, 400)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(health())
    print(f"\nAwaz Tarjuman: http://127.0.0.1:{PORT}")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        print(f"Phone se: http://{s.getsockname()[0]}:{PORT}")
        s.close()
    except Exception:
        pass
    if os.environ.get("AWA_TARJUMAN_NO_BROWSER") != "1":
        try:
            webbrowser.open(f"http://127.0.0.1:{PORT}")
        except Exception:
            pass
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
