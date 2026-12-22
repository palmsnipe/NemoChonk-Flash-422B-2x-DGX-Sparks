"""LAN OpenAI front end. Only trusted local IDs reach the private Q45 listener."""
import base64, collections, hashlib, http.client, http.server, io, json, os
from pathlib import Path
import struct, subprocess, sys, threading, time
from PIL import Image, ImageOps

ROOT = Path.cwd()
CACHE = ROOT / "runtime/vision-cache"
CACHE.mkdir(mode=0o700, exist_ok=True)
MAX_BYTES = 64 << 20
MAX_CACHE = 1 << 30
BACKEND = 18888
Image.MAX_IMAGE_PIXELS = 12000000
lock = threading.Lock()
slots = threading.BoundedSemaphore(4)
workers = []
entries = collections.OrderedDict()
refs = collections.Counter()
hits = misses = 0
# Never recycle an ID with live prefix states, even after gateway restart.
counter = CACHE / "counter"
sequence = int(counter.read_text()) if counter.exists() else 0

def start_workers(worker):
    for rank in range(2):
        cmd = ["runtime/pixtral",str(rank),f"runtime/pixtral{rank}.bin"]
        if rank:
            cmd = ["ssh","-T","-oBatchMode=yes","-oServerAliveInterval=10",
                   "-oServerAliveCountMax=3",worker,"cd "+str(ROOT)+" && exec "+" ".join(cmd)]
        workers.append(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE))

def encode(pixels, w, h):
    header = struct.pack("<II",w,h)
    for rank,proc in enumerate(workers):
        if proc.poll() is not None:
            raise RuntimeError("encoder exited")
        proc.stdin.write(header)
        proc.stdin.write(pixels)
        proc.stdin.flush()
        size = w*h*(4096 if rank == 0 else 2816)
        pixels = proc.stdout.read(size)
        if len(pixels) != size:
            raise RuntimeError("short encoder response")
    return pixels

def path(i):
    return CACHE / f"{i}.bf16"

def image(url, held):
    global hits, misses, sequence
    if not isinstance(url,str) or not url.startswith("data:image/") or ";base64," not in url[:100]:
        raise ValueError("Use an inline base64 PNG, JPEG or WebP")
    data = base64.b64decode(url.split(",",1)[1],validate=True)
    key = hashlib.sha256(data).digest()
    with lock:
        if key in entries:
            hits += 1
            entries.move_to_end(key)
            item = entries[key]
        else:
            t = time.monotonic()
            with Image.open(io.BytesIO(data),formats=["PNG","JPEG","WEBP"]) as src:
                if src.width*src.height > Image.MAX_IMAGE_PIXELS or getattr(src,'is_animated',False):
                    raise ValueError("Expected one still image up to 12 MP")
                img = ImageOps.exif_transpose(src)
                if "A" in img.getbands() or "transparency" in img.info:
                    fg = img.convert("RGBA")
                    img = Image.new("RGB",fg.size,"white")
                    img.paste(fg,mask=fg.getchannel("A"))
                else:
                    img = img.convert("RGB")
                # Avoid thousands of identical patch vectors on flat backgrounds.
                limit = 224 if all(lo == hi for lo,hi in img.getextrema()) else 896
                ratio = max(1,max(img.size)/limit)
                w,h = [2*((max(1,round(x/ratio))+27)//28) for x in img.size]
                pixels = img.resize((w*14,h*14),Image.Resampling.BOX).tobytes()
            size = w*h*2816
            used = sum(v[3] for v in entries.values())
            while used+size > MAX_CACHE:
                victim = next((k for k,v in entries.items() if not refs[v[0]]),None)
                if victim is None:
                    raise ValueError("Image working set exceeds cache capacity")
                old = entries.pop(victim)
                path(old[0]).unlink()
                used -= old[3]
            if sequence >= 1048575:
                raise RuntimeError("image ID range exhausted")
            result = encode(pixels,w,h)
            sequence += 1
            tmp = counter.with_suffix(".tmp")
            tmp.write_text(str(sequence))
            tmp.replace(counter)
            with path(sequence).open("xb") as out:
                out.write(result)
            item = entries[key] = (sequence,w//2,h//2,size)
            misses += 1
            print(f"vision id={sequence} grid={w//2}x{h//2} seconds={time.monotonic()-t:.3f}",flush=True)
        i,cols,rows,_ = item
        refs[i] += 1
        held.append(i)
        return dict(type="q45_pixels",entry=i,rows=rows,cols=cols)

def prepare(req,held):
    if not isinstance(req,dict): raise ValueError("Expected JSON object")
    for m in req.get("messages",[]):
        parts = m.get("content")
        if not isinstance(parts,list): continue
        for j,p in enumerate(parts):
            if not isinstance(p,dict): raise ValueError("Malformed content part")
            if p.get("type") in ("text","input_text") and isinstance(p.get("text"),str):
                parts[j] = {"type":"text","text":p["text"]}
            elif p.get("type")=="image_url" and m.get("role")=="user":
                parts[j] = image(p["image_url"]["url"],held)
            else:
                raise ValueError("Only text and user image_url content supported")
    return json.dumps(req,ensure_ascii=False,separators=(",",":")).encode()

class Handler(http.server.BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(120)
    def log_message(self,*args): pass
    def reply(self,status,data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path=="/vision/status":
            return self.reply(200,dict(hits=hits,misses=misses,entries=len(entries),
                healthy=all(p.poll() is None for p in workers)))
        self.forward(False)
    def do_POST(self):
        self.forward(True)
    def forward(self,post):
        if post and not slots.acquire(timeout=120):
            return self.reply(503,{"error":"All slots busy"})
        held = []
        con = http.client.HTTPConnection("127.0.0.1",BACKEND,timeout=1800)
        sent = False
        try:
            if not self.path.startswith("/") or self.path.startswith("//"):
                raise ValueError("Invalid path")
            body = None
            if post:
                size = int(self.headers.get("Content-Length","0"))
                if not 0 < size <= MAX_BYTES or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Expected Content-Length up to 64 MiB")
                body = prepare(json.loads(self.rfile.read(size)),held)
                if len(body) > 15<<20: raise ValueError("Rendered request is too large")
            con.request(self.command,self.path,body,{"Content-Type":"application/json"})
            r = con.getresponse()
            self.send_response(r.status)
            for header in ("Content-Type","Content-Length","Cache-Control"):
                if r.getheader(header): self.send_header(header,r.getheader(header))
            self.send_header("Connection","close")
            self.end_headers()
            sent = True
            while chunk := r.read1(65536):
                self.wfile.write(chunk)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except (ValueError,TypeError,KeyError,AttributeError,Image.DecompressionBombError,Image.UnidentifiedImageError) as e:
            if not sent: self.reply(400,{"error":{"message":str(e)[:180],"type":"invalid_request_error"}})
        except Exception as e:
            print("vision backend error",type(e).__name__,flush=True)
            if not sent: self.reply(503,{"error":"Vision encoder or engine unavailable"})
        finally:
            con.close()
            if held:
                with lock:
                    for i in held:
                        refs[i]-=1
                        if not refs[i]: del refs[i]
            if post: slots.release()

if __name__=="__main__":
    os.umask(0o077)
    # Only this process can submit requests to the paired backend in normal use.
    # Remove the previous run's disposable embeddings, never model files.
    lanes = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    if lanes not in (4, 8): raise ValueError("Unsupported slot count")
    slots = threading.BoundedSemaphore(lanes)
    http.server.ThreadingHTTPServer.request_queue_size = 2 * lanes
    server = http.server.ThreadingHTTPServer((sys.argv[1],int(sys.argv[2])),Handler, bind_and_activate=False)
    server.server_bind()
    for f in CACHE.glob("*.bf16"):
        if f.stem.isdecimal() and int(f.stem)<=sequence: f.unlink()
    start_workers(sys.argv[3])
    warm=encode(bytes(224*224*3),16,16)
    if not any(warm): raise RuntimeError("Empty vision output")
    server.server_activate()
    print("Pixtral ready",flush=True)
    server.serve_forever()
