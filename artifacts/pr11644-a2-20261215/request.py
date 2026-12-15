import base64, json, time, urllib.request, urllib.error, wave, io
url="http://127.0.0.1:18080"
def get(path):
    with urllib.request.urlopen(url+path, timeout=15) as r: return json.load(r)
for i in range(240):
    try:
        models=get("/v1/models")
        break
    except Exception:
        time.sleep(5)
else: raise RuntimeError("server not ready")
model=models["data"][0]["id"]
print("MODEL",model,flush=True)
body={"model":model,"modalities":["text","audio"],"chat_template_kwargs":{"use_tts_template":True},"temperature":0,"max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"Say hello and introduce yourself in one sentence."}]}]}
for i in range(2):
    req=urllib.request.Request(url+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=600) as r:
        result=json.load(r)
        print("HTTP",i,r.status,flush=True)
    open("/tmp/response%d.json"%i,"w").write(json.dumps(result))
    def summarize(obj, path=""):
        if isinstance(obj,dict):
            for k,v in obj.items(): summarize(v,path+"/"+k)
        elif isinstance(obj,list):
            if len(obj)<12:
                for j,v in enumerate(obj): summarize(v,path+"/"+str(j))
            else: print("LIST",path,len(obj),flush=True)
        elif isinstance(obj,str):
            if len(obj)>1000:
                try:
                    data=base64.b64decode(obj,validate=True)
                    if data[:4]==b"RIFF":
                        with wave.open(io.BytesIO(data)) as w:
                            print("WAV",path,len(data),w.getframerate(),w.getnframes(),flush=True)
                    else: print("B64",path,len(data),flush=True)
                except Exception: print("STRING",path,len(obj),flush=True)
            elif path.endswith("/content") or path.endswith("/text"): print("TEXT",path,obj[:160],flush=True)
    summarize(result)
print("REQUESTS_DONE",flush=True)
