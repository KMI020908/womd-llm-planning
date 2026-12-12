import subprocess,sys,json
subprocess.run([sys.executable,'-m','pip','install','-q','pydantic==2.12.3','lm-format-enforcer==0.11.3','transformers==4.57.1','huggingface-hub==0.36.0'],check=True)
import torch
from transformers import AutoTokenizer
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data,build_transformers_prefix_allowed_tokens_fn
from pydantic import BaseModel,ConfigDict,Field,FiniteFloat
from typing import Annotated
class Output(BaseModel):
 model_config=ConfigDict(extra='forbid',strict=True)
 waypoints:Annotated[list[FiniteFloat],Field(min_length=100,max_length=100)]
schema=Output.model_json_schema()
tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct',revision='a09a35458c702b33eeacc393d103063234e8bc28',trust_remote_code=False)
data=build_token_enforcer_tokenizer_data(tok)
for label,values in [
 ('positive',[round((i+1)*1.23,2) for i in range(100)]),
 ('negative',[-round((i+1)*1.23,2) for i in range(100)]),
 ('mixed',([0.01,-0.01,10.25,-10.25,99.99,-99.99,100.0,-100.0,0.0,-0.0]*10)),
 ('exponents',[1e-5,-1e-5,1e5,-1e5]*25)]:
 text=json.dumps({'waypoints':values},separators=(',',':'),allow_nan=False)
 assert len(Output.model_validate_json(text).waypoints)==100
 fn=build_transformers_prefix_allowed_tokens_fn(data,JsonSchemaParser(schema))
 seq=tok('Synthetic format check:',add_special_tokens=False).input_ids
 allowed=fn(0,torch.tensor(seq))
 for i,t in enumerate(tok(text,add_special_tokens=False).input_ids):
  assert t in allowed,(label,i,t,tok.decode([t]),tok.decode(seq[-20:]))
  seq.append(t);allowed=fn(0,torch.tensor(seq))
 assert tok.eos_token_id in allowed,label
 print('NUMERIC_REPLAY_PASS',label,flush=True)
