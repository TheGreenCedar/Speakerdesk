// Stream mono PCM16 in half-second packets. Only Stop flushes a short tail.
class DictationPCM extends AudioWorkletProcessor {
  constructor(){
    super();
    this.buffer=new Int16Array(sampleRate/2);
    this.count=0;
    this.listening=false;
    this.port.onmessage=()=>this.flush(true);
  }
  flush(last){
    if(!this.buffer)return;
    const pcm=last?this.buffer.slice(0,this.count):this.buffer;
    this.buffer=last?null:new Int16Array(sampleRate/2);
    this.count=0;
    this.port.postMessage({pcm,last},[pcm.buffer]);
  }
  process(inputs){
    if(!this.buffer)return false;
    const samples=inputs[0]?.[0];
    if(!samples?.length)return true;
    if(!this.listening){
      this.listening=true;
      this.port.postMessage('listening');
    }
    for(const sample of samples){
      this.buffer[this.count++]=Math.max(-32768,Math.min(32767,Math.round(sample*32768)));
      if(this.count===this.buffer.length)this.flush(false);
    }
    return true;
  }
}
registerProcessor('speakerdesk-dictation',DictationPCM);
