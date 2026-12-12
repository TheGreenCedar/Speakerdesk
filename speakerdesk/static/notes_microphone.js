// The context resamples to 16 kHz and downmixes to one input channel.
class DictationPCM extends AudioWorkletProcessor {
  constructor(){
    super();
    this.buffer=new Int16Array(24*sampleRate);
    this.count=0;
    this.port.onmessage=()=>this.finish();
  }
  finish(){
    if(!this.buffer)return;
    const pcm=this.buffer.slice(0,this.count);
    this.buffer=null;
    this.port.postMessage(pcm,[pcm.buffer]);
  }
  process(inputs){
    if(!this.buffer)return false;
    const samples=inputs[0]?.[0];
    if(!samples?.length)return true;
    if(!this.count)this.port.postMessage('listening');
    for(const sample of samples){
      this.buffer[this.count++]=Math.max(-32768,Math.min(32767,Math.round(sample*32768)));
      if(this.count===this.buffer.length){this.finish();return false;}
    }
    return true;
  }
}
registerProcessor('speakerdesk-dictation',DictationPCM);
