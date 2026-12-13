// Accelerate the real worklet and session clock. The fake recognizer names each
// sample interval so a missing, duplicated or reordered interval fails the test.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function fixture(api){
  const track={stop(){}};
  let processor;
  const env={
    window:{},config:{},updateFrozen:false,recoveryClosing:false,isLive:()=>false,
    liveStatuses:[],meeting:null,setupState:{core_ready:true,automatic_language:true},modelSetupRequest:false,
    api,Math,performance,AbortController,setTimeout,clearTimeout,setInterval,clearInterval,
    navigator:{mediaDevices:{getUserMedia:()=>Promise.resolve({getAudioTracks:()=>[track],getTracks:()=>[track]})}},
    AudioContext:class {
      sampleRate=16000; audioWorklet={addModule(){}};
      resume(){} close(){return Promise.resolve();}
      createMediaStreamSource(){return {connect:()=>({connect(){}})};}
    },
    AudioWorkletNode:class {
      constructor(){
        processor=new env.Processor();
        this.port={postMessage:data=>processor.port.onmessage({data})};
        processor.port.postMessage=data=>this.port.onmessage({data});
      }
      disconnect(){}
    },
    sampleRate:16000,AudioWorkletProcessor:class{port={};},
    registerProcessor:(_,c)=>env.Processor=c
  };
  const script=filename=>fs.readFileSync('speakerdesk/static/'+filename+'.js','utf8');
  vm.runInNewContext(script('notes_microphone'),env);
  vm.runInNewContext(script('notes_dictation').split('window.noteDictation=')[0],env);
  const mic=env.window.speakerdeskDictation, previews=[], results=[], status=[];
  const send=n=>processor.process([[new Float32Array(8000).fill((n+1)/32768)]]);
  return {mic,send,previews,results,status,open:()=>mic.start({
    onPreview:(stable,draft)=>previews.push([stable,draft]),onStatus:text=>status.push(text),
    onResult:r=>results.push(r)
  })};
}
test('10 and 30 minutes keep streaming, revise provisional words and insert each sample once',async()=>{
  for(const minutes of [10,30]){
    let busy=false;
    const f=fixture(async(_,{body})=>{
      assert(!busy);busy=true;
      await tick();busy=false;
      assert(body.length<=24*16000);
      return {text:body[0]+'-'+body.at(-1)};
    });
    await f.open();
    for(let i=0;i<minutes*120;i++){
      f.send(i);
      if(i%4===0)await tick();
    }
    await tick();
    assert.equal(f.results.length,0);
    assert(f.mic.active());
    const updates=f.previews.filter(([stable,draft])=>!stable && draft);
    assert(updates.length>=2);
    assert.notEqual(updates[0][1],updates[1][1]);
    f.mic.finish();
    for(let i=0;i<200 && f.mic.active();i++)await tick();
    assert.equal(f.results.length,1);
    let next=1;
    for(const interval of f.results[0].text.split(' ')){
      const [start,end]=interval.split('-').map(Number);
      assert.equal(start,next);
      next=end+1;
    }
    assert.equal(next,minutes*120+1);
    assert(!f.results[0].partial);
  }
});
test('slow cancelled replies cannot insert in the next session',async()=>{
  let respond;
  const f=fixture(()=>new Promise(resolve=>{respond=resolve;}));
  await f.open();
  for(let i=0;i<4;i++)f.send(i);
  const stale=respond;
  f.mic.cancel();
  await f.open();
  f.send(1);
  f.mic.finish();
  stale({text:'old'});
  await tick();
  assert.equal(f.previews.length,0);
  respond({text:'new'});
  await tick();
  assert.equal(f.results.length,1);
  assert.equal(f.results[0].text,'new');
});
test('silence does not end a recording and failures keep recognized words as a draft',async()=>{
  let attempts=0;
  const f=fixture(async()=>{
    if(++attempts===1)throw Object.assign(new Error('no speech'),{status:422});
    if(attempts===2)return {text:'heard before disconnect'};
    throw new Error('Disconnected');
  });
  await f.open();
  for(let i=0;i<16;i++){
    f.send(i);
    await tick();
  }
  assert(!f.mic.active());
  assert.equal(f.results.length,1);
  assert.equal(f.results[0].text,'heard before disconnect');
  assert(f.results[0].partial);
});
