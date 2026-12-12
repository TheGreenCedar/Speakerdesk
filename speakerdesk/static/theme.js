'use strict';
(() => {
  const root=document.documentElement, media=matchMedia('(prefers-color-scheme: dark)');
  let preference;
  function apply(value){
    // Mode-only preferences predate the palette picker.
    preference=/^(?:(montreal|cave|aurora|ember|canopy):)?(light|dark|system)$/.test(value)?value:'system';
    const [mode,palette='montreal']=preference.split(':').reverse();
    root.dataset.palette=palette;
    root.dataset.theme=mode==='system'?(media.matches?'dark':'light'):mode;
    return mode;
  }
  window.speakerdeskTheme={get:()=>preference,set:apply};
  apply(root.dataset.hostTheme);
  media.addEventListener('change',()=>apply(preference));
})();
