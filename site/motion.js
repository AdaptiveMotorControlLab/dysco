// Each trajectory is stored in sample order. Frame interpolation is for display.
(() => {
  const byId = id => document.getElementById(id);
  const load = async name => {
    const response = await fetch("assets/motion/" + name + ".json");
    if (!response.ok) throw new Error("Figure data unavailable: " + name);
    return response.json();
  };

  let activePlayer;
  function player(id, duration, render, format) {
    const root = byId(id);
    const button = root.querySelector("button");
    const range = root.querySelector("input");
    const output = root.querySelector("output");
    const name = button.getAttribute("aria-label").slice(5);
    let frame = 0, last = 1, anim = 0;
    function draw(next = frame) {
      frame = Math.max(0, Math.min(last, next));
      range.value = String(Math.round(frame));
      output.textContent = format(frame);
      range.setAttribute("aria-valuetext", output.textContent);
      render(frame);
    }
    function stop() {
      cancelAnimationFrame(anim);
      anim = 0;
      button.textContent = "Play";
      button.setAttribute("aria-label", "Play " + name);
      if (activePlayer === stop) activePlayer = undefined;
    }
    function play() {
      if (activePlayer) activePlayer();
      activePlayer = stop;
      if (frame >= last) draw(0);
      const origin = performance.now() - duration * frame / last;
      button.textContent = "Pause";
      button.setAttribute("aria-label", "Pause " + name);
      function tick(now) {
        draw((now - origin) * last / duration);
        if (frame < last) anim = requestAnimationFrame(tick);
        else stop();
      }
      anim = requestAnimationFrame(tick);
    }
    button.addEventListener("click", () => anim ? stop() : play());
    range.addEventListener("input", () => { stop(); draw(Number(range.value)); });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(entries => {
        if (!entries[0].isIntersecting) stop();
      }).observe(root.closest(".instrument"));
    }
    return {
      draw, play, stop,
      set(length) {
        stop(); last = length - 1; range.max = String(last); root.hidden = false; draw(last);
      }
    };
  }

  function colors() {
    const styles = getComputedStyle(document.documentElement);
    const names = ["ink","sub","soft","cyan","pink","violet","field","rule","bg"];
    return Object.fromEntries(names.map(key => [key, styles.getPropertyValue("--" + key).trim()]));
  }
  let palette = colors();
  const redraw = [];
  document.addEventListener("dysco-theme", () => { palette = colors(); redraw.forEach(fn => fn()); });
  function watch(canvas, fn) {
    redraw.push(fn);
    if ("ResizeObserver" in window) new ResizeObserver(fn).observe(canvas);
    else window.addEventListener("resize", fn);
  }
  function surface(id) {
    const canvas = byId(id);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return null;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio,0,0,ratio,0,0); ctx.clearRect(0,0,w,h);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    return {ctx,w,h};
  }
  function extent(paths) {
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    for (const path of paths) for (const [x,y] of path) {
      left = Math.min(left,x); right = Math.max(right,x); top = Math.min(top,y); bottom = Math.max(bottom,y);
    }
    return [left,right,top,bottom];
  }
  function fit([left,right,top,bottom], w,h, padding = 12, flip = false) {
    const scale = Math.min((w-2*padding)/Math.max(right-left,.0001),(h-2*padding)/Math.max(bottom-top,.0001));
    return ([x,y]) => [w/2 + (x-(left+right)/2)*scale, h/2 + (flip?-1:1)*(y-(top+bottom)/2)*scale];
  }
  function at(path, frame) {
    const i = Math.min(Math.floor(frame),path.length-1);
    const a=path[i], b=path[Math.min(i+1,path.length-1)], f=frame-i;
    return [a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f];
  }
  function trace(ctx,path,project,color,frame=path.length-1,width=1.3,alpha=1,dashed=false) {
    ctx.beginPath(); ctx.moveTo(...project(path[0]));
    for (let i=1;i<=Math.floor(frame);i++) ctx.lineTo(...project(path[i]));
    ctx.lineTo(...project(at(path,frame)));
    ctx.strokeStyle=color; ctx.lineWidth=width; ctx.globalAlpha=alpha;
    ctx.setLineDash(dashed?[4,4]:[]); ctx.stroke();
    ctx.globalAlpha=1; ctx.setLineDash([]);
  }
  function dot(ctx,xy,color,r=3) {
    ctx.fillStyle=color; ctx.beginPath(); ctx.arc(...xy,r,0,2*Math.PI); ctx.fill();
  }
  function label(ctx,text,x,y,align="left") {
    ctx.fillStyle=palette.sub; ctx.font='13px "Poster Sans",sans-serif'; ctx.textAlign=align; ctx.fillText(text,x,y);
  }
  function reachColor(angle) {
    const dark=document.documentElement.dataset.theme==="dark";
    return "hsl("+((142+angle)%360)+" "+(dark?"81% 69%":"78% 36%")+")";
  }
  const milliseconds = v => (v>0?"+":"")+Math.round(v)+" ms";

  async function motor() {
    const data=await load("motor");
    const select=byId("reach"), flow=byId("flow");
    data.trials.forEach((trial,index) => select.add(new Option(Math.round(trial.angle)+"° · trial "+trial.id,index)));
    select.value=String(data.trials.findIndex(t=>t.id===1486));
    const bounds=extent([...data.means,...data.trials.map(t=>t.latent)]);
    function draw(frame) {
      const trial=data.trials[Number(select.value)];
      const graph=surface("population"), hand=surface("hand");
      if (!graph || !hand) return;
      const {ctx,w,h}=graph, proj=fit(bounds,w,h,9);
      if (flow.checked) for (const path of data.flow) trace(ctx,path,proj,palette.field,undefined,1,.52);
      data.means.forEach((path,i) => {
        const color=reachColor(data.angles[i]);
        if (frame<path.length-1) trace(ctx,path,proj,color,undefined,.8,.15);
        trace(ctx,path,proj,color,frame,1.15,.77);
      });
      trace(ctx,trial.latent,proj,palette.bg,frame,4.5);
      trace(ctx,trial.latent,proj,palette.ink,frame,2.4);
      dot(ctx,proj(at(trial.latent,frame)),palette.ink,3.5);
      const hp=fit(extent([trial.measured,trial.decoded]),hand.w,hand.h,13,true);
      for (const [path,color,dashed] of [[trial.measured,palette.ink,false],[trial.decoded,palette.pink,true]]) {
        trace(hand.ctx,path,hp,color,undefined,1,.23,dashed);
        trace(hand.ctx,path,hp,color,frame,2.2,1,dashed);
        dot(hand.ctx,hp(at(path,frame)),color,dashed?2.4:3.3);
      }
    }
    byId("motor-live").hidden=false; byId("motor-still").hidden=true;
    const control=player("motor-player",6500,draw,f=>milliseconds(data.time[0]+f*(data.time[1]-data.time[0])));
    control.set(data.time.length);
    flow.addEventListener("change",()=>control.draw());
    select.addEventListener("change",()=>{ control.stop(); control.draw(); });
    watch(byId("population"),()=>control.draw()); watch(byId("hand"),()=>control.draw());
    if ("IntersectionObserver" in window && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const panel=byId("neural");
      let preview;
      const observer=new IntersectionObserver(entries=>{
        clearTimeout(preview);
        if (entries[0].intersectionRatio >= .7 && !document.hidden) {
          preview=setTimeout(()=>{ cancelPreview(); control.play(); },900);
        }
      },{threshold:[0,.7]});
      function cancelPreview() {
        clearTimeout(preview); observer.disconnect();
        panel.removeEventListener("pointerdown",cancelPreview);
        panel.removeEventListener("focusin",cancelPreview);
        document.removeEventListener("visibilitychange",cancelPreview);
      }
      panel.addEventListener("pointerdown",cancelPreview);
      panel.addEventListener("focusin",cancelPreview);
      document.addEventListener("visibilitychange",cancelPreview);
      observer.observe(panel);
    }
  }

  const systems={
    lorenz:{title:"Lorenz attractor",desc:"Chaotic switching between two lobes · x–z projection",project:p=>[p[0],p[2]]},
    "winner-take-all":{title:"Winner-take-all",desc:"Three competing coordinates under external input · oblique projection",project:p=>[(p[0]-p[1])/Math.sqrt(2),(2*p[2]-p[0]-p[1])/Math.sqrt(6)]},
    duffing:{title:"Duffing oscillator",desc:"A periodically driven nonlinear oscillator · position and velocity",project:p=>p},
    "double-well":{title:"Double well",desc:"Forced motion between two stable wells · x–y projection",project:p=>p}
  };
  async function synthetic() {
    const keys=Object.keys(systems), loaded=await Promise.all(keys.map(load));
    const clips=Object.fromEntries(keys.map((key,i)=>[key,loaded[i]]));
    const select=byId("system");
    let pair, bounds, dt;
    function draw(frame) {
      ["truth","estimate"].forEach((id,i)=>{
        const graph=surface(id); if (!graph) return;
        const {ctx,w,h}=graph, path=pair[i], project=fit(bounds,w,h,10,true), color=i?palette.pink:palette.cyan;
        trace(ctx,path,project,color,undefined,1,.21);
        trace(ctx,path,project,color,frame,1.5);
        dot(ctx,project(at(path,frame)),color,3.8);
      });
    }
    const control=player("system-player",10500,draw,f=>"t = "+(dt*f).toFixed(2));
    function set() {
      const sys=systems[select.value], data=clips[select.value];
      pair=[data.reference.map(sys.project),data.encoded.map(sys.project)]; bounds=extent(pair); dt=data.step;
      byId("system-name").textContent=sys.title; byId("system-caption").textContent=sys.desc;
      control.set(pair[0].length);
    }
    byId("system-live").hidden=false; byId("system-still").hidden=true; byId("system-label").hidden=false;
    select.addEventListener("change",set); set(); watch(byId("truth"),()=>control.draw());
  }

  async function method() {
    const data=await load("method");
    const titles=["Two views of one reach","The first latent coordinate","Integrate to the reference time"];
    const descriptions=[
      "The cyan and pink traces show spike counts across 137 neurons for two repetitions of one reach. Movement onset aligns their clocks.",
      "The same encoder maps each recording to six latent coordinates. One projected coordinate is shown for each trial.",
      "Start the cyan trial at −50 ms and the pink trial at +190 ms. Play the fitted field forward and backward to compare them at +70 ms."
    ];
    let stage=0;
    const curves=values=>values.map(row=>row.map((value,i)=>[data.time[i],value]));
    const counts=curves(data.spikes), encoded=curves(data.encoded);
    function draw(frame) {
      const graph=surface("pair"); if (!graph) return;
      const {ctx,w,h}=graph, paths=stage===0?counts:encoded;
      const [, ,low,high]=extent(stage===2?[...paths,...data.rolls]:paths);
      const project=([t,y])=>[42+(t+250)/680*(w-64),h-40-(y-low)/Math.max(.001,high-low)*(h-79)];
      label(ctx,stage===0?"Spikes per bin":"Projected coordinate",12,18);
      for (const y of [low,(low+high)/2,high]) {
        const yy=project([0,y])[1];
        trace(ctx,[[39,yy],[w-18,yy]],x=>x,palette.rule,undefined,.8,.7);
        label(ctx,stage===0?String(Math.round(y)):y.toFixed(1),34,yy+4,"right");
      }
      const spineX=project([stage===2?70:0,0])[0];
      trace(ctx,[[spineX,26],[spineX,h-30]],x=>x,palette.field,undefined,1,.8,true);
      label(ctx,stage===2?"+70 ms":"Onset",spineX,18,"center");
      label(ctx,"−250 ms",35,h-9); label(ctx,"+430 ms",w-18,h-9,"right");
      paths.forEach((path,i)=>trace(ctx,path,project,i?palette.pink:palette.cyan,undefined,stage===2?1:2,stage===2?.48:1));
      if (stage===2) data.rolls.forEach((path,i)=>{
        const c=i?palette.pink:palette.cyan;
        trace(ctx,path,project,c,frame,3); dot(ctx,project(at(path,frame)),c,4);
      });
    }
    const control=player("method-player",4000,draw,f=>Math.round(100*f/(data.rolls[0].length-1))+"%");
    function set(next) {
      stage=next; control.set(data.rolls[0].length); byId("method-player").hidden=stage!==2;
      byId("step-text").textContent=descriptions[stage]; byId("step-title").textContent=titles[stage];
      for (const b of byId("steps").querySelectorAll("button")) b.setAttribute("aria-pressed",String(Number(b.dataset.step)===stage));
    }
    byId("pair").hidden=false; byId("method-still").hidden=true; byId("steps").hidden=false;
    byId("steps").querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>set(Number(b.dataset.step))));
    set(0); watch(byId("pair"),()=>control.draw());
  }
  // The published theme-matched figures remain readable if data or canvas is unavailable.
  if (!document.createElement("canvas").getContext("2d")) return;
  for (const setup of [motor,synthetic,method]) setup().catch(err=>console.warn(err.message));
})();
