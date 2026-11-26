// Each trajectory is stored in sample order. Frame interpolation is for display.
(() => {
  const byId = id => document.getElementById(id);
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
    }
    function play() {
      if (anim) return;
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
    const names = ["ink","sub","pink","field","bg"];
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
  function reachColor(angle) {
    const dark=document.documentElement.dataset.theme==="dark";
    return "hsl("+((142+angle)%360)+" "+(dark?"81% 69%":"78% 36%")+")";
  }
  function drawReachWheel(angle) {
    const graph = surface("reach-wheel");
    if (!graph) return;
    const {ctx, w, h} = graph;
    ctx.save();
    ctx.scale(w / 120, h / 80);
    const cx = 60, cy = 39, radius = 20;
    const radians = degrees => -degrees * Math.PI / 180;
    ctx.lineWidth = 5;
    ctx.lineCap = "butt";
    for (let degree = 0; degree < 360; degree += 2) {
      ctx.beginPath();
      ctx.strokeStyle = reachColor(degree);
      ctx.arc(cx, cy, radius, radians(degree), radians(degree + 3), true);
      ctx.stroke();
    }
    const selected = radians(angle);
    ctx.beginPath();
    ctx.arc(cx + radius * Math.cos(selected), cy + radius * Math.sin(selected), 4, 0, 2 * Math.PI);
    ctx.fillStyle = reachColor(angle);
    ctx.fill();
    ctx.strokeStyle = palette.ink;
    ctx.lineWidth = 1.7;
    ctx.stroke();
    ctx.fillStyle = palette.sub;
    ctx.font = '13px "Poster Sans",sans-serif';
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.fillText("90°", cx, 8);
    ctx.fillText("270°", cx, 71);
    ctx.textAlign = "left";
    ctx.fillText("0°", 88, cy);
    ctx.textAlign = "right";
    ctx.fillText("180°", 32, cy);
    ctx.restore();
    graph.ctx.canvas.setAttribute("aria-label",
      "Reach directions increase counterclockwise from 0 degrees at the right. The selected reach is " + Math.round(angle) + " degrees.");
  }
  const milliseconds = v => (v>0?"+":"")+Math.round(v)+" ms";

  async function motor() {
    const response = await fetch("assets/motion/motor.json");
    if (!response.ok) throw new Error("Could not load the reach recording");
    const data = await response.json();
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
    const updateWheel = () => drawReachWheel(data.trials[Number(select.value)].angle);
    updateWheel();
    select.addEventListener("change",()=>{ control.stop(); control.draw(); updateWheel(); });
    watch(byId("reach-wheel"), updateWheel);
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

  // Keep the themed poster image in place if the recording cannot be loaded.
  if (document.createElement("canvas").getContext("2d")) motor().catch(err=>console.warn(err.message));
})();
