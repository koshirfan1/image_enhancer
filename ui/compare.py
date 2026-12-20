"""Before/After slider with scroll-zoom and drag-pan (self-contained HTML)."""
import base64
import html as html_lib
import io

import numpy as np
import streamlit as st
from PIL import Image

import config

_VIEW_HEIGHT = 700

_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font-family:system-ui,sans-serif}
#v{position:relative;width:100%;overflow:hidden;background:#1b1b1b;border-radius:10px;touch-action:none;user-select:none;cursor:grab}
#v.drag{cursor:grabbing}
#st{position:absolute;left:0;top:0;transform-origin:0 0;will-change:transform}
#st img{position:absolute;left:0;top:0;display:block;pointer-events:none;-webkit-user-drag:none}
#h{position:absolute;top:0;bottom:0;width:0;border-left:2px solid #fff;box-shadow:0 0 6px rgba(0,0,0,.6);z-index:5}
#k{position:absolute;top:50%;left:-18px;width:36px;height:36px;margin-top:-18px;border-radius:50%;background:#fff;
   box-shadow:0 1px 6px rgba(0,0,0,.5);cursor:ew-resize;display:flex;align-items:center;justify-content:center;font-size:15px;color:#333}
.lb{position:absolute;top:10px;padding:3px 9px;border-radius:6px;background:rgba(0,0,0,.55);color:#fff;font-size:12px;z-index:6;pointer-events:none}
#tb{position:absolute;right:10px;bottom:10px;z-index:7;display:flex;gap:6px;align-items:center}
#tb button{border:0;border-radius:6px;padding:5px 10px;background:rgba(255,255,255,.9);cursor:pointer;font-size:13px}
#zl{color:#fff;font-size:12px;background:rgba(0,0,0,.55);padding:3px 8px;border-radius:6px}
#hint{position:absolute;left:10px;bottom:10px;z-index:6;color:#ddd;font-size:11px;background:rgba(0,0,0,.45);padding:3px 8px;border-radius:6px;pointer-events:none}
</style></head><body>
<div id="v">
  <div id="st"><img id="a" src="__AFTER__"><img id="b" src="__BEFORE__"></div>
  <div id="h"><div id="k">&#8660;</div></div>
  <div class="lb" style="left:10px">__LL__</div><div class="lb" style="right:10px">__RL__</div>
  <div id="hint">Scroll = zoom &middot; drag = pan &middot; double-click = reset</div>
  <div id="tb"><span id="zl"></span><button id="zo">&minus;</button><button id="zi">+</button><button id="zr">Fit</button></div>
</div>
<script>
(function(){
const IW=__IW__, IH=__IH__, MAXH=__H__;
const v=document.getElementById('v'), st=document.getElementById('st'), a=document.getElementById('a'),
      b=document.getElementById('b'), h=document.getElementById('h'), k=document.getElementById('k'),
      zl=document.getElementById('zl');
let W=0,Hc=0,fit=1,dw=0,dh=0,s=1,tx=0,ty=0,sx=null,mode=null,lx=0,ly=0;

function clampPan(){
  const iw=dw*s, ih=dh*s;
  tx = iw<=W ? (W-iw)/2 : Math.min(0, Math.max(W-iw, tx));
  ty = ih<=Hc ? (Hc-ih)/2 : Math.min(0, Math.max(Hc-ih, ty));
}
function apply(){
  clampPan();
  st.style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')';
  const lxp=(sx-tx)/s, right=Math.min(dw, Math.max(0, dw-lxp));
  b.style.clipPath='inset(0 '+right+'px 0 0)';
  h.style.left=sx+'px';
  zl.textContent=Math.round(s*fit*100)+'%';
}
function layout(){
  W=v.clientWidth; Hc=Math.round(Math.min(MAXH, W*IH/IW)); v.style.height=Hc+'px';
  fit=Math.min(W/IW, Hc/IH); dw=IW*fit; dh=IH*fit;
  a.style.width=b.style.width=dw+'px'; a.style.height=b.style.height=dh+'px';
  if(sx===null) sx=W/2;
  s=1; apply();
}
function zoomAt(mx,my,f){
  const ns=Math.min(32, Math.max(1, s*f)), r=ns/s;
  tx=mx-(mx-tx)*r; ty=my-(my-ty)*r; s=ns; apply();
}
v.addEventListener('wheel',function(e){
  e.preventDefault();
  const r=v.getBoundingClientRect();
  zoomAt(e.clientX-r.left, e.clientY-r.top, e.deltaY<0?1.2:1/1.2);
},{passive:false});
v.addEventListener('pointerdown',function(e){
  v.setPointerCapture(e.pointerId);
  const x=e.clientX-v.getBoundingClientRect().left;
  if(k.contains(e.target) || Math.abs(x-sx)<14){mode='s';} else {mode='p'; v.classList.add('drag');}
  lx=e.clientX; ly=e.clientY;
});
v.addEventListener('pointermove',function(e){
  if(!mode) return;
  if(mode==='s'){ sx=Math.min(W, Math.max(0, e.clientX-v.getBoundingClientRect().left)); }
  else { tx+=e.clientX-lx; ty+=e.clientY-ly; }
  lx=e.clientX; ly=e.clientY; apply();
});
function end(){mode=null; v.classList.remove('drag');}
v.addEventListener('pointerup',end); v.addEventListener('pointercancel',end);
v.addEventListener('dblclick',function(e){
  if(k.contains(e.target)) return;
  if(s>1){s=1; apply();}
  else { const r=v.getBoundingClientRect(); zoomAt(e.clientX-r.left, e.clientY-r.top, 3); }
});
document.getElementById('zi').onclick=function(){zoomAt(W/2,Hc/2,1.5);};
document.getElementById('zo').onclick=function(){zoomAt(W/2,Hc/2,1/1.5);};
document.getElementById('zr').onclick=function(){s=1; apply();};
window.addEventListener('resize',layout);
layout();
})();
</script></body></html>"""


def _checker(h, w, tile=16):
    yy, xx = np.mgrid[0:h, 0:w]
    c = ((yy // tile + xx // tile) % 2)
    return np.where(c[..., None] == 0, 205, 245).astype(np.uint8).repeat(3, axis=2)


def _flatten(img: Image.Image) -> Image.Image:
    """RGBA -> RGB over a checkerboard so transparency is visible."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    bg = Image.fromarray(_checker(img.height, img.width))
    bg.paste(img, mask=img.getchannel("A"))
    return bg


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_html(before: Image.Image, after: Image.Image, left="Before", right="After") -> str:
    after_rgb = _flatten(after)
    before_rgb = _flatten(before).resize(after_rgb.size, Image.BICUBIC)
    longest = max(after_rgb.size)
    if longest > config.COMPARE_MAX_SIDE:
        f = config.COMPARE_MAX_SIDE / longest
        size = (int(after_rgb.width * f), int(after_rgb.height * f))
        after_rgb = after_rgb.resize(size, Image.LANCZOS)
        before_rgb = before_rgb.resize(size, Image.LANCZOS)
    return (_TEMPLATE
            .replace("__LL__", html_lib.escape(left))
            .replace("__RL__", html_lib.escape(right))
            .replace("__AFTER__", _data_uri(after_rgb))
            .replace("__BEFORE__", _data_uri(before_rgb))
            .replace("__IW__", str(after_rgb.width))
            .replace("__IH__", str(after_rgb.height))
            .replace("__H__", str(_VIEW_HEIGHT)))


def render_compare(before: Image.Image, after: Image.Image, left="Before", right="After"):
    html = build_html(before, after, left, right)
    height = _VIEW_HEIGHT + 6
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height)
