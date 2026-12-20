"""Surface3D — EXPERIMENTAL 3-D surface panel (echarts-gl).

Proof-of-concept for signum's planned 3-D rendering (implied-vol surfaces,
continuous-time / quant-model meshes). Renders an interactive, rotatable WebGL
surface from a grid of (x, y, z) values — e.g. an IV surface (ttm × strike × IV)
— using Apache ECharts + echarts-gl, themed from signum's ``THEMES`` so it
matches the 2-D Chart / StatChart look. Same display pipeline (Jupyter / Dash /
Streamlit / standalone HTML).

    from signum.engine.surface3d import Surface3D
    Surface3D(theme="midnight", title="IV surface").surface(
        ttm, moneyness, iv,
        x_label="TTM (yrs)", y_label="Moneyness", z_label="Implied vol",
    ).show()

PoC NOTE: echarts + echarts-gl are vendored under ``vendor/`` and inlined, so the
output HTML is fully self-contained and works offline (no CDN) — just open it.
If this graduates, fold it into ``StatChart`` as ``StatChart.surface(x, y, z)``
reusing its grid/iframe pipeline.
"""

import base64
import html as _html
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .themes import resolve_theme, DARK_THEMES
from .chart import _LOGO_B64

_VENDOR = Path(__file__).resolve().parent.parent / "vendor"  # src/signum/vendor
_ECHARTS_JS: Optional[str] = None


def _echarts_js() -> str:
    """Inlined echarts + echarts-gl (vendored — offline, self-contained).

    echarts core must load before echarts-gl (the GL series register onto it).
    Cached after first read.
    """
    global _ECHARTS_JS
    if _ECHARTS_JS is None:
        core = (_VENDOR / "echarts.min.js").read_text(encoding="utf-8")
        gl = (_VENDOR / "echarts-gl.min.js").read_text(encoding="utf-8")
        _ECHARTS_JS = f"<script>{core}</script>\n<script>{gl}</script>"
    return _ECHARTS_JS

# Perceptually-ordered colour ramps for the z (height) gradient. Diverging
# 'rdylbu' suits a centred quantity (e.g. spread vs fair); the rest are
# sequential and read well on both dark and light backgrounds.
_COLORSCALES = {
    "viridis": ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"],
    "magma":   ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
    "plasma":  ["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#fca636", "#f0f921"],
    "turbo":   ["#30123b", "#4146f7", "#1ddfa3", "#a4fc3b", "#fb8022", "#7a0403"],
    "rdylbu":  ["#a50026", "#f46d43", "#fee090", "#e0f3f8", "#74add1", "#313695"],
}


def _nice(lo: float, hi: float):
    """Round a range outward to tidy numbers, so the end ticks do not print as
    a second, near-duplicate label next to a rounded one (0.42 vs 0.421237)."""
    import math
    span = hi - lo
    if not span > 0:
        return lo, hi + 1.0
    step = 10 ** (math.floor(math.log10(span)) - 1)
    nd = max(0, 3 - math.floor(math.log10(span)))       # kill float noise (0.7000000000000001)
    return round(math.floor(lo / step) * step, nd), round(math.ceil(hi / step) * step, nd)


class Surface3D:
    """Experimental rotatable 3-D surface (echarts-gl), themed via signum THEMES."""

    def __init__(
        self,
        theme: str = "dark",
        width: Optional[int] = None,
        height: int = 520,
        title: Optional[str] = None,
        colorscale: str = "viridis",
        auto_rotate: bool = False,
        logo: bool = True,
    ):
        self._theme_name = theme.lower()
        self._theme = resolve_theme(theme)
        self._width = width
        self._height = height
        self._title = title
        self._colorscale = colorscale
        self._auto_rotate = bool(auto_rotate)
        self._logo = logo
        self._panels: List[dict] = []
        self._anim: Optional[dict] = None

    # ── Animation ──────────────────────────────────────────────────────────

    def animate(
        self,
        duration: float = 8.0,
        tail: float = 0.0,
        loop: bool = False,
        rotate: bool = False,
        autoplay: bool = True,
        fps: int = 30,
        scrubber: bool = False,
        axis_labels: bool = True,
    ) -> "Surface3D":
        """Draw the surface progressively along x, like a time-lapse.

        The mesh grows from the first x column to the last with the newest
        edge glowing; the most recent ``tail`` fraction of the surface is drawn
        fully opaque while the older part sits back, translucent.  A small
        play / pause / replay control and a scrubber sit bottom-left.  Axis
        ranges are fixed up front, so the box does not jump as data arrives.

        To sweep along the other axis, pass the transposed grid.

        Parameters
        ----------
        duration : seconds for one full sweep.
        tail : fraction of x (0-1) kept bright behind the leading edge; 0 (the
            default) draws one plain surface with just a thin leading-edge line.
        loop : restart after a short hold at the end.
        rotate : slowly orbit the camera while playing (drag to take over).
        autoplay : start on load; otherwise show the finished surface and wait.
        fps : cap on redraws per second (re-meshing is the expensive part).
        axis_labels : keep the axis names and tick numbers on screen while
            playing (default).  WebGL re-lays them out on every re-mesh, so they
            can jitter slightly; ``False`` hides them during playback (a static
            caption names the axes) and brings them back on pause / finish.
        scrubber : also show the full-length progress slider next to the play
            button (hidden by default - just the button remains).
        """
        self._anim = {
            "duration": max(0.5, float(duration)),
            "tail": min(1.0, max(0.0, float(tail))),
            "loop": bool(loop),
            "rotate": bool(rotate),
            "autoplay": bool(autoplay),
            "fps": max(5, min(60, int(fps))),
            "scrubber": bool(scrubber),
            "axis_labels": bool(axis_labels),
        }
        return self

    # ── Panel ──────────────────────────────────────────────────────────────

    def surface(
        self,
        x=None,
        y=None,
        z=None,
        name: Optional[str] = None,
        x_label: Optional[str] = None,
        y_label: Optional[str] = None,
        z_label: Optional[str] = None,
        colorscale=None,
        color: Optional[str] = None,
        opacity: Optional[float] = None,
        wireframe: bool = True,
        shading: str = "color",
    ) -> "Surface3D":
        """Define the surface.

        Parameters
        ----------
        x : 1-D array, length ``nx``   (e.g. time-to-maturity grid)
        y : 1-D array, length ``ny``   (e.g. strike / moneyness grid)
        z : 2-D array ``(ny, nx)`` OR a ``DataFrame`` (index → y, columns → x)
            The surface heights (e.g. implied vol). ``NaN`` cells punch holes.
        colorscale : str or list, optional
            One of viridis / magma / plasma / turbo / rdylbu, or an explicit
            list of CSS colours. Defaults to the instance colorscale.
        color : str, optional
            Flat CSS colour for this surface. Call ``.surface(...)`` more than
            once to **overlay** multiple surfaces on one chart; give each a
            distinct ``color`` and an ``opacity`` so they read apart.
        opacity : float, optional
            Surface opacity in [0, 1] (defaults to 0.7 in overlay mode).
        wireframe : bool
            Overlay a faint mesh grid on the surface.
        shading : {"color", "lambert", "realistic"}
            echarts-gl shading model.
        """
        if isinstance(z, pd.DataFrame):
            if x is None:
                x = list(z.columns)
            if y is None:
                y = list(z.index)
            zmat = np.asarray(z.values, dtype=float)
        else:
            zmat = np.asarray(z, dtype=float)

        xa = np.asarray(x, dtype=float).ravel()
        ya = np.asarray(y, dtype=float).ravel()
        if zmat.ndim != 2:
            raise ValueError("z must be 2-D (ny, nx) or a pandas DataFrame")
        # Normalise to (ny, nx): if z was given transposed as (nx, ny), flip it.
        if zmat.shape == (len(xa), len(ya)) and len(xa) != len(ya):
            zmat = zmat.T
        ny, nx = zmat.shape
        if (ny, nx) != (len(ya), len(xa)):
            raise ValueError(
                f"z shape {zmat.shape} doesn't match (len(y), len(x)) = "
                f"({len(ya)}, {len(xa)})"
            )

        # echarts-gl non-parametric surface wants a flat [x, y, z] grid, emitted
        # x-outer / y-inner to match echarts-gl's own surface-data example.
        data: List[list] = []
        for i in range(nx):
            for j in range(ny):
                v = zmat[j, i]
                data.append([
                    round(float(xa[i]), 6),
                    round(float(ya[j]), 6),
                    None if v != v else round(float(v), 6),
                ])

        finite = zmat[np.isfinite(zmat)]
        zmin = float(finite.min()) if finite.size else 0.0
        zmax = float(finite.max()) if finite.size else 1.0

        cs = colorscale if colorscale is not None else self._colorscale
        colors = cs if isinstance(cs, (list, tuple)) else _COLORSCALES.get(cs, _COLORSCALES["viridis"])

        self._panels.append({
            "name": name or f"Surface {len(self._panels) + 1}",
            "data": data,
            "data_shape": [nx, ny],           # explicit grid dims -> no auto-detect striping
            "xr": [float(np.nanmin(xa)), float(np.nanmax(xa))],
            "yr": [float(np.nanmin(ya)), float(np.nanmax(ya))],
            "nx": nx,
            "ny": ny,
            "zmin": round(zmin, 6),
            "zmax": round(zmax, 6),
            "x_label": x_label,
            "y_label": y_label,
            "z_label": z_label,
            "colors": list(colors),
            "color": color,                    # flat colour (overlay mode)
            "opacity": opacity,
            "wireframe": bool(wireframe),
            "shading": shading,
        })
        return self

    # ── Theme helpers (subset of StatChart's) ──────────────────────────────

    def _is_dark(self) -> bool:
        bg = (self._theme.get("chart", {}).get("layout", {})
              .get("background", {}).get("color", "#1e1e1e"))
        if bg.startswith("#") and len(bg) >= 7:
            r, g, b = (int(bg[i:i + 2], 16) for i in (1, 3, 5))
            return (r * 0.299 + g * 0.587 + b * 0.114) < 140
        return self._theme_name in DARK_THEMES

    @staticmethod
    def _rgba(color: Optional[str], alpha: float) -> Optional[str]:
        if not color:
            return None
        if color.startswith("#"):
            h = color.lstrip("#")
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
            return f"rgba({r},{g},{b},{alpha})"
        return color

    # ── Build ──────────────────────────────────────────────────────────────

    def _build_html(self) -> str:
        if not self._panels:
            return "<html><body>No surface defined — call .surface(x, y, z)</body></html>"
        panels = self._panels
        p0 = panels[0]
        _layout = self._theme.get("chart", {}).get("layout", {})
        bg = _layout.get("background", {}).get("color", "#1e1e1e")
        text = _layout.get("textColor", "#d1d4dc")
        font = _layout.get("fontFamily", "sans-serif")
        grid_c = (self._theme.get("chart", {}).get("grid", {})
                  .get("horzLines", {}).get("color") or self._rgba(text, 0.12))
        axis_c = self._rgba(text, 0.55) or text

        anim = self._anim

        def axis3d(default_name, label, rng=None):
            ax = {
                "type": "value",
                "name": label or default_name,
                "nameTextStyle": {"color": text, "fontFamily": font},
                "axisLine": {"lineStyle": {"color": axis_c}},
                "axisLabel": {"color": axis_c, "fontFamily": font},
                "splitLine": {"lineStyle": {"color": grid_c}},
            }
            if rng is not None:                      # fixed box while animating
                ax["min"], ax["max"] = _nice(*rng)
                if anim["autoplay"] and not anim["axis_labels"]:
                    ax["axisLabel"] = dict(ax["axisLabel"], show=False)
                    ax["name"] = ""
            return ax

        # Overlay mode when >1 surface, or any surface asked for a flat colour:
        # colour each surface by a flat itemStyle (so they read apart) and drop the
        # z-gradient visualMap. A single gradient surface keeps the visualMap.
        overlay = len(panels) > 1 or any(pp.get("color") for pp in panels)
        series = []
        for pp in panels:
            s = {
                "type": "surface",
                "name": pp["name"],
                "dataShape": pp["data_shape"],       # explicit grid -> no striping
                "wireframe": {"show": pp["wireframe"]},
                "shading": pp["shading"],
                "data": pp["data"],
            }
            if overlay:
                col = pp.get("color") or pp["colors"][len(pp["colors"]) // 2]
                op = pp.get("opacity")
                s["itemStyle"] = {"color": col, "opacity": op if op is not None else 0.7}
            elif pp.get("opacity") is not None:
                s["itemStyle"] = {"opacity": pp["opacity"]}
            series.append(s)

        opt = {
            "backgroundColor": "rgba(0,0,0,0)" if anim else bg,
            "tooltip": {"formatter": "__TTFMT__"},
            "xAxis3D": axis3d("x", p0["x_label"],
                              [min(q["xr"][0] for q in panels), max(q["xr"][1] for q in panels)] if anim else None),
            "yAxis3D": axis3d("y", p0["y_label"],
                              [min(q["yr"][0] for q in panels), max(q["yr"][1] for q in panels)] if anim else None),
            "zAxis3D": axis3d("z", p0["z_label"],
                              [min(q["zmin"] for q in panels), max(q["zmax"] for q in panels)] if anim else None),
            "grid3D": {
                "axisLine": {"lineStyle": {"color": axis_c}},
                "splitLine": {"lineStyle": {"color": grid_c}},
                "temporalSuperSampling": {"enable": False} if anim else {"enable": "auto"},
                "viewControl": ({"autoRotate": self._auto_rotate, "alpha": 22, "beta": 40, "distance": 215} if anim else {"autoRotate": self._auto_rotate}),
            },
            "series": series,
        }
        if overlay:
            opt["legend"] = {
                "data": [pp["name"] for pp in panels],
                "textStyle": {"color": text, "fontFamily": font}, "top": 8, "left": 8,
            }
        else:
            opt["visualMap"] = {
                "show": True, "dimension": 2, "precision": 3,
                "min": p0["zmin"], "max": p0["zmax"],
                "inRange": {"color": p0["colors"]},
                "textStyle": {"color": text, "fontFamily": font},
                "right": 12, "top": "center", "calculable": True,
            }
        anim_js = ""
        controls_html = ""
        if anim:
            tmpl, meta = [], []
            for pp, base in zip(panels, series):
                b = {k: v for k, v in base.items() if k != "data"}
                final_op = (b.get("itemStyle") or {}).get("opacity", 1.0)
                tmpl.append(b)
                meta.append({"nx": pp["nx"], "ny": pp["ny"], "data": pp["data"],
                             "op": final_op, "name": pp["name"]})
            opt["series"] = []
            opt["animation"] = False       # tweening every re-mesh is what made the axes shiver
            ink = self._rgba(text, 0.95) or text
            anim_cfg = dict(anim, tmpl=tmpl, panels=meta, ink=ink, bg=bg,
                            names=[p0["x_label"] or "x", p0["y_label"] or "y", p0["z_label"] or "z"])
            anim_js = "var ANIM=" + json.dumps(anim_cfg, separators=(",", ":")) + ";"
            btn = (f"background:none;color:{ink};border:none;width:18px;height:18px;cursor:pointer;"
                   f"font:9px sans-serif;line-height:18px;padding:0;opacity:0.4;transition:opacity .15s")
            nm = anim_cfg["names"]
            cap_html = (f'<div id="cap" style="position:absolute;top:34px;left:16px;z-index:5;color:{self._rgba(text, 0.5)};'
                        f'font:11px {font};pointer-events:none;display:none">'
                        f'x: {_html.escape(nm[0])} &nbsp;·&nbsp; y: {_html.escape(nm[1])} &nbsp;·&nbsp; z: {_html.escape(nm[2])}</div>')
            controls_html = cap_html + (
                f'<div id="ctl" style="position:absolute;left:12px;bottom:4px;z-index:7;display:flex;'
                f'align-items:center;gap:8px;width:min(340px,60%);height:18px">'
                f'<button id="pp" style="{btn}" title="Play / pause" '
                f'onmouseover="this.style.opacity=0.9" onmouseout="this.style.opacity=0.4">&#10074;&#10074;</button>'
                + (f'<input id="sc" type="range" min="0" max="1000" value="0" style="flex:1;accent-color:{ink}">'
                   if anim["scrubber"] else '')
                + '</div>')
        opt_json = json.dumps(opt, separators=(",", ":"))
        # Labelled hover formatter — echarts formatter is a JS function, so it
        # can't live in the JSON; splice it in by token.
        xl, yl, zl = (p0["x_label"] or "x", p0["y_label"] or "y", p0["z_label"] or "z")
        fmt_js = ("function(pp){var v=pp.value;if(!v)return '';return "
                  + json.dumps(xl) + "+': '+(+v[0]).toFixed(3)+'<br>'+"
                  + json.dumps(yl) + "+': '+(+v[1]).toFixed(3)+'<br>'+"
                  + json.dumps(zl) + "+': '+(+v[2]).toFixed(4);}")
        opt_json = opt_json.replace('"__TTFMT__"', fmt_js)

        title = self._title or p0["name"]
        title_html = ""
        if title:
            tc = self._rgba(text, 0.95) or text
            title_html = (
                f'<div style="position:absolute;top:10px;left:16px;z-index:5;'
                f'color:{tc};font:600 15px {font};letter-spacing:.2px">'
                f'{_html.escape(title)}</div>'
            )

        logo_html = ""
        if self._logo:
            _inv = "" if self._is_dark() else "filter:invert(1);"
            logo_html = (
                f'<img src="data:image/svg+xml;base64,{_LOGO_B64}" width="18" height="18" '
                f'alt="Signum" style="position:fixed;right:12px;bottom:8px;opacity:0.4;'
                f'pointer-events:none;z-index:6;{_inv}">'
            )

        return f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
{_echarts_js()}
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:100%;height:100%;overflow:hidden;background:{bg};font-family:{font};border-radius:12px}}
#c,#c0{{position:absolute;left:0;top:0;width:100%;height:100%}}
#c0{{pointer-events:none}}
</style></head><body>{title_html}{logo_html}{controls_html}<div id="c0"></div><div id="c"></div>
<script>
(function(){{
  var el=document.getElementById('c');
  if(!window.echarts||!echarts.init){{
    el.innerHTML='<p style="color:{text};padding:24px;font:13px sans-serif">echarts failed to initialise.</p>';
    return;
  }}
  var chart=echarts.init(el,null,{{renderer:'canvas'}});
  var OPT={opt_json};
  var chart0=null;
  {anim_js}
  if(typeof ANIM==='undefined'){{ chart.setOption(OPT); }}
  else {{
    var glow=ANIM.ink, FW=ANIM.panels.length;
    function seriesFor(p){{
      var out=[], done=p>=1;
      ANIM.panels.forEach(function(pn,idx){{
        var nx=pn.nx, ny=pn.ny, d=pn.data;
        // Constant topology: every frame is the full nx*ny grid, unrevealed cells are
        // holes (z=null).  Re-meshing a different-sized grid each frame is what made
        // the scene re-lay itself out (and the tick labels jump); same-shape updates
        // only move heights.
        var pos=Math.max(1,p*(nx-1)), k=Math.min(nx-1,Math.floor(pos)), f=pos-k;
        var part=(k<nx-1&&f>0), L=part?k+1:k;
        function cell(c,j){{
          var q=d[c*ny+j];
          if(c<=k) return q;
          if(c===k+1&&part){{ var a=d[k*ny+j]; return [q[0],q[1],(a[2]==null||q[2]==null)?null:a[2]+(q[2]-a[2])*f]; }}
          return [q[0],q[1],null];
        }}
        var hasTail=ANIM.tail>0, tc=Math.max(2,Math.round(ANIM.tail*nx)), st=hasTail?Math.max(0,L+1-tc):L;
        var full=[], tarr=[], barr=[], front=[];
        for(var c=0;c<nx;c++)for(var j=0;j<ny;j++){{
          var q=cell(c,j), hole=[q[0],q[1],null];
          full.push(q);
          barr.push(done||c<=st?q:hole);
          if(hasTail) tarr.push(!done&&c>=st&&c<=L?q:hole);
          if(c===L&&q[2]!=null) front.push(q);
        }}
        var t=ANIM.tmpl[idx];
        var baseOp=(done||!hasTail)?pn.op:pn.op*0.6;
        var is=(t.itemStyle||{{}});
        var b=JSON.parse(JSON.stringify(t)); b.id='b'+idx; b.data=barr; b.dataShape=[nx,ny];
        b.itemStyle=Object.assign({{}},is,{{opacity:baseOp}});
        var tl=JSON.parse(JSON.stringify(t)); tl.id='t'+idx; tl.name=pn.name+' (recent)';
        tl.data=tarr; tl.dataShape=[nx,ny]; tl.silent=true;
        tl.itemStyle=Object.assign({{}},is,{{opacity:Math.max(pn.op,0.95)}});
        out.push(b); if(hasTail) out.push(tl);
        out.push({{type:'line3D',id:'f'+idx,name:'front'+idx,silent:true,data:done?[]:front,
                  lineStyle:{{width:2,color:glow,opacity:done?0:0.6}}}});
      }});
      return out;
    }}
    var p=ANIM.autoplay?0:1, playing=ANIM.autoplay, last=0, hold=0;
    var btn=document.getElementById('pp'), sc=document.getElementById('sc'), cap=document.getElementById('cap');
    OPT.series=seriesFor(p);
    chart.setOption(OPT);
    // Tick labels are re-laid out by WebGL on every re-mesh and visibly jitter.  So
    // while playing the axes live in a second, static chart underneath (same
    // camera, same fixed ranges, never updated) and the animated chart on top
    // draws the surface only.  Pause / finish swaps back to the real axes so the
    // chart is fully interactive again.
    function layer(on){{
      if(!chart0){{
        var A=JSON.parse(JSON.stringify(OPT)); A.series=[]; A.backgroundColor=ANIM.bg;
        delete A.visualMap; delete A.legend; delete A.tooltip;
        A.grid3D.viewControl=Object.assign({{}},A.grid3D.viewControl,{{rotateSensitivity:0,zoomSensitivity:0,panSensitivity:0}});
        chart0=echarts.init(document.getElementById('c0'),null,{{renderer:'canvas'}});
        chart0.setOption(A);
        window.addEventListener('resize',function(){{chart0.resize();}});
      }}
      document.getElementById('c0').style.display=on?'block':'none';
      var sens=on?0:1;
      chart.setOption({{grid3D:{{show:!on,viewControl:{{rotateSensitivity:sens,zoomSensitivity:sens,panSensitivity:sens}}}}}});
    }}
    function spin(on){{
      var sh=!(on&&!ANIM.axis_labels), N=ANIM.names;
      if(ANIM.axis_labels) layer(on);
      chart.setOption({{xAxis3D:{{name:sh?N[0]:'',axisLabel:{{show:sh}}}},yAxis3D:{{name:sh?N[1]:'',axisLabel:{{show:sh}}}},zAxis3D:{{name:sh?N[2]:'',axisLabel:{{show:sh}}}}}});
      if(cap) cap.style.display=sh?'none':'block';
      chart.setOption({{grid3D:{{temporalSuperSampling:{{enable:!on}},viewControl:{{autoRotate:!!(on&&ANIM.rotate),autoRotateSpeed:4}}}}}}); }}
    function draw(){{ chart.setOption({{series:seriesFor(p)}}); if(sc) sc.value=Math.round(p*1000); }}
    function setPlaying(v){{ playing=v; btn.innerHTML=v?'&#10074;&#10074;':(p>=1?'&#8635;':'&#9654;'); spin(v); last=0; }}
    btn.onclick=function(){{ if(!playing&&p>=1) p=0; setPlaying(!playing); draw(); }};
    if(sc) sc.oninput=function(){{ p=sc.value/1000; setPlaying(false); draw(); }};
    var minDt=1000/ANIM.fps;
    function tick(ts){{
      if(playing){{
        if(!last) last=ts;
        var dt=ts-last;
        if(hold>0){{ hold-=dt; last=ts; if(hold<=0){{ p=0; draw(); }} }}
        else if(dt>=minDt){{
          last=ts; p=Math.min(1,p+dt/1000/ANIM.duration); draw();
          if(p>=1){{ if(ANIM.loop) hold=1400; else setPlaying(false); }}
        }}
      }}
      requestAnimationFrame(tick);
    }}
    setPlaying(playing);
    requestAnimationFrame(tick);
  }}
  window.addEventListener('resize',function(){{chart.resize();}});
}})();
</script></body></html>"""

    # ── Display (mirrors Chart / StatChart) ────────────────────────────────

    def _repr_html_(self) -> str:
        # Inline `srcdoc` iframe. Renders in VSCode, JupyterLab and classic notebook.
        # The previous `src=blob:` approach is blocked by VSCode's notebook-output CSP
        # (frame-src forbids blob:), so the chart showed up blank there. echarts-gl is
        # vendored/inlined in the doc, so srcdoc is fully self-contained (no CDN).
        h = self._height + (40 if self._title else 10)
        srcdoc = _html.escape(self._build_html(), quote=True)
        return (
            f'<iframe srcdoc="{srcdoc}" '
            f'style="width:100%;height:{h}px;border:none;border-radius:12px;overflow:hidden;">'
            f'</iframe>'
        )

    def show(self):
        """Display in a Jupyter notebook."""
        try:
            from IPython.display import display, HTML
            display(HTML(self._repr_html_()))
        except ImportError:
            print("IPython not available. Use .save() or .render() instead.")

    def render(self) -> str:
        """Return the chart as a standalone HTML string."""
        return self._build_html()

    def save(self, path: str):
        """Save the chart as a standalone HTML file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self._build_html())
