"""Standalone local copy of the slide deck: one HTML file, images embedded, arrow keys to page.

    python scripts/slides_local.py <deck root with project/> outputs/slides results/slides/deck.html
"""
import base64
import json
import re
import sys
from pathlib import Path

deck_root, fig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
gen = (Path(__file__).parent / "slides_deck.py").read_text()
blob_to_name = {v: k for k, v in re.findall(r'"(\w+)": "([0-9a-f]{32})"', gen)}
files = {"headline": "fig_headline", "tvis": "fig_templates_visible", "treco": "fig_templates_reco", "morph": "fig_morphing",
         "fits": "fig_example_fits", "scans": "fig_scans", "est": "fig_estimates", "resp": "fig_response",
         "cov": "fig_coverage", "mass": "fig_mass_distributions", "floor": "fig_floor", "noise": "fig_noise", "score": "fig_score"}
deck = json.loads((deck_root / "project/deck.json").read_text())
sections = []
for sid in deck["order"]:
    s = (deck_root / f"project/slides/{sid}.html").read_text()
    for blob, key in blob_to_name.items():
        data = base64.b64encode((fig_dir / f"{files[key]}.png").read_bytes()).decode()
        s = s.replace(f"/_blob/{blob}", f"data:image/png;base64,{data}")
    s = re.sub(r"<aside>(.*?)</aside>", r'<aside style="display:none">\1</aside>', s, flags=re.S)
    sections.append(s.replace("<section ", '<section class="slide" ', 1))
fonts = "&".join(f["href"].split("?", 1)[1].replace("&display=swap", "") for f in deck["faces"].values())
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{deck['title']}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?{fonts}&display=swap">
<style>
html,body{{margin:0;height:100%;background:#2b2b29;overflow:hidden}}
#stage{{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:center}}
.slide{{position:absolute;inset:0;width:1920px;height:1080px;box-sizing:border-box;display:none}}
.slide.on{{display:flex}} .slide *{{margin:0;box-sizing:border-box}}
table{{border-collapse:collapse}} td,th{{padding:0.35em 0.6em;border-bottom:1px solid #e3e1d9;vertical-align:top}}
#n{{position:fixed;right:16px;bottom:10px;color:#bbb;font:14px sans-serif}}
</style></head><body><div id="stage">{''.join(sections)}</div><div id="n"></div>
<script>
const s=[...document.querySelectorAll('.slide')];let i=Math.max(0,(parseInt(location.hash.slice(7))||1)-1);
function fit(){{const k=Math.min(innerWidth/1920,innerHeight/1080);document.getElementById('stage').style.transform=`translate(-50%,-50%) scale(${{k}})`}}
function go(j){{i=Math.max(0,Math.min(s.length-1,j));s.forEach((e,k)=>e.classList.toggle('on',k===i));document.getElementById('n').textContent=(i+1)+' / '+s.length;history.replaceState(null,'','#slide-'+(i+1))}}
addEventListener('keydown',e=>{{if(['ArrowRight','PageDown',' '].includes(e.key))go(i+1);if(['ArrowLeft','PageUp'].includes(e.key))go(i-1)}});
addEventListener('click',e=>go(e.clientX>innerWidth/2?i+1:i-1));addEventListener('resize',fit);fit();go(i);
</script></body></html>"""
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(page)
print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(sections), "slides")
