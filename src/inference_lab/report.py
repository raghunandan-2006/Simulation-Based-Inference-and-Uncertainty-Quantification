"""Render standalone local result explorer from completed benchmark artifacts."""
import argparse,base64,json
from pathlib import Path
import pandas as pd
TITLE='Scientific Inference Lab'
TABLES={'Prediction summary': 'prediction_summary.csv', 'Posterior summary': 'posterior_summary.csv', 'Run-level prediction metrics': 'prediction_metrics.csv'}
FIGURES=[('Distribution-shift stress tests', 'stress_test.png'), ('Nominal posterior CDF-rank diagnostics', 'nominal_sbc.png')]

def render(results,destination):
    results=Path(results);destination=Path(destination)
    data={}
    for label,filename in TABLES.items():
        df=pd.read_csv(results/filename)
        data[label]=json.loads(df.to_json(orient="records"))
    figures=[]
    for caption,filename in FIGURES:
        raw=(results/filename).read_bytes()
        figures.append(f'<figure><img alt="{caption}" src="data:image/png;base64,{base64.b64encode(raw).decode()}"><figcaption>{caption}</figcaption></figure>')
    manifest=json.loads((results/"manifest.json").read_text())
    payload=json.dumps(data,ensure_ascii=False).replace("<","\\u003c")
    html=HTML.replace("__PAGE_TITLE__",TITLE).replace("__DATA__",payload).replace("__MANIFEST__",str(manifest.get("device","CPU"))+" • Python "+manifest.get("python","")).replace("__FIGURE_HTML__","".join(figures))
    destination.write_text(html,encoding="utf8")
def main():
    a=argparse.ArgumentParser();a.add_argument("--results",required=True);a.add_argument("--out",required=True);v=a.parse_args();render(v.results,v.out)
HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__PAGE_TITLE__</title>
<style>
:root{font-family:system-ui,sans-serif;color:#142e3d;background:#eef3f5}*{box-sizing:border-box}body{margin:0}main{max-width:1440px;margin:auto;padding:32px 24px}header{padding:32px;background:#133546;color:#fff;border-radius:16px;margin-bottom:20px}h1{font-size:clamp(25px,4.5vw,42px);margin:0 0 10px;letter-spacing:-.03em}header p{margin:0;color:#bdd7de}section{background:white;border:1px solid #d6e2e6;border-radius:13px;padding:22px;margin:16px 0}h2{margin:0 0 14px;font-size:20px}.filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}label{display:grid;gap:5px;color:#455b65;font-size:13px;font-weight:600}select{padding:10px;border:1px solid #b7c9cf;border-radius:6px;background:#fff;color:#142e3d;font:inherit}.scroll{overflow:auto;max-height:530px;border:1px solid #d6e2e6;border-radius:8px;margin-top:16px}table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;white-space:nowrap;border-bottom:1px solid #e0e8eb;font-size:13px}th{background:#e5edf0;position:sticky;top:0;color:#183f51}tr:nth-child(even){background:#f8fafb}.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,490px),1fr));gap:16px}figure{margin:0}img{max-width:100%;border:1px solid #e0e8eb;border-radius:8px}figcaption{font-size:13px;margin-top:10px;color:#455b65}.caption{font-size:13px;color:#526873;margin:10px 0 0}.count{font-size:13px;color:#455b65;margin-top:12px}
</style></head><body><main><header><h1>__PAGE_TITLE__</h1><p>Recorded benchmark results · __MANIFEST__</p></header>
<section><h2>Experiment explorer</h2><div class="filters"><label>Result table<select id="dataset"></select></label><label>Scenario<select id="scenario"></select></label><label>Parameter<select id="parameter"></select></label><label>Sort by<select id="metric"></select></label><label>Order<select id="order"><option value="asc">Low to high</option><option value="desc">High to low</option></select></label></div><p class="count" id="count"></p><div class="scroll"><table><thead id="head"></thead><tbody id="body"></tbody></table></div><p class="caption">Compare like-for-like methods within a scenario. Where present, spread describes variation across recorded seeds. A held-out result is not a deployment guarantee.</p></section>
<section><h2>Scientific plots</h2><div class="figs">__FIGURE_HTML__</div></section></main>
<script type="application/json" id="data">__DATA__</script><script>
const tables=JSON.parse(document.getElementById('data').textContent), el=id=>document.getElementById(id);
function choices(select, vals, all=false){select.replaceChildren();if(all){const o=document.createElement('option');o.value='';o.textContent='All';select.append(o)}for(const v of vals){const o=document.createElement('option');o.value=v;o.textContent=v.replaceAll('_',' ');select.append(o)}select.disabled=!vals.length}
function unique(rows,k){return [...new Set(rows.map(r=>r[k]).filter(x=>x!==undefined&&x!==null))]}
function changeDataset(){const rows=tables[el('dataset').value];choices(el('scenario'),unique(rows,'scenario'),true);choices(el('parameter'),unique(rows,'parameter'),true);const keys=Object.keys(rows[0]||{}).filter(k=>rows.some(r=>typeof r[k]==='number'));choices(el('metric'),keys);render()}
function render(){const rows=tables[el('dataset').value];const scenario=el('scenario').value,parameter=el('parameter').value,metric=el('metric').value,sign=el('order').value==='asc'?1:-1;const filtered=rows.filter(r=>(!scenario||r.scenario===scenario)&&(!parameter||r.parameter===parameter)).sort((a,b)=>sign*((a[metric]??Infinity)-(b[metric]??Infinity)));const keys=Object.keys(rows[0]||{});const tr=document.createElement('tr');for(const k of keys){const th=document.createElement('th');th.textContent=k.replaceAll('_',' ');tr.append(th)}el('head').replaceChildren(tr);el('body').replaceChildren(...filtered.map(r=>{const tr=document.createElement('tr');for(const k of keys){const td=document.createElement('td'),v=r[k];td.textContent=v===null?'—':typeof v==='number'?Number.isInteger(v)?String(v):v.toFixed(4):String(v);tr.append(td)}return tr}));el('count').textContent=filtered.length+' result rows'}
choices(el('dataset'),Object.keys(tables));el('dataset').addEventListener('change',changeDataset);for(const id of ['scenario','parameter','metric','order'])el(id).addEventListener('change',render);changeDataset();
</script></body></html>"""
if __name__=="__main__":main()
