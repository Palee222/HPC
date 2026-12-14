"""Offline reader for the team's existing docs/analysis/presentation.md and notes."""
from pathlib import Path
import html,re
root=Path(__file__).resolve().parents[1]
src=(root/'docs/analysis/presentation.md').read_text()
def render(s):
    s=html.escape(s)
    s=re.sub(r'!\[(.*?)\]\((.*?)\)',r'<img alt="\1" src="analysis/\2">',s)
    s=re.sub(r'\[(.*?)\]\((.*?)\)',r'<a href="analysis/\2">\1</a>',s)
    return s.replace('`','')
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Parallel financial fraud detection</title><style>
*{box-sizing:border-box}body{margin:0;color:#102e46;font-family:Arial,sans-serif}
article{min-height:100vh;padding:6vh 8vw;display:flex;flex-direction:column;justify-content:center}
article[hidden]{display:none}header{font-weight:bold;letter-spacing:.08em;color:#006c66;font-size:1.35vw}
h1{font-size:3.5vw;margin:3vh 0}p{font-size:min(2vw,4vh);line-height:1.32;margin:1.25vh 0}
a{color:#006c66}img{display:block;max-height:58vh;max-width:100%;margin:auto}
details{margin-top:3vh;font-size:1.2vw;line-height:1.5}summary{cursor:pointer;color:#006c66}
nav{position:fixed;bottom:2vh;right:4vw}button{background:#102e46;color:white;border:0;padding:10px 18px;font:inherit;cursor:pointer}
@page{size:landscape;margin:0}@media print{article,article[hidden]{display:flex;break-inside:avoid;break-after:page;height:98vh;min-height:0}details,nav{display:none}}
</style>''']
for slide in src.split('\n## ')[1:]:
    title,body=slide.split('\n',1)
    main,_,notes=body.partition('**Speaker notes**')
    out.append('<article><header>GROUP 7 &nbsp; / &nbsp; PARALLEL FINANCIAL FRAUD DETECTION</header><h1>'+html.escape(title)+'</h1>')
    for row in main.strip().splitlines():
        if row and not row.startswith('**'):
            out.append('<p>'+render(row.removeprefix('- '))+'</p>')
    if notes:out.append('<details><summary>Speaker notes</summary>'+render(notes.strip())+'</details>')
    out.append('</article>')
out.append('''<nav><button onclick="go(i-1)">Previous</button> <button onclick="go(i+1)">Next</button></nav>
<script>let i=0,slides=document.querySelectorAll("article");function go(j){i=Math.max(0,Math.min(j,slides.length-1));slides.forEach((s,k)=>s.hidden=k!==i);scrollTo(0,0)}go(0);document.onkeydown=e=>{if(e.key==="ArrowRight")go(i+1);if(e.key==="ArrowLeft")go(i-1)}</script></html>''')
(root/'docs/Presentation.html').write_text('\n'.join(out))
