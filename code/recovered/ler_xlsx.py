# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-21T20:55:25.358Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/juri/ler_xlsx.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-21T20:55:25.358Z heredoc (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import zipfile, re, sys, json, xml.etree.ElementTree as ET
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def ler(path):
    z=zipfile.ZipFile(path)
    ss=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t'%NS['m'])))
    wb=ET.fromstring(z.read('xl/workbook.xml'))
    rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    rmap={r.get('Id'):r.get('Target') for r in rels}
    out={}
    for s in wb.find('m:sheets',NS):
        rid=s.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        tgt=rmap[rid]; tgt=tgt if tgt.startswith('xl/') else 'xl/'+tgt.lstrip('/')
        root=ET.fromstring(z.read(tgt))
        rows=[]
        for r in root.iter('{%s}row'%NS['m']):
            row={}
            for c in r.findall('m:c',NS):
                ref=c.get('r'); col=re.match(r'[A-Z]+',ref).group()
                ci=0
                for ch in col: ci=ci*26+ord(ch)-64
                v=c.find('m:v',NS); t=c.get('t')
                if t=='s' and v is not None: val=ss[int(v.text)]
                elif t=='inlineStr': val=''.join(x.text or '' for x in c.iter('{%s}t'%NS['m']))
                else: val=v.text if v is not None else None
                row[ci-1]=val
            if row: rows.append([row.get(i) for i in range(max(row)+1)])
        out[s.get('name')]=rows
    return out
if __name__=='__main__':
    d=ler(sys.argv[1])
    for k,rows in d.items():
        print('ABA',k,len(rows),'linhas')
        if rows:
            for i,h in enumerate(rows[0]): print(' ',i,str(h)[:95])
