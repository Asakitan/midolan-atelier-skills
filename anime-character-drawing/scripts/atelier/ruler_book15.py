"""Issue the final standing and action patterns before rigging or rendering.

python -B -X utf8 ruler_book15.py --out FOLDER
"""
import argparse
import json
from pathlib import Path

import lock_fit15
import pattern15
from paper import png
from ruler_book14 import Pattern, compose
import stride_book15


class Costume(Pattern):
    cloth = pattern15
    locks = staticmethod(lock_fit15.reshape)

    def __init__(self):
        super().__init__()
        self.neck=pattern15.throat()
        # Keep base sections intact for the inherited under-pattern.
        self.shirt=pattern15.fit

    def ticket(self):
        base=super().ticket()
        base['cut15']={'schema':'midolan.motion/15',
                       'measurements':{k:v.round(6).tolist()
                                       for k,v in pattern15.extension(self.panels).items()}}
        return base


def draw(out):
    out.mkdir(exist_ok=True,parents=True)
    costume=Costume()
    p=compose(costume,'颈肩与发束定尺')
    book=p.log('米多岚','肩线、白领与鬓发　／　正侧同尺',[61.,128.,361.,319.])
    p.export(out,'midolan_proportions',book,scale=2.5)
    png(p.svg(9),out/'midolan_framework.png',p.size,1.75)
    print(f'{len(p.records)} marks, {len(book["stages"])} passes.',flush=True)
    stride_book15.draw(out)
    # No cut ticket is released if any drawing pass fails.
    ticket=costume.ticket()
    (out/'midolan_plan.json').write_text(
        json.dumps(ticket,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    draw(parser.parse_args().out)
