"""Build the editable Gentian study after examining the paired 2D plates."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
PAPER=PAIR/'anime-character-drawing/examples/gentian'
sys.dont_write_bytecode=True
sys.path[:0]=[str(HERE),str(PAIR/'anime-character-drawing/scripts'),
              str(PAIR/'lowpoly-character/scripts')]
from charbuild.bench import build, render
import coif, tresses, plume, bodice, brooch, sleeves, cascade, shoes, lily


def populate(model,data):
    for group in (coif,tresses,plume,bodice,brooch,sleeves,cascade,shoes):
        yield from group.pieces(model,data)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--render',action='store_true')
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    data=json.loads((PAPER/'setting.json').read_text('utf-8'))
    plan=json.loads((args.study/'plan.json').read_text('utf-8'))
    if data['id']!=plan['id']:
        cli.error('Provide the corresponding paper study')
    out=args.out.resolve()
    book,gate,views=build(plan,data['swatches'],list(populate(plan,data)),lily,out)
    if args.render:
        render(book.scene,gate,views,out/'cel')


if __name__=='__main__':
    main()
