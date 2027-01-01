"""Build the editable Reen study after examining the paired 2D plates."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
PAPER=PAIR/'anime-character-drawing/examples/reen'
sys.dont_write_bytecode=True
sys.path[:0]=[str(HERE),str(PAIR/'anime-character-drawing/scripts'),
              str(PAIR/'lowpoly-character/scripts')]
from charbuild.bench import build, render
import cap, fringe, plume, jacket, sleeve, skirt, wrap, legs, peony


def populate(model,data):
    for group in (cap,fringe,plume,jacket,sleeve,skirt,wrap,legs):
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
    book,gate,views=build(plan,data['swatches'],list(populate(plan,data)),peony,out)
    if args.render:
        render(book.scene,gate,views,out/'cel')


if __name__=='__main__':
    main()
